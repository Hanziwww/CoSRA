"""Recover scBaseCount samples whose inner-ear origin its labels do not reveal.

scBaseCount's tissue labels come from an AI agent, so a sample can be present in
the atlas while its tissue text says nothing about the ear. This step searches
NCBI SRA directly for inner-ear single-cell data and intersects the resulting SRX
set with the full 27-organism scBaseCount universe, keeping only the samples that
the atlas already contains. Data that lives outside scBaseCount is deliberately
not tracked.

Outputs
  data/raw/ncbi/*.csv                  cached E-utilities responses
  data/interim/sra_srx_level.parquet   SRA view of the scBaseCount samples that matched
  data/interim/recovered_from_sra.csv  in-atlas samples our label filter never saw
"""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET

import pandas as pd
import yaml

from common import (
    CONFIG_DIR,
    DATA_INTERIM,
    DATA_RAW,
    RUNINFO_COLUMNS,
    NCBIClient,
    TARGET_TAXA,
    apply_review_decisions,
    ensure_dirs,
    load_review_decisions,
    log,
    require,
    write_json,
)
from matching import CENTRAL_AUDITORY_STUDY, OTHER_ORGAN, PLACEHOLDER, InnerEarMatcher

CACHE = DATA_RAW / "ncbi"
RUNINFO_CHUNK = 1000
SUMMARY_CHUNK = 400


def build_sra_query(inner_ear_terms: list[str], single_cell_terms: list[str]) -> str:
    ear = " OR ".join(f'"{t}"[All Fields]' for t in inner_ear_terms)
    sc = " OR ".join(f'"{t}"[All Fields]' for t in single_cell_terms)
    organism = " OR ".join(f'"{t}"[Organism]' for t in TARGET_TAXA)
    return f"({ear}) AND ({sc}) AND ({organism})"


def fetch_runinfo(client: NCBIClient, history: dict, count: int) -> pd.DataFrame:
    cache = CACHE / "sra_runinfo.csv"
    if cache.exists():
        log(f"  runinfo: using cached {cache.name}")
        return pd.read_csv(cache, low_memory=False)

    frames = []
    for start in range(0, count, RUNINFO_CHUNK):
        text = client.efetch_history("sra", history, "runinfo", "csv", start, RUNINFO_CHUNK)
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            log(f"  runinfo: empty chunk at {start}, skipped")
            continue
        has_header = lines[0].startswith("Run,")
        chunk = pd.read_csv(
            io.StringIO("\n".join(lines[1:] if has_header else lines)),
            names=RUNINFO_COLUMNS,
            header=None,
            low_memory=False,
        )
        frames.append(chunk)
        log(f"  runinfo: {min(start + RUNINFO_CHUNK, count):,}/{count:,} (+{len(chunk):,} rows)")
    if not frames:
        raise SystemExit("SRA runinfo download returned nothing usable")
    runinfo = pd.concat(frames, ignore_index=True)
    bad = ~runinfo["Experiment"].astype(str).str.match(r"^[DES]RX\d+$", na=False)
    if bad.any():
        log(f"  runinfo: {int(bad.sum()):,} rows have no parseable Experiment accession - column drift?")
    runinfo = runinfo[runinfo["Run"].astype(str).str.match(r"^[DES]RR\d+$", na=False)]
    cache.parent.mkdir(parents=True, exist_ok=True)
    runinfo.to_csv(cache, index=False)
    return runinfo


def fetch_sra_titles(client: NCBIClient, history: dict, count: int) -> pd.DataFrame:
    """Experiment/study titles from esummary, which runinfo does not carry."""
    cache = CACHE / "sra_titles.csv"
    if cache.exists():
        log(f"  titles: using cached {cache.name}")
        return pd.read_csv(cache, low_memory=False)

    rows = []
    for start in range(0, count, SUMMARY_CHUNK):
        xml_text = client.esummary_history("sra", history, start, SUMMARY_CHUNK)
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            log(f"  titles: unparseable chunk at {start}, skipped")
            continue
        for docsum in root.iter("DocSum"):
            exp_xml = ""
            for item in docsum.findall("Item"):
                if item.get("Name") == "ExpXml":
                    exp_xml = item.text or ""
            if not exp_xml:
                continue
            try:
                frag = ET.fromstring(f"<root>{exp_xml}</root>")
            except ET.ParseError:
                continue
            exp = frag.find(".//Experiment")
            study = frag.find(".//Study")
            summary = frag.find(".//Summary/Title")
            bioproject = frag.find(".//Bioproject")
            rows.append(
                {
                    "srx_accession": exp.get("acc") if exp is not None else None,
                    "experiment_title": (exp.get("name") if exp is not None else None),
                    "study_accession": study.get("acc") if study is not None else None,
                    "study_title": study.get("name") if study is not None else None,
                    "summary_title": summary.text if summary is not None else None,
                    "bioproject": bioproject.text if bioproject is not None else None,
                }
            )
        log(f"  titles: {min(start + SUMMARY_CHUNK, count):,}/{count:,}")
    titles = pd.DataFrame(rows).dropna(subset=["srx_accession"]).drop_duplicates("srx_accession")
    titles.to_csv(cache, index=False)
    return titles


def suggest_recovered(row: pd.Series) -> tuple[str, str]:
    """Judge a sample the SRA search found but scBaseCount never labelled as inner ear.

    A cochlea-framed study title does not guarantee cochlear material: efferent
    projection studies sequence brainstem neurons while describing the cochlea.
    """
    tissue = str(row.get("scbasecount_tissue") or "").strip()
    study_text = " | ".join(str(row.get(k) or "") for k in ("experiment_title", "study_title", "summary_title"))
    evidence = str(row.get("text_match_evidence") or "")

    if CENTRAL_AUDITORY_STUDY.search(study_text):
        return "reject", (
            f"The study targets a central auditory structure and scBaseCount calls the tissue '{tissue}', "
            "so the sequenced cells sit in the brainstem rather than the inner ear - out of the agreed scope"
        )
    if OTHER_ORGAN.search(tissue):
        return "uncertain", (
            f"The SRA title points at the inner ear but scBaseCount says the tissue is '{tissue}'; "
            f"the two disagree and the paper decides it. Evidence: {evidence}"
        )
    if PLACEHOLDER.match(tissue) or not tissue:
        return "uncertain", (
            f"scBaseCount left the tissue as '{tissue or '(empty)'}'; the SRA study text is the only signal. "
            f"Evidence: {evidence}"
        )
    return "accept", (
        f"Present in scBaseCount as the vaguer '{tissue}', with no inner-ear wording, but the SRA study text "
        f"places it in the inner ear. Evidence: {evidence}"
    )


def main() -> None:
    ensure_dirs()
    CACHE.mkdir(parents=True, exist_ok=True)
    universe_path = require(DATA_INTERIM / "samples_universe.parquet", "scripts/01_fetch_scbasecount_metadata.py")
    candidates_path = require(DATA_INTERIM / "candidates.parquet", "scripts/03_filter_inner_ear.py")

    with open(CONFIG_DIR / "inner_ear_terms.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    matcher = InnerEarMatcher()
    client = NCBIClient()
    log(f"NCBI throttle: {1 / client.min_interval:.1f} req/s "
        f"({'with' if client.api_key else 'no'} NCBI_API_KEY)")

    query = build_sra_query(cfg["ncbi_inner_ear_terms"], cfg["ncbi_single_cell_terms"])
    history = client.esearch_history("sra", query)
    log(f"SRA search: {history['count']:,} runs match inner-ear x single-cell x {TARGET_TAXA}")
    write_json(CACHE / "queries.json", {"sra": query, "count": history["count"]})

    runinfo = fetch_runinfo(client, history, history["count"])
    log(f"runinfo rows: {len(runinfo):,}")
    titles = fetch_sra_titles(client, history, history["count"])
    titles = titles.rename(columns={"bioproject": "esummary_bioproject"})
    log(f"titles: {len(titles):,}")

    agg = (
        runinfo.groupby("Experiment")
        .agg(
            n_runs=("Run", "nunique"),
            runs=("Run", lambda s: "; ".join(sorted(set(s))[:20])),
            spots=("spots", "sum"),
            bases=("bases", "sum"),
            sra_study=("SRAStudy", "first"),
            bioproject=("BioProject", "first"),
            biosample=("BioSample", "first"),
            sample_name=("SampleName", "first"),
            library_name=("LibraryName", "first"),
            organism=("ScientificName", "first"),
            library_strategy=("LibraryStrategy", "first"),
            library_source=("LibrarySource", "first"),
            platform=("Platform", "first"),
            instrument=("Model", "first"),
            release_date=("ReleaseDate", "first"),
        )
        .reset_index()
        .rename(columns={"Experiment": "srx_accession"})
    )
    agg = agg.merge(titles, on="srx_accession", how="left")
    agg["gsm_accession"] = agg["sample_name"].astype(str).str.extract(r"(GSM\d+)", expand=False)

    # Everything outside scBaseCount is dropped here: the atlas is the scope.
    universe = pd.read_parquet(universe_path)
    candidates = pd.read_parquet(candidates_path)
    universe_srx = set(universe["srx_accession"])
    candidate_srx = set(candidates["srx_accession"])
    n_hits = len(agg)
    agg = agg[agg["srx_accession"].isin(universe_srx)].copy()
    agg["in_our_candidates"] = agg["srx_accession"].isin(candidate_srx)
    log(f"SRA hits: {n_hits:,} experiments, of which {len(agg):,} are in scBaseCount")

    # Score the study/experiment text so the recovery queue arrives pre-triaged.
    scored = []
    for record in agg.to_dict("records"):
        text_record = {
            "tissue": " | ".join(
                str(record.get(k) or "") for k in ("experiment_title", "summary_title", "study_title")
            )
        }
        result = matcher.match_record(text_record, fields=["tissue"])
        scored.append(
            {
                "srx_accession": record["srx_accession"],
                "text_match_tier": result.tier() if result.matched else "none",
                "text_mapped_region": (result.regions(matcher.region_order) or [""])[0],
                "text_match_evidence": result.evidence(limit=5),
            }
        )
    agg = agg.merge(pd.DataFrame(scored), on="srx_accession", how="left")
    agg.to_parquet(DATA_INTERIM / "sra_srx_level.parquet", index=False)

    recovered = agg[~agg["in_our_candidates"]].copy()
    keep = ["srx_accession", "organism", "tissue", "tissue_ontology_term_id", "disease", "perturbation",
            "cell_line", "obs_count", "feature_types_available", "file_path"]
    recovered = recovered.merge(
        universe[keep].rename(columns={"organism": "scbasecount_organism", "tissue": "scbasecount_tissue"}),
        on="srx_accession",
        how="left",
    )
    recovered["review_reason"] = "found_via_sra_not_labelled_inner_ear_in_scbasecount"
    n_found = len(recovered)
    if not recovered.empty:
        recovered[["suggested_call", "suggestion_note"]] = recovered.apply(
            lambda row: pd.Series(suggest_recovered(row)), axis=1
        )
    decisions = load_review_decisions()
    recovered, n_rejected = apply_review_decisions(recovered, decisions, label="recovered samples")
    recovered.to_csv(DATA_INTERIM / "recovered_from_sra.csv", index=False, encoding="utf-8-sig")

    log("")
    log(f"scBaseCount samples matched by the SRA search : {len(agg):,}")
    log(f"  already in our label-based candidate set    : {int(agg['in_our_candidates'].sum()):,}")
    log(f"  found but unlabelled                       : {n_found:,}")
    log(f"  rejected in manual review                  : {n_rejected:,}")
    log(f"  kept                                       : {len(recovered):,}")
    log("")
    if not recovered.empty:
        log("recovered and confirmed:")
        for _, row in recovered.iterrows():
            log(f"    {row['srx_accession']}  scBaseCount tissue={str(row['scbasecount_tissue'])[:40]!r}")
            log(f"        {row['study_accession']}  {str(row['study_title'])[:90]}")


if __name__ == "__main__":
    main()
