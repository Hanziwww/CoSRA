"""Enrich the candidate set with study-level provenance and h5ad object sizes.

Adds the SRA study / BioProject / BioSample / GEO accessions and titles that
scBaseCount does not carry, so samples can be grouped by publication, and
records the size of every matching h5ad object so the next round of downloads
can be budgeted before anything is transferred.

Outputs
  data/interim/study_enrichment.parquet   one row per candidate SRX
  data/interim/h5ad_objects.parquet       one row per SRX x feature type
  data/raw/ncbi/srx_lookup_*.csv          cached E-utilities responses
"""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from common import (
    DATA_INTERIM,
    DATA_RAW,
    FEATURE_TYPES,
    GCS_ROOT,
    RUNINFO_COLUMNS,
    NCBIClient,
    ensure_dirs,
    gcs_object_meta,
    gs_uri,
    log,
    make_session,
    read_json,
    require,
    write_json,
)

CACHE = DATA_RAW / "ncbi"
ACCESSION_BATCH = 120


def lookup_srx(client: NCBIClient, accessions: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Targeted runinfo + esummary lookup for a specific list of SRX accessions."""
    runinfo_frames, title_frames = [], []
    for i in range(0, len(accessions), ACCESSION_BATCH):
        batch = accessions[i : i + ACCESSION_BATCH]
        term = " OR ".join(f"{acc}[Accession]" for acc in batch)
        history = client.esearch_history("sra", term)
        if not history["count"]:
            log(f"  batch {i // ACCESSION_BATCH + 1}: no SRA hits")
            continue
        text = client.efetch_history("sra", history, "runinfo", "csv", 0, max(history["count"], 1) * 4)
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if lines:
            has_header = lines[0].startswith("Run,")
            runinfo_frames.append(
                pd.read_csv(
                    io.StringIO("\n".join(lines[1:] if has_header else lines)),
                    names=RUNINFO_COLUMNS,
                    header=None,
                    low_memory=False,
                )
            )
        xml_text = client.esummary_history("sra", history, 0, history["count"])
        title_frames.append(parse_esummary(xml_text))
        log(f"  batch {i // ACCESSION_BATCH + 1}: {history['count']} SRA records")
    runinfo = pd.concat(runinfo_frames, ignore_index=True) if runinfo_frames else pd.DataFrame()
    titles = pd.concat(title_frames, ignore_index=True) if title_frames else pd.DataFrame()
    return runinfo, titles


def parse_esummary(xml_text: str) -> pd.DataFrame:
    rows = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return pd.DataFrame()
    for docsum in root.iter("DocSum"):
        exp_xml = next((it.text or "" for it in docsum.findall("Item") if it.get("Name") == "ExpXml"), "")
        if not exp_xml:
            continue
        try:
            frag = ET.fromstring(f"<root>{exp_xml}</root>")
        except ET.ParseError:
            continue
        exp = frag.find(".//Experiment")
        study = frag.find(".//Study")
        summary = frag.find(".//Summary/Title")
        rows.append(
            {
                "srx_accession": exp.get("acc") if exp is not None else None,
                "experiment_title": exp.get("name") if exp is not None else None,
                "study_accession": study.get("acc") if study is not None else None,
                "study_title": study.get("name") if study is not None else None,
                "summary_title": summary.text if summary is not None else None,
            }
        )
    return pd.DataFrame(rows).dropna(subset=["srx_accession"])


def _gds_query(client: NCBIClient, term: str) -> tuple[str | None, str | None]:
    """Resolve a GEO series accession + title from any GEO DataSets query."""
    history = client.esearch_history("gds", term)
    if not history["count"]:
        return None, None
    try:
        root = ET.fromstring(client.esummary_history("gds", history, 0, 20))
    except ET.ParseError:
        return None, None
    gsm_fallback: tuple[str | None, str | None] = (None, None)
    for docsum in root.iter("DocSum"):
        fields = {it.get("Name"): (it.text or "") for it in docsum.findall("Item")}
        accession = fields.get("Accession", "")
        if accession.startswith("GSE"):
            return accession, fields.get("title")
        # A GSM record carries the numeric IDs of the series it belongs to.
        if accession.startswith("GSM") and fields.get("GSE"):
            first = fields["GSE"].split(";")[0].strip()
            if first.isdigit():
                gsm_fallback = (f"GSE{first}", fields.get("title"))
    return gsm_fallback


def map_study_to_gse(client: NCBIClient, keys: pd.DataFrame) -> pd.DataFrame:
    """Study -> GEO series, trying the SRA study, then the BioProject, then a GSM.

    GEO DataSets does not index every SRA study accession, and its esummary
    records carry no BioProject field, so a single query route resolves only a
    fraction of the studies.
    """
    cache_path = CACHE / "study_to_gse.csv"
    cached = pd.read_csv(cache_path) if cache_path.exists() else pd.DataFrame(
        columns=["study_accession", "gse_accession", "gse_title", "gse_resolved_via"]
    )
    todo = keys[~keys["study_accession"].isin(set(cached["study_accession"]))]
    log(f"  study->GSE: {len(cached)} cached, {len(todo)} to resolve")

    rows = []
    for i, row in enumerate(todo.to_dict("records"), 1):
        gse = title = via = None
        for route, term in (
            ("sra_study", f"{row['study_accession']}[All Fields]"),
            ("bioproject", f"{row['bioproject']}[All Fields]" if row.get("bioproject") else None),
            ("gsm", f"{row['gsm_accession']}[All Fields]" if row.get("gsm_accession") else None),
        ):
            if not term or "nan" in str(term):
                continue
            gse, title = _gds_query(client, term)
            if gse:
                via = route
                break
        rows.append(
            {
                "study_accession": row["study_accession"],
                "gse_accession": gse,
                "gse_title": title,
                "gse_resolved_via": via,
            }
        )
        if i % 10 == 0 or i == len(todo):
            log(f"  study->GSE: {i}/{len(todo)}")
    out = pd.concat([cached, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("study_accession")
    out.to_csv(cache_path, index=False)
    return out


def h5ad_object(organism_dir: str, feature_type: str, srx: str) -> str:
    return f"{GCS_ROOT}/h5ad/{feature_type}/{organism_dir}/{srx}.h5ad"


def fetch_h5ad_sizes(pairs: list[tuple[str, str, str]]) -> list[dict]:
    cache_path = DATA_INTERIM / "h5ad_sizes_cache.json"
    cache: dict[str, dict] = read_json(cache_path) if cache_path.exists() else {}
    session = make_session()

    def work(item: tuple[str, str, str]) -> tuple[str, dict]:
        srx, organism_dir, feature_type = item
        obj = h5ad_object(organism_dir, feature_type, srx)
        meta = gcs_object_meta(session, obj)
        return obj, (
            {
                "srx_accession": srx,
                "feature_type": feature_type,
                "organism_dir": organism_dir,
                "object": obj,
                "gs_uri": gs_uri(obj),
                "size_bytes": int(meta["size"]),
                "md5": meta.get("md5Hash"),
                "updated": meta.get("updated"),
                "exists": True,
            }
            if meta
            else {
                "srx_accession": srx,
                "feature_type": feature_type,
                "organism_dir": organism_dir,
                "object": obj,
                "gs_uri": gs_uri(obj),
                "size_bytes": 0,
                "md5": None,
                "updated": None,
                "exists": False,
            }
        )

    wanted = [h5ad_object(p[1], p[2], p[0]) for p in pairs]
    todo = [p for p, obj in zip(pairs, wanted) if obj not in cache]
    log(f"  h5ad sizes: {len(pairs) - len(todo)} cached, {len(todo)} to fetch")
    if todo:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for n, (obj, meta) in enumerate(pool.map(work, todo), 1):
                cache[obj] = meta
                if n % 100 == 0 or n == len(todo):
                    log(f"  h5ad sizes: {n}/{len(todo)}")
    # Keep the cache aligned with the current sample set rather than accumulating
    # entries for samples that manual review has since dropped.
    write_json(cache_path, {obj: cache[obj] for obj in wanted})
    return [cache[obj] for obj in wanted]


def main() -> None:
    ensure_dirs()
    CACHE.mkdir(parents=True, exist_ok=True)
    candidates = pd.read_parquet(require(DATA_INTERIM / "candidates.parquet", "scripts/03_filter_inner_ear.py"))
    recovered_path = DATA_INTERIM / "recovered_from_sra.csv"
    recovered = pd.read_csv(recovered_path, low_memory=False) if recovered_path.exists() else pd.DataFrame()

    srx_all = sorted(set(candidates["srx_accession"]) | set(recovered.get("srx_accession", pd.Series(dtype=str))))
    log(f"candidate SRX to enrich: {len(srx_all):,}")

    client = NCBIClient()
    sra_path = DATA_INTERIM / "sra_srx_level.parquet"
    known = pd.read_parquet(sra_path) if sra_path.exists() else pd.DataFrame(columns=["srx_accession"])
    have = set(known["srx_accession"]) & set(srx_all)
    need = sorted(set(srx_all) - have)
    log(f"  {len(have):,} already covered by the SRA cross-check, {len(need):,} need a targeted lookup")

    frames = []
    if have:
        cols = [c for c in ["srx_accession", "sra_study", "bioproject", "biosample", "sample_name", "gsm_accession",
                            "organism", "library_strategy", "platform", "instrument", "release_date", "spots",
                            "bases", "n_runs", "experiment_title", "study_accession", "study_title", "summary_title",
                            "likely_platform"] if c in known.columns]
        frames.append(known[known["srx_accession"].isin(have)][cols])

    if need:
        runinfo, titles = lookup_srx(client, need)
        if not runinfo.empty:
            agg = (
                runinfo.groupby("Experiment")
                .agg(
                    n_runs=("Run", "nunique"),
                    spots=("spots", "sum"),
                    bases=("bases", "sum"),
                    sra_study=("SRAStudy", "first"),
                    bioproject=("BioProject", "first"),
                    biosample=("BioSample", "first"),
                    sample_name=("SampleName", "first"),
                    organism=("ScientificName", "first"),
                    library_strategy=("LibraryStrategy", "first"),
                    platform=("Platform", "first"),
                    instrument=("Model", "first"),
                    release_date=("ReleaseDate", "first"),
                )
                .reset_index()
                .rename(columns={"Experiment": "srx_accession"})
            )
            if not titles.empty:
                agg = agg.merge(titles.drop_duplicates("srx_accession"), on="srx_accession", how="left")
            agg["gsm_accession"] = agg["sample_name"].astype(str).str.extract(r"(GSM\d+)", expand=False)
            frames.append(agg)

    enrichment = pd.concat(frames, ignore_index=True).drop_duplicates("srx_accession")
    enrichment["study_accession"] = enrichment["study_accession"].fillna(enrichment.get("sra_study"))
    log(f"enriched: {len(enrichment):,} SRX, {enrichment['study_accession'].nunique():,} studies")

    study_keys = (
        enrichment.dropna(subset=["study_accession"])
        .sort_values(["study_accession", "gsm_accession"])
        .groupby("study_accession", as_index=False)
        .agg(bioproject=("bioproject", "first"), gsm_accession=("gsm_accession", "first"))
    )
    gse_map = map_study_to_gse(client, study_keys)
    enrichment = enrichment.drop(columns=[c for c in ("gse_accession", "gse_title") if c in enrichment.columns])
    enrichment = enrichment.merge(gse_map, on="study_accession", how="left")
    enrichment.to_parquet(DATA_INTERIM / "study_enrichment.parquet", index=False)

    # h5ad objects, for every candidate including the SRA recoveries. The atlas
    # snapshot is the source of organism directory and feature-type availability.
    universe = pd.read_parquet(DATA_INTERIM / "samples_universe.parquet")
    located = universe[universe["srx_accession"].isin(srx_all)]
    pairs: list[tuple[str, str, str]] = []
    for record in located.to_dict("records"):
        available = str(record.get("feature_types_available") or "").split("; ")
        for feature_type in FEATURE_TYPES:
            if feature_type in available:
                pairs.append((record["srx_accession"], record["organism_dir"], feature_type))
    log(f"h5ad objects to size: {len(pairs):,}")
    objects = pd.DataFrame(fetch_h5ad_sizes(pairs))
    objects.to_parquet(DATA_INTERIM / "h5ad_objects.parquet", index=False)

    missing = objects[~objects["exists"]]
    log(f"  present: {int(objects['exists'].sum()):,}, missing: {len(missing):,}")
    log(f"  total size across all feature types: {objects['size_bytes'].sum() / 1e9:.1f} GB")
    for feature_type, group in objects.groupby("feature_type"):
        log(f"    {feature_type:26s} {len(group):>4} files, {group['size_bytes'].sum() / 1e9:>6.2f} GB")

    accepted = set(candidates.loc[candidates["match_tier"] == "A", "srx_accession"])
    primary = objects[(objects["feature_type"] == "GeneFull_Ex50pAS") & objects["srx_accession"].isin(accepted)]
    log(f"  Tier A + GeneFull_Ex50pAS only: {len(primary):,} files, {primary['size_bytes'].sum() / 1e9:.2f} GB")
    log("")
    log("GEO mapping:")
    resolved = enrichment.drop_duplicates("study_accession")
    log(f"  studies with a GSE: {resolved['gse_accession'].notna().sum():,}/{len(resolved):,}")
    for via, n in resolved["gse_resolved_via"].value_counts(dropna=False).items():
        log(f"    via {str(via):12s} {n:>4}")


if __name__ == "__main__":
    main()
