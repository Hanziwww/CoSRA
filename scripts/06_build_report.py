"""Assemble the final pre-download deliverables.

Only samples that survived the manual review are included; the rejected Tier B
rows live on solely as verdicts in config/review_decisions.csv.

Outputs
  data/processed/inner_ear_samples.csv     the confirmed sample sheet
  data/processed/inner_ear_samples.xlsx    samples + rollups + term set + provenance
  data/processed/download_manifest.csv     one row per h5ad object to fetch
  docs/reports/summary.md                       the written round-up
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from common import (
    workbook_theme,
    BUCKET,
    CONFIG_DIR,
    DATA_INTERIM,
    DATA_PROCESSED,
    DATA_RAW,
    FEATURE_TYPES,
    PRIMARY_FEATURE_TYPE,
    RELEASE,
    REPORTS_DIR,
    REVIEW_DECISIONS,
    ensure_dirs,
    log,
    read_json,
    require,
)
from matching import PLACEHOLDER

SAMPLE_COLUMNS = [
    "srx_accession", "organism", "evidence_tier", "review_decision", "mapped_region", "all_regions",
    "sample_kind", "tissue", "tissue_ontology_term_id", "disease", "disease_ontology_term_id",
    "single_disease_confidence", "perturbation", "cell_line", "obs_count", "tech_10x", "cell_prep",
    "antibody_derived_tag", "feature_types_available", "czi_collection_name",
    "study_accession", "study_title", "gse_accession", "gse_title", "bioproject", "biosample", "gsm_accession",
    "release_date", "n_runs", "spots", "instrument",
    "h5ad_primary_gs_uri", "h5ad_primary_https_url", "h5ad_primary_mb", "h5ad_all_feature_types_mb",
    "entrez_id", "match_fields", "match_rules", "match_evidence", "review_reason", "review_note",
    "context_veto", "source",
]

REGION_LABELS = {
    "cochlea": "Cochlea (whole cochlea, duct or basilar membrane)",
    "organ_of_Corti": "Organ of Corti",
    "spiral_ganglion": "Spiral ganglion",
    "stria_vascularis": "Stria vascularis / lateral wall",
    "vestibular": "Vestibular organs (utricle, saccule, semicircular canals or cristae)",
    "inner_ear_unspecified": "Inner ear, region unspecified (includes organoids)",
    "otic_development": "Developing ear (otic placode or vesicle)",
    "inner_ear_cell_line": "Inner-ear cell line",
    "hearing_disease": "Hearing disorder",
    "ambiguous": "Ambiguous, pending review"
}


def https_url(gs_uri: str) -> str:
    obj = gs_uri.replace(f"gs://{BUCKET}/", "")
    return f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o/{obj.replace('/', '%2F')}?alt=media"


def informative_values(series: pd.Series) -> pd.Series:
    """Drop SRAgent's placeholder values so a distribution says something."""
    values = series.fillna("").astype(str).str.strip()
    return values[(values != "") & ~values.str.match(PLACEHOLDER)]


def build_samples() -> pd.DataFrame:
    candidates = pd.read_parquet(require(DATA_INTERIM / "candidates.parquet", "scripts/03_filter_inner_ear.py"))
    candidates["source"] = "scbasecount_label_match"

    recovered_path = DATA_INTERIM / "recovered_from_sra.csv"
    if recovered_path.exists():
        raw = pd.read_csv(recovered_path, low_memory=False)
        if not raw.empty:
            # The recovery table carries both the SRA view and the scBaseCount view
            # of each sample; keep the scBaseCount side so the columns line up.
            recovered = pd.DataFrame(
                {
                    "srx_accession": raw["srx_accession"],
                    "organism": raw["scbasecount_organism"],
                    "tissue": raw["scbasecount_tissue"],
                    "tissue_ontology_term_id": raw.get("tissue_ontology_term_id"),
                    "disease": raw.get("disease"),
                    "perturbation": raw.get("perturbation"),
                    "cell_line": raw.get("cell_line"),
                    "obs_count": raw.get("obs_count"),
                    "feature_types_available": raw.get("feature_types_available"),
                    "match_tier": "B",
                    "review_decision": raw.get("review_decision"),
                    "review_reason": raw.get("review_reason"),
                    "review_note": raw.get("review_note"),
                    "mapped_region": raw.get("text_mapped_region", ""),
                    "all_regions": raw.get("text_mapped_region", ""),
                    "sample_kind": "explant_culture",
                    "match_fields": "sra_experiment_and_study_title",
                    "match_rules": "sra_text_search",
                    "match_evidence": raw.get("text_match_evidence", ""),
                    "context_veto": "",
                    "source": "sra_crosscheck_recovery",
                }
            )
            candidates = pd.concat([candidates, recovered], ignore_index=True)

    # Recovered rows arrive with only the fields the cross-check carried, so top
    # up everything else from the atlas snapshot.
    universe = pd.read_parquet(require(DATA_INTERIM / "samples_universe.parquet",
                                       "scripts/01_fetch_scbasecount_metadata.py"))
    backfill = ["tech_10x", "cell_prep", "lib_prep", "entrez_id", "antibody_derived_tag", "czi_collection_name",
                "czi_collection_id", "single_disease_confidence", "disease_ontology_term_id", "organism_dir",
                "feature_types_available", "file_path"]
    reference = universe.set_index("srx_accession")
    for col in backfill:
        if col not in reference.columns:
            continue
        fill = candidates["srx_accession"].map(reference[col])
        candidates[col] = candidates[col].fillna(fill) if col in candidates.columns else fill

    enrichment = pd.read_parquet(require(DATA_INTERIM / "study_enrichment.parquet", "scripts/05_enrich_study.py"))
    enrich_cols = ["srx_accession", "study_accession", "study_title", "gse_accession", "gse_title", "bioproject",
                   "biosample", "gsm_accession", "release_date", "n_runs", "spots", "instrument"]
    samples = candidates.merge(
        enrichment[[c for c in enrich_cols if c in enrichment.columns]].drop_duplicates("srx_accession"),
        on="srx_accession",
        how="left",
        suffixes=("", "_enriched"),
    )

    objects = pd.read_parquet(require(DATA_INTERIM / "h5ad_objects.parquet", "scripts/05_enrich_study.py"))
    primary = objects[objects["feature_type"] == PRIMARY_FEATURE_TYPE][["srx_accession", "gs_uri", "size_bytes"]]
    primary = primary.rename(columns={"gs_uri": "h5ad_primary_gs_uri", "size_bytes": "h5ad_primary_bytes"})
    totals = objects.groupby("srx_accession")["size_bytes"].sum().rename("h5ad_all_bytes").reset_index()
    samples = samples.merge(primary, on="srx_accession", how="left").merge(totals, on="srx_accession", how="left")
    samples["h5ad_primary_https_url"] = samples["h5ad_primary_gs_uri"].map(
        lambda u: https_url(u) if isinstance(u, str) else None
    )
    samples["h5ad_primary_mb"] = (samples["h5ad_primary_bytes"] / 1e6).round(1)
    samples["h5ad_all_feature_types_mb"] = (samples["h5ad_all_bytes"] / 1e6).round(1)

    samples = samples.rename(columns={"match_tier": "evidence_tier"})
    for col in SAMPLE_COLUMNS:
        if col not in samples.columns:
            samples[col] = None
    samples["_t"] = samples["evidence_tier"].map({"A": 0, "B": 1}).fillna(9)
    samples = samples.sort_values(["_t", "mapped_region", "obs_count"], ascending=[True, True, False])
    return samples[SAMPLE_COLUMNS].reset_index(drop=True)


def build_rollups(samples: pd.DataFrame) -> dict[str, pd.DataFrame]:
    with_cells = samples.assign(cells=samples["obs_count"].fillna(0))

    by_region = (
        with_cells.groupby(["mapped_region", "organism"], dropna=False)
        .agg(n_samples=("srx_accession", "nunique"), cells=("cells", "sum"))
        .reset_index()
        .sort_values("n_samples", ascending=False)
    )
    by_region["region_label"] = by_region["mapped_region"].map(REGION_LABELS).fillna(by_region["mapped_region"])

    by_study = (
        with_cells.groupby(["study_accession", "gse_accession", "study_title"], dropna=False)
        .agg(
            organism=("organism", lambda s: "; ".join(sorted(set(s.dropna())))),
            n_samples=("srx_accession", "nunique"),
            cells=("cells", "sum"),
            regions=("mapped_region", lambda s: "; ".join(sorted(set(s.dropna())))),
            sample_kinds=("sample_kind", lambda s: "; ".join(sorted(set(s.dropna())))),
            tech=("tech_10x", lambda s: "; ".join(sorted(set(s.dropna())))),
            cell_prep=("cell_prep", lambda s: "; ".join(sorted(set(s.dropna())))),
            release_date=("release_date", "min"),
            h5ad_primary_mb=("h5ad_primary_mb", "sum"),
        )
        .reset_index()
        .sort_values(["n_samples", "cells"], ascending=False)
    )

    by_tech = (
        with_cells.groupby(["organism", "tech_10x", "cell_prep"], dropna=False)
        .agg(n_samples=("srx_accession", "nunique"), cells=("cells", "sum"))
        .reset_index()
        .sort_values("n_samples", ascending=False)
    )

    by_kind = (
        with_cells.groupby(["sample_kind", "organism"], dropna=False)
        .agg(n_samples=("srx_accession", "nunique"), cells=("cells", "sum"))
        .reset_index()
        .sort_values("n_samples", ascending=False)
    )

    return {"by_region": by_region, "by_study": by_study, "by_tech": by_tech, "by_kind": by_kind}


def build_download_manifest(samples: pd.DataFrame, objects: pd.DataFrame) -> pd.DataFrame:
    """One row per h5ad object, ready to hand to a downloader."""
    keep = ["srx_accession", "organism", "mapped_region", "sample_kind", "tissue", "obs_count",
            "study_accession", "gse_accession"]
    manifest = objects.merge(samples[keep], on="srx_accession", how="inner")
    manifest["https_url"] = manifest["object"].map(
        lambda o: f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o/{o.replace('/', '%2F')}?alt=media"
    )
    manifest["size_mb"] = (manifest["size_bytes"] / 1e6).round(1)
    manifest["local_path"] = manifest.apply(
        lambda r: f"h5ad/{r['feature_type']}/{r['organism_dir']}/{r['srx_accession']}.h5ad", axis=1
    )
    cols = ["srx_accession", "organism", "feature_type", "mapped_region", "sample_kind", "tissue", "obs_count",
            "study_accession", "gse_accession", "size_mb", "size_bytes", "gs_uri", "https_url", "local_path", "md5"]
    return manifest[[c for c in cols if c in manifest.columns]].sort_values(
        ["feature_type", "srx_accession"]
    ).reset_index(drop=True)


def build_term_sheet() -> pd.DataFrame:
    with open(CONFIG_DIR / "inner_ear_terms.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    rows = []
    for tier, key in (("A", "tier_a"), ("B", "tier_b")):
        for rule in cfg[key]:
            rows.append({"kind": f"tier_{tier}", "name": rule["name"], "region": rule.get("region"),
                         "pattern_or_ids": rule["regex"]})
    for rule in cfg["exclusions"]:
        rows.append({"kind": f"exclusion_{rule.get('mode', 'span')}", "name": rule["name"], "region": "",
                     "pattern_or_ids": rule["regex"]})
    for oid, why in (cfg.get("ontology_blocklist") or {}).items():
        rows.append({"kind": "ontology_blocklist", "name": oid, "region": "", "pattern_or_ids": why})
    for oid, why in (cfg.get("ontology_veto_ids") or {}).items():
        rows.append({"kind": "ontology_counter_signal", "name": oid, "region": "", "pattern_or_ids": why})

    onto = read_json(CONFIG_DIR / "uberon_inner_ear_terms.json")
    for term in onto["terms"]:
        rows.append({"kind": "ontology_term", "name": term["obo_id"], "region": "",
                     "pattern_or_ids": term.get("label")})
    return pd.DataFrame(rows)


def autosize(writer: pd.ExcelWriter, sheet: str, frame: pd.DataFrame) -> None:
    worksheet = writer.sheets[sheet]
    for i, column in enumerate(frame.columns, 1):
        values = frame[column].astype(str)
        width = min(max(len(str(column)), values.str.len().max() if len(values) else 0) + 2, 60)
        worksheet.column_dimensions[worksheet.cell(row=1, column=i).column_letter].width = width
    worksheet.freeze_panes = "A2"


def write_excel(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        writer.book.loaded_theme = workbook_theme()
        for name, frame in sheets.items():
            safe = frame.copy()
            for col in safe.columns:
                if safe[col].dtype == object:
                    safe[col] = safe[col].map(
                        lambda v: v if not isinstance(v, str) else v.replace("\x00", "")[:32000]
                    )
            safe.to_excel(writer, sheet_name=name[:31], index=False)
            autosize(writer, name[:31], safe)


def fmt_int(value) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "0"


def build_markdown(samples: pd.DataFrame, rollups: dict[str, pd.DataFrame], objects: pd.DataFrame,
                   universe: pd.DataFrame, manifest: dict, stats: dict, decisions: pd.DataFrame,
                   download: pd.DataFrame) -> str:
    by_study = rollups["by_study"]
    total_cells = int(samples["obs_count"].fillna(0).sum())
    tier_a = samples[samples["evidence_tier"] == "A"]
    tier_b = samples[samples["evidence_tier"] == "B"]
    primary = objects[objects["feature_type"] == PRIMARY_FEATURE_TYPE]
    primary_gb = primary["size_bytes"].sum() / 1e9
    all_gb = objects["size_bytes"].sum() / 1e9
    recovered = samples[samples["source"] == "sra_crosscheck_recovery"]
    n_rejected = int((decisions["decision"] == "reject").sum()) if not decisions.empty else 0

    lines: list[str] = []
    add = lines.append
    add("# Inner-ear single-cell sample inventory")
    add("")
    add(f"The review admitted **{len(samples)} experiments** from **{len(by_study)} studies**, "
        f"representing **{fmt_int(total_cells)} cells or nuclei**. Tissue descriptions supported "
        f"{len(tier_a)} automatic inclusions. Manual review admitted {len(tier_b)} more experiments "
        f"and excluded {n_rejected}. Decisions are in `config/review_decisions.csv`.")
    add("")
    add(f"The scBaseCount release is `{RELEASE}` in `gs://{BUCKET}`. "
        f"The metadata snapshot was retrieved {manifest['objects'][0]['fetched_at'] if manifest.get('objects') else 'on the date in data/raw/gcs_manifest.json'}. "
        "The search covered human and mouse cochlea, organ of Corti, spiral ganglion, stria vascularis "
        "and vestibular organs. Central auditory pathways were excluded.")
    add("")
    add("## Screening")
    add("")
    add("| Stage | Experiments | Evidence |")
    add("| --- | ---: | --- |")
    add(f"| scBaseCount | {fmt_int(stats.get('universe_total', len(universe)))} | 10x libraries across 27 species |")
    add(f"| Human and mouse | {fmt_int(stats.get('universe_human_mouse', 0))} | In scope |")
    add(f"| Lexicon matches | {fmt_int(stats.get('lexicon_matched', 0))} | "
        f"{fmt_int(stats.get('span_vetoed_hits', 0))} text matches and "
        f"{fmt_int(stats.get('context_vetoed_samples', 0))} samples rejected by context rules |")
    add(f"| Excluded on review | {n_rejected} | Weak evidence |")
    add(f"| Recovered by SRA cross-check | {len(recovered)} | Confirmed inner-ear material |")
    add(f"| Included | {len(samples)} | {len(tier_a)} tier A and {len(tier_b)} reviewed |")

    def table(title, columns, rows):
        lines.extend(["", f"## {title}", "", "| " + " | ".join(columns) + " |",
                      "| " + " | ".join(["---"] * len(columns)) + " |"])
        for values in rows:
            add("| " + " | ".join(str(v).replace("|", r"\|") for v in values) + " |")

    table("Anatomical region", ["Region", "Species", "Experiments", "Cells or nuclei"],
          ((r.region_label, r.organism, r.n_samples, fmt_int(r.cells)) for r in rollups["by_region"].itertuples()))
    lines.extend(["", "Most records in `inner_ear_unspecified` describe inner-ear organoids without a cochlear or vestibular designation."])
    table("Material", ["Material", "Species", "Experiments", "Cells or nuclei"],
          ((r.sample_kind, r.organism, r.n_samples, fmt_int(r.cells)) for r in rollups["by_kind"].itertuples()))
    lines.extend(["", "Primary tissue, organoids and explant cultures are unevenly represented. Account for material when integrating studies."])
    table("Library technology", ["Species", "10x chemistry", "Preparation", "Experiments", "Cells or nuclei"],
          ((r.organism, r.tech_10x, r.cell_prep, r.n_samples, fmt_int(r.cells)) for r in rollups["by_tech"].itertuples()))
    table("Studies by sample count", ["SRA", "GEO", "Species", "Experiments", "Cells or nuclei", "Regions", "Title"],
          ((r.study_accession, r.gse_accession if isinstance(r.gse_accession, str) else "-",
            r.organism, r.n_samples, fmt_int(r.cells), r.regions, str(r.study_title)[:65])
           for r in by_study.head(20).itertuples()))
    lines.extend(["", f"The `by_study` worksheet covers all {len(by_study)} studies."])

    for column, limit in (("disease", 14), ("perturbation", 12)):
        values = informative_values(samples[column])
        table(column.title(), ["Reported value", "Experiments"],
              ((str(value)[:110], count) for value, count in values.value_counts().head(limit).items()))
        lines.extend(["", f"{len(values)} experiments have a substantive {column} entry."])

    table("Download sizes", ["Feature type", "Files", "GB"],
          ((kind, len(group), f"{group['size_bytes'].sum() / 1e9:.2f}") for kind in FEATURE_TYPES
           for group in [objects[objects['feature_type'] == kind]]))
    add(f"| All feature types | {len(objects)} | {all_gb:.2f} |")
    lines.extend(["", f"The default `{PRIMARY_FEATURE_TYPE}` selection contains {len(primary)} matrices "
                  f"({primary_gb:.2f} GB). The {len(download)} rows in `data/processed/download_manifest.csv` "
                  "record GCS and HTTPS locations, sizes, MD5 checksums, relative paths, regions and material.",
                  "", "```bash", "python scripts/07_download_h5ad.py --list-options",
                  "python scripts/07_download_h5ad.py --aria2 -w 8",
                  "python scripts/07_download_h5ad.py -w 8",
                  "python scripts/07_download_h5ad.py --aria2 --region cochlea organ_of_Corti stria_vascularis --kind primary_tissue",
                  "```", "", "Repeat the same command to resume. Region and material filters can restrict the transfer."])

    table("Manually accepted samples", ["Accession", "Species", "Recorded tissue", "Reason"],
          ((r.srx_accession, r.organism, r.tissue, str(r.review_note)[:110]) for r in tier_b.itertuples()))
    add("")
    add(f"The lexicon flagged {fmt_int(stats.get('tier_b_matched', 0))} weak-evidence records before the SRA cross-check.")
    if not decisions.empty:
        rejected = decisions[decisions["decision"] == "reject"]
        table("Excluded samples by recorded tissue", ["Tissue", "Experiments"],
              rejected["tissue"].fillna("(missing)").value_counts().head(15).items())
    lines.extend(["", "Exclusions included other organs with hearing-related medical histories or incompatible ontology codes, "
                  "central auditory tissue, mouse pinna skin, vestibular schwannoma tissue, and unqualified 'cristae' descriptions."])
    utricle = samples["disease"].fillna("").str.contains("schwannoma", case=False)
    if utricle.any():
        add(f"The {int(utricle.sum())} retained records mentioning schwannoma sampled human utricular epithelium during surgery.")
    lines.extend(["", "## Metadata checks", "",
                  "- Blood PBMCs, K562 cells and tracheal aspirates carried cochlear UBERON terms 0002233, 0001863 and 0002819, respectively. Ontology alone was insufficient for inclusion.",
                  "- Blood, skin and lymph-node records mentioned hearing loss, cochlear implantation or tinnitus in the clinical history.",
                  "- Cortical/cortex and Corti, substrings matching otic, placental labyrinth, retinal macula and mouse ear skin required contextual review.",
                  "- SRA text search recovered two records missed by the original labels. One was confirmed as brainstem tissue and excluded.",
                  "", "## Reproduction", "",
                  "Install the metadata dependencies in `requirements.txt`. Run scripts 01 through 06 in order to rebuild the inventory. "
                  "The term set is in `config/inner_ear_terms.yaml`. After a vocabulary or review change, restart from script 03. "
                  "Cached NCBI responses and object sizes can be reused. Setting `NCBI_API_KEY` enables the keyed NCBI rate limit.", ""])
    return "\n".join(lines)



def main() -> None:
    ensure_dirs()
    samples = build_samples()
    rollups = build_rollups(samples)
    all_objects = pd.read_parquet(DATA_INTERIM / "h5ad_objects.parquet")
    objects = all_objects[all_objects["srx_accession"].isin(samples["srx_accession"])]
    universe = pd.read_parquet(DATA_INTERIM / "samples_universe.parquet")
    manifest = read_json(DATA_RAW / "gcs_manifest.json")
    stats_path = DATA_INTERIM / "filter_stats.json"
    stats = read_json(stats_path) if stats_path.exists() else {}
    decisions = (
        pd.read_csv(REVIEW_DECISIONS, encoding="utf-8-sig")
        if REVIEW_DECISIONS.exists()
        else pd.DataFrame(columns=["srx_accession", "decision", "tissue"])
    )

    csv_path = DATA_PROCESSED / "inner_ear_samples.csv"
    samples.to_csv(csv_path, index=False, encoding="utf-8-sig")
    log(f"wrote {csv_path.name} ({len(samples)} rows)")

    download = build_download_manifest(samples, objects)
    download_path = DATA_PROCESSED / "download_manifest.csv"
    download.to_csv(download_path, index=False, encoding="utf-8-sig")
    log(f"wrote {download_path.name} ({len(download)} objects, "
        f"{download['size_mb'].sum() / 1000:.1f} GB across all feature types)")

    primary = objects[objects["feature_type"] == PRIMARY_FEATURE_TYPE]
    sheets = {
        "samples": samples,
        "by_study": rollups["by_study"],
        "by_region": rollups["by_region"],
        "by_kind": rollups["by_kind"],
        "by_tech": rollups["by_tech"],
        "download_manifest": download,
        "term_set": build_term_sheet(),
        "provenance": pd.DataFrame(
            [
                {"key": "report_status", "value": "final - review closed, ready to download"},
                {"key": "scbasecount_release", "value": RELEASE},
                {"key": "gcs_bucket", "value": f"gs://{BUCKET}"},
                {"key": "metadata_fetched_at",
                 "value": manifest["objects"][0]["fetched_at"] if manifest.get("objects") else ""},
                {"key": "scbasecount_samples_total", "value": len(universe)},
                {"key": "scbasecount_samples_human_mouse", "value": stats.get("universe_human_mouse")},
                {"key": "lexicon_matched", "value": stats.get("lexicon_matched")},
                {"key": "rejected_in_review", "value": int((decisions["decision"] == "reject").sum())},
                {"key": "samples_final", "value": len(samples)},
                {"key": "cells_final", "value": int(samples["obs_count"].fillna(0).sum())},
                {"key": "tier_a_auto_accepted", "value": int((samples["evidence_tier"] == "A").sum())},
                {"key": "tier_b_manually_confirmed", "value": int((samples["evidence_tier"] == "B").sum())},
                {"key": "recovered_via_sra",
                 "value": int((samples["source"] == "sra_crosscheck_recovery").sum())},
                {"key": "studies", "value": len(rollups["by_study"])},
                {"key": "h5ad_primary_feature_type", "value": PRIMARY_FEATURE_TYPE},
                {"key": "h5ad_primary_gb", "value": round(primary["size_bytes"].sum() / 1e9, 2)},
                {"key": "h5ad_all_feature_types_gb", "value": round(objects["size_bytes"].sum() / 1e9, 2)},
                {"key": "scope_note", "value": "out-of-atlas data is intentionally not tracked"},
            ]
        ),
    }
    xlsx_path = DATA_PROCESSED / "inner_ear_samples.xlsx"
    write_excel(xlsx_path, sheets)
    log(f"wrote {xlsx_path.name} with sheets: {', '.join(sheets)}")

    markdown = build_markdown(samples, rollups, objects, universe, manifest, stats, decisions, download)
    report_path = REPORTS_DIR / "summary.md"
    report_path.write_text(markdown, encoding="utf-8")
    log(f"wrote {report_path.name} ({len(markdown.splitlines())} lines)")

    log("")
    log(f"final: {len(samples)} samples, {int(samples['obs_count'].fillna(0).sum()):,} cells, "
        f"{len(rollups['by_study'])} studies")
    log(f"  Tier A auto-accepted {int((samples['evidence_tier'] == 'A').sum())}, "
        f"Tier B manually confirmed {int((samples['evidence_tier'] == 'B').sum())}")
    log(f"  {PRIMARY_FEATURE_TYPE} download: {len(primary)} files, {primary['size_bytes'].sum() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
