"""Assemble the CoSRA 1.2.0 data release for Zenodo.

Builds outputs/cosra/publication/scientific_data_v1.2.0/ with the files described in the Data Records of the Data
Descriptor, then writes documentation/file_inventory.csv (every file with its group, format, dimensions, size,
SHA-256 and licence), zenodo_upload_manifest.csv (read by scripts/zenodo_upload_release.py --release 1.2.0) and
release_manifest.json.

* Zenodo lists files without folders: the upload script deposits every file under its base name, so the
  inventory names files by base name and gives the local folder as `group`. Base names must be unique.

* The count atlas and its annotation records are unchanged from 1.1.0; they stay in outputs/cosra/atlas/v1.1.0 and
  are hashed in place (the upload script resolves atlas files there).
* Large files (viewer H5AD, model) are hard-linked when possible instead of copied.
* ZIP archives are written with sorted entries and fixed timestamps, so rebuilding gives identical bytes.
* The build refuses to run when a required input is missing (for example a validation table that is still running).

Run from the repository root: python scripts/revision/build_release_v120.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common as C  # noqa: E402,I001
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

VERSION = "1.2.0"
PREVIOUS_DOI = "10.5281/zenodo.22109269"
V11 = C.RELEASE_ROOT
V12 = C.ROOT / "outputs" / "cosra" / "publication" / "scientific_data_v1.2.0"
ATLAS_DIR = C.ROOT / "outputs" / "cosra" / "atlas" / "v1.1.0"
REV = C.REVISION_ROOT
DOCS = C.ROOT / "docs" / "release"
FIXED_TIME = (2026, 11, 19, 0, 0, 0)

# atlas/expert_fine_annotation_review.csv of 1.1.0 is left out: it is identical to
# tables/expert_fine_annotation_review_68.csv and stays available in version 1.1.0.
# atlas/publication_validation_report.json documents the export of version 1.1.0 and stays in that version (the
# local copy is rewritten by every `publication validate` run, so it no longer matches the deposited file).
UNCHANGED_ATLAS = ["cosra_mouse_cochlea_atlas_v1.1.0.h5ad", "expert_fine_annotation_review.decision.json",
                   "publication_export_manifest.json"]
UNCHANGED_TABLES = ["Table_1_included_cohorts.csv", "selected_sra_samples_47.csv", "included_samples_46.csv",
                    "cohort_included_samples_metadata.csv", "cohort_sample_metadata_with_authors.csv",
                    "sample_design_review_46.csv", "cohorts_15.csv", "source_study_citations.csv",
                    "expert_fine_annotation_review_68.csv", "fine_annotation_evidence.csv", "cell_types.csv",
                    "fine_subcluster_markers_top100.parquet"]
NEW_TABLES = {
    "atlas_obs_data_dictionary.csv": REV / "release" / "atlas_obs_data_dictionary.csv",
    "source_files_47.csv": REV / "release" / "source_files_47.csv",
    "selection_funnel.csv": REV / "a1_selection" / "selection_funnel.csv",
    "selection_log.csv": REV / "a1_selection" / "selection_log.csv",
    "design_by_cohort.csv": REV / "a1_selection" / "design_by_cohort.csv",
    "per_sample_qc.csv": REV / "a2_qc" / "per_sample_qc.csv",
    "qc_reconciliation.csv": REV / "a2_qc" / "qc_reconciliation.csv",
    "stage_marker_expression.parquet": REV / "a6_stage_markers" / "stage_marker_expression.parquet",
    "stage_marker_specificity.csv": REV / "a6_stage_markers" / "stage_marker_specificity.csv",
}
# Analysis folder -> folder name inside the validation archive.
VALIDATION_FOLDERS = {"a1_selection": "selection", "a2_qc": "sample_qc", "a3_integration": "integration",
                      "a5_capped": "capped_retraining", "a6_stage_markers": "stage_markers",
                      "a7_query": "query_mapping", "a8_spatial": "spatial_profiles"}
EXPECTED_MAPPING = Path(__file__).resolve().parent / "a7_expected_mapping_gse234926.csv"
SRA_QUERY = C.ROOT / "data" / "raw" / "ncbi" / "queries.json"
VALIDATION_README = """Validation tables of the CoSRA Data Descriptor (version 1.2.0)

Each folder holds the output tables of one analysis. The analyses run for the Data Descriptor also hold a JSON
receipt with their inputs, parameters, results and Python version; cross_validation and annotation_markers are
outputs of the atlas build and have no receipt.

selection          selection funnel and log of the source experiments; design by cohort
sample_qc          per-cell and per-sample quality control, reconciled with the atlas
integration        integration metrics by component, within-cohort structure (structure_by_model.csv adds the
                   model with the sample as batch variable), per-type purity and mixing, lineage purity,
                   cohort checks, the scib-metrics benchmark and the agreement of two training seeds
                   (seed_agreement.csv)
capped_retraining  comparison of the released model with a model trained on at most 10,000 cells per cohort
stage_markers      expression, detection and rank of the marker panel within each life stage. The summary
                   table has one row per display label; the counts in the article are those of its types
query_mapping      mapping of GSE234926: the correspondence fixed before mapping, labels per nucleus, summaries
spatial_profiles   marker sets and scores in the GeoMx profiles of GSE312646. aoi_shares.csv and the share
                   columns of region_contrast.csv hold a non-negative least-squares deconvolution that is not
                   used in the article, because its fits were poor (median R2 0.04)
cross_validation   folds, predictions and recall of the test in which the labels of whole cohorts were masked
annotation_markers ranked marker genes of the 56 atlas clusters, with the cells sampled for each ranking
"""
VALIDATION_EXCLUDE = {"latent_capped.npy"}
# Whole-cohort masking outputs of the atlas build, behind the label-transfer test of the Technical Validation.
# (The metrics JSON is left out: it carries internal development gates, which the manuscript does not report.)
# Marker rankings of the coarse clusters (against the rest of the atlas and against sibling clusters) that, with the
# released subcluster table, were the evidence for annotation; with their sampling records.
ANNOTATION_MARKERS = ["atlas_cluster_markers_top100.parquet", "atlas_marker_sampling.csv",
                      "atlas_cluster_markers_sibling_top100.parquet", "atlas_sibling_marker_sampling.csv",
                      "atlas_fine_subcluster_marker_sampling.csv"]
CROSS_VALIDATION = ["validation_folds.csv", "cross_validation_predictions.parquet",
                    "cross_validation_cohort_recall.csv.gz", "cross_validation_confusion_source.csv.gz"]
REQUIRED_VALIDATION = [REV / "a5_capped" / "comparison.csv", REV / "a7_query" / "query_summary.csv",
                       REV / "a7_query" / "a7_query_mapping_receipt.json"]
DOCUMENTS = {
    "README.md": DOCS / "DATASET_README_v1.2.0.md",
    "DATA_DICTIONARY.md": DOCS / "DATA_DICTIONARY_v1.2.0.md",
    "CHANGELOG.md": DOCS / "CHANGELOG_v1.2.0.md",
    "DATA_LICENSE_CC_BY_4.0.txt": V11 / "documentation" / "DATA_LICENSE_CC_BY_4.0.txt",
    "zenodo_metadata.json": DOCS / "zenodo_metadata_v1.2.0.json",
}

PURPOSE = {
    "atlas/cosra_mouse_cochlea_atlas_v1.1.0.h5ad": "Raw counts, metadata, embeddings and final graph (unchanged)",
    "atlas/cosra_mouse_cochlea_atlas_v1.2.0_viewer.h5ad": "Log-normalized expression, published UMAP and display labels",
    "atlas/expert_fine_annotation_review.decision.json": "Hash-linked decision record of the annotation review",
    "atlas/publication_export_manifest.json": "Export manifest of the count atlas",
    "tables/cosra_cells_v1.2.0.parquet": "Per-cell identifiers, design, life stage, assay, UMAP and labels",
    "tables/Table_1_included_cohorts.csv": "Cohort summary behind Table 1 (design counts in design_by_cohort.csv)",
    "tables/selected_sra_samples_47.csv": "Selected experiments with identifiers and harmonized metadata",
    "tables/included_samples_46.csv": "Atlas samples, design and QC-pass cells",
    "tables/cohort_included_samples_metadata.csv": "Cohort, publication-author and sample metadata",
    "tables/cohort_sample_metadata_with_authors.csv": "Cohort authorship, study titles and sample metadata",
    "tables/sample_design_review_46.csv": "Curated age and perturbation design of every sample",
    "tables/cohorts_15.csv": "Cohort summary",
    "tables/source_study_citations.csv": "Repository records and publications of every cohort",
    "tables/expert_fine_annotation_review_68.csv": "Annotation record of the 68 subclusters",
    "tables/fine_annotation_evidence.csv": "Marker evidence behind each fine annotation",
    "tables/cell_types.csv": "Entries of the closed cell-type catalogue",
    "tables/fine_subcluster_markers_top100.parquet": "Ranked markers of every subcluster",
    "tables/atlas_obs_data_dictionary.csv": "Definitions, groups and observed values of all obs fields",
    "tables/source_files_47.csv": "Download URL, size, SHA-256 and MD5 of every source matrix, checked against the bucket",
    "tables/selection_funnel.csv": "Experiments, studies and cells at each selection stage",
    "tables/selection_log.csv": "Selection stage and reason for each reviewed experiment",
    "tables/design_by_cohort.csv": "Reference, perturbation and mixed-pool samples and cells per study",
    "tables/per_sample_qc.csv": "Cells removed at each QC step, thresholds and QC medians per sample",
    "tables/qc_reconciliation.csv": "QC counts per cohort",
    "tables/stage_marker_expression.parquet": "Panel-marker expression and detection by type and life stage",
    "tables/stage_marker_specificity.csv": "Within-stage rank of each type's own panel markers",
    "validation/validation_tables.zip": "Tables and receipts behind the Technical Validation, one folder per analysis",
    "validation/validation_tables.xlsx": "The main validation tables as one workbook",
    "figures/figures_v1.2.0.zip": "The six figures of the article and two additional figures (PDF, SVG, PNG)",
    "figure_source_data/figure_source_data_v1.2.0.zip": "One source-data table per figure panel and the palette",
    "models/cosra_scanvi_cohort_id_seed0.tar.gz": "Mapping model, HVGs, manifest and configuration (unchanged)",
    "notebooks/cosra_v1_1_quickstart.ipynb": "Backed reading, cell selection and abundance-safe tabulation",
    "notebooks/cosra_v1_1_quickstart.py": "Script version of the quickstart notebook",
    "documentation/README.md": "Dataset guide",
    "documentation/DATA_DICTIONARY.md": "Guide to the data dictionary and the new tables",
    "documentation/CHANGELOG.md": "Changes from version 1.1.0",
    "documentation/DATA_LICENSE_CC_BY_4.0.txt": "Licence of the compilation",
    "documentation/zenodo_metadata.json": "Zenodo metadata of this version",
    "documentation/sra_query.txt": "The SRA text query used to recover unlabelled inner-ear experiments",
}


def place(source: Path, target: Path) -> Path:
    """Hard-link (or copy) source to target, replacing a stale target."""

    if not source.is_file():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.stat().st_size == source.stat().st_size and os.path.samefile(source, target):
            return target
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)
    return target


def write_zip(target: Path, members: list[tuple[str, Path]]) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in sorted(members):
            info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with path.open("rb") as handle, archive.open(info, "w") as out:
                shutil.copyfileobj(handle, out, 8 * 1024 * 1024)
    os.replace(partial, target)
    return target


def build_cells_table(target: Path) -> Path:
    import h5py

    viewer = REV / "release" / "cosra_mouse_cochlea_atlas_v1.2.0_viewer.h5ad"
    columns = ["sample_id", "study_accession", "cohort_id", "assay_mode", "age_stage", "atlas_experimental_group",
               "atlas_cell_type_level_1", "atlas_cell_type_level_2", "atlas_cell_type_level_3",
               "atlas_cell_type_display", "atlas_annotation_level", "atlas_abundance_eligible"]
    obs = C.h5_read_obs(viewer, columns)
    with h5py.File(C.ATLAS_V11, "r") as handle:
        umap = np.asarray(handle["obsm"]["X_umap"][:], dtype=np.float32)
        atlas_index = C.h5_read_node(handle["obs"][C._attr(handle["obs"], "_index", "_index")])
    if list(obs.index) != list(atlas_index):
        raise AssertionError("viewer and count atlas cell order differ")
    table = obs.reset_index(names="cell_id")
    table.insert(table.columns.get_loc("atlas_experimental_group") + 1, "UMAP1", umap[:, 0])
    table.insert(table.columns.get_loc("UMAP1") + 1, "UMAP2", umap[:, 1])
    table["atlas_abundance_eligible"] = table["atlas_abundance_eligible"].astype(str).str.lower().eq("true")
    for column in table.columns:
        if table[column].dtype == object:
            table[column] = table[column].astype("string")
    table["atlas_cell_type_level_3"] = table["atlas_cell_type_level_3"].replace("", pd.NA)
    return C.write_table(table, target)


def describe(path: Path) -> tuple[str, str]:
    suffix = path.suffix.lower()
    if suffix == ".h5ad":
        import h5py

        with h5py.File(path, "r") as handle:
            shape = handle["X"].attrs.get("shape")
        return "H5AD", f"{int(shape[0]):,} cells x {int(shape[1]):,} genes"
    if suffix == ".csv":
        return "CSV", f"{len(pd.read_csv(path, low_memory=False)):,} rows"
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        return "Parquet", f"{pq.ParquetFile(path).metadata.num_rows:,} rows"
    if suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            return "ZIP", f"{len(archive.namelist())} files"
    if suffix == ".xlsx":
        import openpyxl

        return "XLSX", f"{len(openpyxl.load_workbook(path, read_only=True).sheetnames)} sheets"
    if path.name.endswith(".tar.gz"):
        return "gzip archive", "archive"
    return {".json": "JSON", ".md": "Markdown", ".txt": "Text", ".ipynb": "Notebook", ".py": "Python"}.get(
        suffix, suffix.lstrip(".")), "-"


def licence(relative: str) -> str:
    if relative.startswith("models/"):
        return "BSD-3-Clause code; model metadata CC BY 4.0"
    if relative.startswith("notebooks/"):
        return "BSD-3-Clause"
    if relative == "atlas/cosra_mouse_cochlea_atlas_v1.1.0.h5ad" or relative.endswith("_viewer.h5ad"):
        return "CC BY 4.0 for the CoSRA compilation; source records keep their repository terms"
    return "CC BY 4.0"


def manifest_entry(path: Path) -> dict:
    record = C.fingerprint(path)
    if "sha256" not in record:  # files above the full-hash limit
        import hashlib

        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while chunk := handle.read(16 * 1024 * 1024):
                digest.update(chunk)
        record["sha256"] = digest.hexdigest()
    return record


def main() -> None:
    missing = [p for p in REQUIRED_VALIDATION if not p.is_file()]
    if missing:
        raise SystemExit(f"required validation outputs missing: {[C.relative(p) for p in missing]}")
    files: dict[str, Path] = {}

    # atlas
    for name in UNCHANGED_ATLAS:
        files[f"atlas/{name}"] = ATLAS_DIR / name
    files["atlas/cosra_mouse_cochlea_atlas_v1.2.0_viewer.h5ad"] = place(
        REV / "release" / "cosra_mouse_cochlea_atlas_v1.2.0_viewer.h5ad",
        V12 / "atlas" / "cosra_mouse_cochlea_atlas_v1.2.0_viewer.h5ad")

    # tables
    for name in UNCHANGED_TABLES:
        files[f"tables/{name}"] = place(V11 / "tables" / name, V12 / "tables" / name)
    for name, source in NEW_TABLES.items():
        files[f"tables/{name}"] = place(source, V12 / "tables" / name)
    files["tables/cosra_cells_v1.2.0.parquet"] = build_cells_table(V12 / "tables" / "cosra_cells_v1.2.0.parquet")

    # validation tables
    members = []
    for folder, archive_folder in VALIDATION_FOLDERS.items():
        for path in sorted((REV / folder).rglob("*")):
            relative = path.relative_to(REV / folder)
            if path.is_file() and relative.parts[0] != "work" and path.name not in VALIDATION_EXCLUDE \
                    and not path.name.endswith((".partial", ".log")):
                members.append((f"{archive_folder}/{relative.as_posix()}", path))
    members.append(("query_mapping/expected_correspondence.csv", EXPECTED_MAPPING))
    # Tables behind two statements of the Technical Validation that the analysis folders do not hold.
    members.append(("integration/seed_agreement.csv", V11 / "figure_source_data" / "figure_3d_graph_stability.csv"))
    members.append(("integration/structure_by_model.csv",
                    V12 / "figure_source_data" / "figure_3c_covariate_retention.csv"))
    readme = V12 / "validation" / "README.txt"
    readme.parent.mkdir(parents=True, exist_ok=True)
    readme.write_text(VALIDATION_README, encoding="utf-8")
    members.append(("README.txt", readme))
    for name in CROSS_VALIDATION:
        members.append((f"cross_validation/{name}", C.ATLAS_V10_DIR / name))
    for name in ANNOTATION_MARKERS:
        members.append((f"annotation_markers/{name}", C.ATLAS_V10_DIR / name))
    files["validation/validation_tables.zip"] = write_zip(V12 / "validation" / "validation_tables.zip", members)
    files["validation/validation_tables.xlsx"] = place(
        REV / "workbook" / "validation_tables.xlsx", V12 / "validation" / "validation_tables.xlsx")

    # figures and source data
    figure_dir = V12 / "figures"
    members = [(p.relative_to(figure_dir).as_posix(), p) for p in sorted(figure_dir.rglob("*"))
               if p.is_file() and not {"preview", "qc"} & set(p.relative_to(figure_dir).parts)
               and p.suffix != ".zip"]
    files["figures/figures_v1.2.0.zip"] = write_zip(figure_dir / "figures_v1.2.0.zip", members)
    source_dir = V12 / "figure_source_data"
    members = [(p.relative_to(source_dir).as_posix(), p) for p in sorted(source_dir.rglob("*"))
               if p.is_file() and p.suffix != ".zip"]
    files["figure_source_data/figure_source_data_v1.2.0.zip"] = write_zip(
        source_dir / "figure_source_data_v1.2.0.zip", members)

    # model, notebooks, documentation
    files["models/cosra_scanvi_cohort_id_seed0.tar.gz"] = place(
        V11 / "models" / "cosra_scanvi_cohort_id_seed0.tar.gz", V12 / "models" / "cosra_scanvi_cohort_id_seed0.tar.gz")
    for name in ("cosra_v1_1_quickstart.ipynb", "cosra_v1_1_quickstart.py"):
        files[f"notebooks/{name}"] = place(V11 / "notebooks" / name, V12 / "notebooks" / name)
    for name, source in DOCUMENTS.items():
        target = V12 / "documentation" / name
        if target.exists():
            target.unlink()
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        files[f"documentation/{name}"] = target
    query = json.loads(SRA_QUERY.read_text(encoding="utf-8"))
    query_file = V12 / "documentation" / "sra_query.txt"
    query_file.write_text("NCBI Sequence Read Archive text query, run on 18 August 2026 "
                          f"({query['count']:,} records):\n\n{query['sra']}\n", encoding="utf-8")
    files["documentation/sra_query.txt"] = query_file

    # file inventory, upload manifest, release manifest
    entries = {rel: manifest_entry(path) for rel, path in sorted(files.items())}
    previous = pd.read_csv(V11 / "zenodo_upload_manifest.csv")
    previous_hash = dict(zip(previous["relative_release_path"].str.replace("\\", "/", regex=False),
                             previous["sha256"].str.lower()))
    rows = []
    for rel, entry in entries.items():
        kind, dimensions = describe(files[rel])
        rows.append({"file": Path(rel).name, "group": Path(rel).parts[0], "format": kind, "dimensions": dimensions,
                     "size_bytes": entry["size_bytes"],
                     "sha256": entry["sha256"], "purpose": PURPOSE.get(rel, ""), "license": licence(rel),
                     "unchanged_from_1_1_0": previous_hash.get(rel) == entry["sha256"]})
    table2 = pd.DataFrame(rows)
    if (table2["purpose"] == "").any():
        raise AssertionError(f"files without a purpose: {table2.loc[table2['purpose'] == '', 'file'].tolist()}")
    inventory_file = "documentation/file_inventory.csv"
    files[inventory_file] = C.write_table(table2, V12 / "documentation" / "file_inventory.csv")
    entries[inventory_file] = manifest_entry(files[inventory_file])
    for stale in ("tables/Table_2_data_records.csv", "tables/table_manifest.json",
                  "documentation/documentation_manifest.json", "validation/validation_tables_r1.zip",
                  "supplementary/CoSRA_Supplementary_Tables.xlsx"):
        (V12 / stale).unlink(missing_ok=True)

    upload = pd.DataFrame([{"relative_release_path": rel, "local_path": C.relative(files[rel]),
                            "size_bytes": entries[rel]["size_bytes"], "sha256": entries[rel]["sha256"]}
                           for rel in sorted(entries)])
    names = upload["relative_release_path"].map(lambda r: Path(r).name)
    if names.duplicated().any() or len(upload) + 2 > 100:
        raise AssertionError("Zenodo basenames must be unique and the record must stay under 100 files")
    inventory = C.write_table(upload, V12 / "zenodo_upload_manifest.csv")
    release_manifest = {
        "schema_version": 2, "created_at": C.utc_now(), "atlas_version": VERSION, "previous_version_doi": PREVIOUS_DOI,
        "n_files": int(len(upload)), "total_size_bytes": int(upload["size_bytes"].sum()),
        "inventory_path": C.relative(inventory), "inventory_sha256": manifest_entry(inventory)["sha256"],
        "unchanged_from_1_1_0": [rel for rel in entries if previous_hash.get(rel) == entries[rel]["sha256"]],
        "removed_from_1_1_0": sorted(set(previous_hash) - set(entries)),
    }
    C.write_json(V12 / "release_manifest.json", release_manifest)
    print(f"{len(upload)} files ({upload['size_bytes'].sum() / 1e9:.2f} GB) + 2 manifests; "
          f"{int(table2['unchanged_from_1_1_0'].sum())} unchanged from 1.1.0")


if __name__ == "__main__":
    main()
