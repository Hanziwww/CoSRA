"""A2. Per-sample quality-control metrics before and after filtering.

Answers reviewer comment R2.1g (no figure compared QC metrics across samples)
and reconciles the sample-level pass total with the atlas cell count.

For every source cell of the 47 selected experiments the script reads the
detected-gene and unique-UMI counts from the source H5AD ``obs`` and the
mitochondrial counts from the 13 ``mt-`` columns of the CSC count matrix
(column slices only; the full matrix is never loaded). It re-applies the saved
per-sample thresholds to label each cell as retained, removed by the hard
floors, removed by the adaptive two-signal rule, or removed later as a
confirmed doublet, and checks every count against the saved QC records.

Outputs (outputs/cosra/revision/r1/a2_qc/):
  per_cell_qc.parquet          one row per source cell (367,699 rows)
  per_sample_qc.csv            one row per selected experiment
  qc_reconciliation.csv        one row per cohort: source, QC pass, doublets, atlas
  a2_qc_receipt.json
"""

from __future__ import annotations

import json

import _common as C  # noqa: I001  (sets thread limits before numpy)
import h5py
import numpy as np
import pandas as pd

ATLAS_OBS = C.ATLAS_V10_DIR / "atlas_obs.parquet"
SELECTED_47 = C.TABLES / "selected_sra_samples_47.csv"
INCLUDED_46 = C.TABLES / "included_samples_46.csv"
H5AD_ROOT = C.ROOT / "data" / "h5ad"
MIN_GENES = 200
MIN_UMI = 500


def decode(values: np.ndarray) -> np.ndarray:
    return np.asarray([v.decode() if isinstance(v, bytes) else str(v) for v in values])


def read_column(node) -> np.ndarray:
    """Read a plain or categorical AnnData column as strings."""

    if isinstance(node, h5py.Group):
        categories = decode(node["categories"][:])
        return categories[node["codes"][:]]
    return decode(node[:])


def source_cells(sample_id: str) -> pd.DataFrame:
    """Per-cell genes, UMIs and mitochondrial fraction from one source H5AD."""

    with h5py.File(H5AD_ROOT / f"{sample_id}.h5ad", "r") as handle:
        obs = handle["obs"]
        barcodes = read_column(obs[obs.attrs.get("_index", "_index")])
        genes = obs["gene_count_Unique"][:].astype(np.int64)
        umis = obs["umi_count_Unique"][:].astype(np.int64)
        symbols = read_column(handle["var"]["gene_symbols"])
        x = handle["X"]
        if x.attrs["encoding-type"] != "csc_matrix":
            raise ValueError(f"{sample_id}: expected a CSC matrix")
        indptr = x["indptr"][:]
        mito = np.zeros(len(barcodes), dtype=np.float64)
        for column in np.flatnonzero(np.char.startswith(np.char.lower(symbols.astype(str)), "mt-")):
            start, end = int(indptr[column]), int(indptr[column + 1])
            if end > start:
                np.add.at(mito, x["indices"][start:end], x["data"][start:end])
    fraction = np.divide(mito, umis, out=np.zeros_like(mito), where=umis > 0).astype(np.float32)
    return pd.DataFrame(
        {"sample_id": sample_id, "barcode": barcodes, "n_genes": genes, "n_umis": umis, "mt_fraction": fraction}
    )


def qc_record(sample_id: str) -> dict:
    path = next(C.COHORT_ROOT.glob(f"*/evidence/qc/{sample_id}.qc.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def label_cells(cells: pd.DataFrame, record: dict) -> pd.Series:
    """Re-apply the saved hard floors and adaptive thresholds (cosra/qc.py rules)."""

    hard = (cells["n_genes"] >= MIN_GENES) & (cells["n_umis"] >= MIN_UMI)
    thresholds = record.get("thresholds") or {}
    if thresholds.get("low_genes_log1p") is None:
        adaptive_fail = pd.Series(False, index=cells.index)
    else:
        low_genes = np.log1p(cells["n_genes"].astype(np.float64)) < thresholds["low_genes_log1p"]
        low_umi = np.log1p(cells["n_umis"].astype(np.float64)) < thresholds["low_umi_log1p"]
        high_mt = cells["mt_fraction"].astype(np.float64) > thresholds["high_mt_fraction"]
        adaptive_fail = hard & ((low_genes.astype(int) + low_umi.astype(int) + high_mt.astype(int)) >= 2)
    status = np.where(~hard, "removed_hard_floor", np.where(adaptive_fail, "removed_adaptive", "qc_pass"))
    return pd.Series(status, index=cells.index)


def iqr_summary(values: pd.Series, prefix: str) -> dict:
    if values.empty:
        return {f"{prefix}_median": np.nan, f"{prefix}_q25": np.nan, f"{prefix}_q75": np.nan}
    q25, median, q75 = np.percentile(values.to_numpy(dtype=float), [25, 50, 75])
    return {f"{prefix}_median": median, f"{prefix}_q25": q25, f"{prefix}_q75": q75}


def main() -> None:
    out = C.output_dir("a2_qc")
    selected = pd.read_csv(SELECTED_47, keep_default_na=False)
    included = pd.read_csv(INCLUDED_46, keep_default_na=False).set_index("sample_id")
    atlas = pd.read_parquet(
        ATLAS_OBS,
        columns=["sample_id", "source_cell_id", "n_genes_unique", "total_counts_unique", "mt_fraction",
                 "cohort_id", "assay_mode", "age_stage"],
    )
    atlas["sample_id"] = atlas["sample_id"].astype(str)
    atlas["source_cell_id"] = atlas["source_cell_id"].astype(str)

    with C.resource_guard("a2_qc", ram_gb=6.0) as guard:
        frames, sample_rows = [], []
        for row in selected.itertuples(index=False):
            sample = row.sample_id
            record = qc_record(sample)
            cells = source_cells(sample)
            if len(cells) != record["n_source"]:
                raise AssertionError(f"{sample}: {len(cells)} source cells vs QC record {record['n_source']}")
            cells["qc_status"] = label_cells(cells, record)
            n_pass = int((cells["qc_status"] == "qc_pass").sum())
            if n_pass != record["n_pass"]:
                raise AssertionError(f"{sample}: recomputed {n_pass} QC passes vs recorded {record['n_pass']}")
            kept = set(atlas.loc[atlas["sample_id"] == sample, "source_cell_id"])
            in_atlas = cells["barcode"].isin(kept)
            if (in_atlas & (cells["qc_status"] != "qc_pass")).any():
                raise AssertionError(f"{sample}: atlas contains cells that fail QC")
            cells.loc[in_atlas, "qc_status"] = "retained"
            cells.loc[cells["qc_status"] == "qc_pass", "qc_status"] = "removed_confirmed_doublet"
            if int(in_atlas.sum()) != len(kept):
                raise AssertionError(f"{sample}: {len(kept)} atlas cells but {int(in_atlas.sum())} matched")
            cells["study_accession"] = row.study_accession
            cells["cohort_id"] = row.cohort_id
            cells["cell_or_nucleus"] = row.cell_or_nucleus
            frames.append(cells)

            retained = cells[cells["qc_status"] == "retained"]
            counts = cells["qc_status"].value_counts()
            sample_rows.append(
                {
                    "sample_id": sample,
                    "study_accession": row.study_accession,
                    "cohort_id": row.cohort_id,
                    "cell_or_nucleus": row.cell_or_nucleus,
                    "assay_mode": included.loc[sample, "assay_mode"] if sample in included.index else "",
                    "age_stage": included.loc[sample, "age_stage"] if sample in included.index else "",
                    "sample_status": record["sample_status"],
                    "n_source": record["n_source"],
                    "n_removed_hard_floor": int(counts.get("removed_hard_floor", 0)),
                    "n_removed_adaptive": int(counts.get("removed_adaptive", 0)),
                    "n_qc_pass": record["n_pass"],
                    "n_removed_confirmed_doublet": int(counts.get("removed_confirmed_doublet", 0)),
                    "n_atlas": int(counts.get("retained", 0)),
                    "retention_atlas": int(counts.get("retained", 0)) / record["n_source"],
                    "scrublet_predicted": (record.get("scrublet") or {}).get("n_predicted"),
                    **{f"threshold_{k}": v for k, v in (record.get("thresholds") or {}).items()},
                    **iqr_summary(cells["n_genes"], "source_genes"),
                    **iqr_summary(cells["n_umis"], "source_umis"),
                    **iqr_summary(retained["n_genes"], "atlas_genes"),
                    **iqr_summary(retained["n_umis"], "atlas_umis"),
                    **iqr_summary(retained["mt_fraction"] * 100, "atlas_mt_percent"),
                }
            )
        per_cell = pd.concat(frames, ignore_index=True)
        per_sample = pd.DataFrame(sample_rows)

        # The atlas QC fields must agree with the source counts for every retained cell.
        retained = per_cell[per_cell["qc_status"] == "retained"].merge(
            atlas, left_on=["sample_id", "barcode"], right_on=["sample_id", "source_cell_id"], validate="one_to_one"
        )
        if not (retained["n_genes"].to_numpy() == retained["n_genes_unique"].to_numpy()).all():
            raise AssertionError("atlas detected-gene counts differ from the source counts")
        if not (retained["n_umis"].to_numpy() == retained["total_counts_unique"].to_numpy()).all():
            raise AssertionError("atlas UMI counts differ from the source counts")
        mt_gap = float(np.abs(retained["mt_fraction_x"] - retained["mt_fraction_y"]).max())
        assay = atlas.groupby("sample_id", observed=True)["assay_mode"].first()
        per_cell["assay_mode"] = per_cell["sample_id"].map(assay).fillna("excluded")
        per_cell["age_stage"] = per_cell["sample_id"].map(atlas.groupby("sample_id", observed=True)["age_stage"].first())

        reconciliation = (
            per_sample.groupby(["study_accession", "cohort_id"], as_index=False)[
                ["n_source", "n_removed_hard_floor", "n_removed_adaptive", "n_qc_pass",
                 "n_removed_confirmed_doublet", "n_atlas"]
            ].sum()
        )
        evidence = {}
        for path in C.COHORT_ROOT.glob("*/evidence/integration_evidence.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            evidence[path.parent.parent.name] = data.get("n_doublets_confirmed_removed")
        reconciliation["doublets_recorded_by_cohort_stage"] = reconciliation["cohort_id"].map(evidence)
        mismatch = reconciliation.dropna(subset=["doublets_recorded_by_cohort_stage"])
        mismatch = mismatch[mismatch["n_removed_confirmed_doublet"] != mismatch["doublets_recorded_by_cohort_stage"]]
        if not mismatch.empty:
            raise AssertionError(f"doublet counts disagree with cohort records:\n{mismatch}")

        per_cell = per_cell.drop(columns=["barcode"])
        for column in ("sample_id", "study_accession", "cohort_id", "cell_or_nucleus", "assay_mode", "age_stage",
                       "qc_status"):
            per_cell[column] = per_cell[column].astype("category")
        C.write_table(per_cell, out / "per_cell_qc.parquet")
        C.write_table(per_sample, out / "per_sample_qc.csv")
        C.write_table(reconciliation, out / "qc_reconciliation.csv")

    totals = per_sample[["n_source", "n_removed_hard_floor", "n_removed_adaptive", "n_qc_pass",
                         "n_removed_confirmed_doublet", "n_atlas"]].sum().astype(int).to_dict()
    atlas_samples = per_sample[per_sample["n_atlas"] > 0]
    results = {
        "totals": totals,
        "atlas_cells_expected": int(included["n_cells"].astype(int).sum()),
        "max_abs_mt_fraction_difference_vs_atlas": mt_gap,
        "median_retention_atlas": float(atlas_samples["retention_atlas"].median()),
        "retention_range_atlas": [float(atlas_samples["retention_atlas"].min()),
                                  float(atlas_samples["retention_atlas"].max())],
        "median_genes_per_cell_range": [float(atlas_samples["atlas_genes_median"].min()),
                                        float(atlas_samples["atlas_genes_median"].max())],
        "median_umis_per_cell_range": [float(atlas_samples["atlas_umis_median"].min()),
                                       float(atlas_samples["atlas_umis_median"].max())],
        "median_mt_percent_range": [float(atlas_samples["atlas_mt_percent_median"].min()),
                                    float(atlas_samples["atlas_mt_percent_median"].max())],
    }
    if totals["n_atlas"] != results["atlas_cells_expected"]:
        raise AssertionError(f"atlas total {totals['n_atlas']} differs from {results['atlas_cells_expected']}")
    C.write_receipt(
        out, "a2_qc",
        inputs=[ATLAS_OBS, SELECTED_47, INCLUDED_46],
        outputs=[out / "per_cell_qc.parquet", out / "per_sample_qc.csv", out / "qc_reconciliation.csv"],
        parameters={"min_genes": MIN_GENES, "min_unique_umi": MIN_UMI, "source_matrices": "data/h5ad/<SRX>.h5ad"},
        results=results,
        guard_state=guard,
    )
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
