"""Refresh only final QC distribution PNG/source pairs from backed cohort H5AD files."""

from __future__ import annotations

from pathlib import Path

import anndata as ad

from cosra.config import load_config
from cosra.reporting import _write_source, render_qc_distributions


QC_COLUMNS = ["sample_id", "n_genes_unique", "total_counts_unique", "mt_fraction"]


def main() -> None:
    config = load_config()
    cohort_root = config.paths.output_dir / "cohorts"
    paths = sorted(cohort_root.glob("*/*.annotated.h5ad"))
    if len(paths) != 15:
        raise RuntimeError(f"expected 15 final cohort H5AD files, found {len(paths)}")
    for h5ad_path in paths:
        adata = ad.read_h5ad(h5ad_path, backed="r")
        try:
            qc_frame = adata.obs[QC_COLUMNS].copy()
        finally:
            adata.file.close()
        figure_path = h5ad_path.parent / "figures" / "01-qc-distributions.png"
        render_qc_distributions(qc_frame, figure_path, config)
        _write_source(qc_frame, figure_path)
        print(f"refreshed {h5ad_path.parent.name}")


if __name__ == "__main__":
    main()
