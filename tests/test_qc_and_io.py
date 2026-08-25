from __future__ import annotations

import numpy as np
from scipy import sparse

from cosra.h5ad_io import inspect_h5ad, read_unique_counts
from cosra.qc import _high_raw_flag, _low_flag, median_and_mad, run_sample_qc

from conftest import write_test_h5ad


def test_mad_zero_has_no_adaptive_outliers() -> None:
    values = np.array([10, 10, 10, 10])
    median, mad = median_and_mad(values)
    assert median == 10
    assert mad == 0
    low, low_threshold = _low_flag(values, 3)
    high, high_threshold = _high_raw_flag(values, 3)
    assert not low.any() and low_threshold == -np.inf
    assert not high.any() and high_threshold == np.inf


def test_sparse_count_reader_and_qc_boundaries(tmp_path, config) -> None:
    counts = np.array(
        [
            [0, 0, 0, 1, 2],
            [0, 0, 0, 1, 1],
            [0, 1, 0, 2, 2],
            [0, 1, 0, 2, 2],
        ]
    )
    path = write_test_h5ad(tmp_path / "test.h5ad", counts)
    matrix = read_unique_counts(path)
    assert sparse.isspmatrix_csr(matrix)
    assert matrix.dtype == np.int32
    result = run_sample_qc("TEST", path, tmp_path / "qc", config)
    table = result.table_path
    assert table.exists()
    import pandas as pd

    qc = pd.read_parquet(table)
    assert bool(qc.loc[0, "hard_pass"])
    assert not bool(qc.loc[1, "hard_pass"])
    assert qc["source_gene_count_mismatch"].sum() == 0
    assert qc["source_umi_count_mismatch"].sum() == 0


def test_structural_audit_does_not_scan_counts_by_default(tmp_path) -> None:
    path = write_test_h5ad(tmp_path / "test.h5ad", np.ones((3, 5), dtype=np.int32))
    report = inspect_h5ad(path)
    assert report["readable"] and report["shape_consistent"]
    assert "counts_integer_valued" not in report
