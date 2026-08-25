"""Per-sample, count-layer-only QC with adaptive two-signal filtering."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from .config import CosraConfig
from .h5ad_io import read_obs, read_unique_counts, read_var
from .utils import atomic_output, utc_now, write_json_atomic


@dataclass(frozen=True)
class SampleQCResult:
    sample_id: str
    table_path: Path
    summary_path: Path
    sample_status: str
    n_source: int
    n_pass: int
    retention: float


def median_and_mad(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return math.nan, math.nan
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return median, mad


def _low_flag(values: np.ndarray, multiplier: float) -> tuple[np.ndarray, float]:
    transformed = np.log1p(np.asarray(values, dtype=np.float64))
    median, mad = median_and_mad(transformed)
    threshold = median - multiplier * mad if mad > 0 else -math.inf
    return transformed < threshold, threshold


def _high_flag(values: np.ndarray, multiplier: float) -> tuple[np.ndarray, float]:
    transformed = np.log1p(np.asarray(values, dtype=np.float64))
    median, mad = median_and_mad(transformed)
    threshold = median + multiplier * mad if mad > 0 else math.inf
    return transformed > threshold, threshold


def _high_raw_flag(values: np.ndarray, multiplier: float) -> tuple[np.ndarray, float]:
    arr = np.asarray(values, dtype=np.float64)
    median, mad = median_and_mad(arr)
    threshold = median + multiplier * mad if mad > 0 else math.inf
    return arr > threshold, threshold


def gene_class_masks(var: pd.DataFrame) -> dict[str, np.ndarray]:
    if "gene_symbols" not in var.columns:
        raise ValueError("H5AD var lacks gene_symbols")
    symbols = var["gene_symbols"].fillna("").astype(str).to_numpy()
    lower = np.char.lower(symbols.astype(str))
    return {
        "mt": np.char.startswith(lower, "mt-"),
        "ribo": np.fromiter((bool(re.match(r"^Rp[sl]", symbol)) for symbol in symbols), bool, len(symbols)),
        "hb": np.fromiter((bool(re.match(r"^Hb[ab]-?", symbol)) for symbol in symbols), bool, len(symbols)),
    }


def _fraction(matrix: sparse.csr_matrix, mask: np.ndarray, totals: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.zeros(matrix.shape[0], dtype=np.float32)
    numerator = np.asarray(matrix[:, mask].sum(axis=1)).ravel()
    return np.divide(numerator, totals, out=np.zeros_like(numerator, dtype=np.float64), where=totals > 0).astype(np.float32)


def expected_doublet_rate(n_cells: int, config: CosraConfig) -> float:
    raw = config.qc.doublet_rate_per_1000 * (n_cells / 1000)
    return float(np.clip(raw, config.qc.doublet_rate_min, config.qc.doublet_rate_max))


def _scrublet_scores(
    matrix: sparse.csr_matrix,
    *,
    expected_rate: float,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    scores = np.full(matrix.shape[0], np.nan, dtype=np.float32)
    predicted = np.zeros(matrix.shape[0], dtype=bool)
    report: dict[str, Any] = {"status": "not_run", "expected_doublet_rate": expected_rate}
    if matrix.shape[0] < 100:
        report["status"] = "skipped_too_few_cells"
        return scores, predicted, report
    try:
        import scrublet as scr

        scrub = scr.Scrublet(matrix, expected_doublet_rate=expected_rate, random_state=random_seed)
        values, calls = scrub.scrub_doublets(verbose=False)
        scores = np.asarray(values, dtype=np.float32)
        predicted = np.asarray(calls, dtype=bool)
        report.update(
            {
                "status": "completed",
                "threshold": float(scrub.threshold_) if scrub.threshold_ is not None else None,
                "n_predicted": int(predicted.sum()),
            }
        )
    except ImportError:
        report["status"] = "dependency_unavailable"
    except Exception as exc:
        report.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
    return scores, predicted, report


def run_sample_qc(
    sample_id: str,
    source_path: Path,
    output_dir: Path,
    config: CosraConfig,
) -> SampleQCResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    obs = read_obs(source_path)
    var = read_var(source_path)
    matrix = read_unique_counts(source_path)
    if matrix.shape != (len(obs), len(var)):
        raise ValueError(f"shape mismatch for {sample_id}: X={matrix.shape}, obs={len(obs)}, var={len(var)}")
    if not obs.index.is_unique or not var.index.is_unique:
        raise ValueError(f"non-unique obs or var index for {sample_id}")

    totals = np.asarray(matrix.sum(axis=1)).ravel().astype(np.int64)
    genes = np.diff(matrix.indptr).astype(np.int64)
    masks = gene_class_masks(var)
    mt_fraction = _fraction(matrix, masks["mt"], totals)
    ribo_fraction = _fraction(matrix, masks["ribo"], totals)
    hb_fraction = _fraction(matrix, masks["hb"], totals)

    hard_pass = (genes >= config.qc.min_genes) & (totals >= config.qc.min_unique_umi)
    low_genes = np.zeros(len(obs), dtype=bool)
    low_umi = np.zeros(len(obs), dtype=bool)
    high_mt = np.zeros(len(obs), dtype=bool)
    high_complexity = np.zeros(len(obs), dtype=bool)
    thresholds: dict[str, float | None] = {}
    if hard_pass.any():
        eligible = np.flatnonzero(hard_pass)
        flag, threshold = _low_flag(genes[eligible], config.qc.mad_multiplier_low)
        low_genes[eligible] = flag
        thresholds["low_genes_log1p"] = threshold
        flag, threshold = _low_flag(totals[eligible], config.qc.mad_multiplier_low)
        low_umi[eligible] = flag
        thresholds["low_umi_log1p"] = threshold
        flag, threshold = _high_raw_flag(mt_fraction[eligible], config.qc.mad_multiplier_low)
        high_mt[eligible] = flag
        thresholds["high_mt_fraction"] = threshold
        high_gene_flag, high_gene_threshold = _high_flag(genes[eligible], config.qc.mad_multiplier_high)
        high_umi_flag, high_umi_threshold = _high_flag(totals[eligible], config.qc.mad_multiplier_high)
        high_complexity[eligible] = high_gene_flag | high_umi_flag
        thresholds["high_genes_log1p"] = high_gene_threshold
        thresholds["high_umi_log1p"] = high_umi_threshold
    else:
        thresholds = {key: None for key in ("low_genes_log1p", "low_umi_log1p", "high_mt_fraction", "high_genes_log1p", "high_umi_log1p")}

    adaptive_signal_count = low_genes.astype(np.int8) + low_umi.astype(np.int8) + high_mt.astype(np.int8)
    adaptive_fail = adaptive_signal_count >= 2
    qc_pass = hard_pass & ~adaptive_fail

    scores, scrublet_predicted, scrublet_report = _scrublet_scores(
        matrix[qc_pass],
        expected_rate=expected_doublet_rate(int(qc_pass.sum()), config),
        random_seed=config.random_seed,
    )
    full_scores = np.full(len(obs), np.nan, dtype=np.float32)
    full_scrublet = np.zeros(len(obs), dtype=bool)
    full_scores[qc_pass] = scores
    full_scrublet[qc_pass] = scrublet_predicted

    existing_genes = pd.to_numeric(obs.get("gene_count_Unique", np.nan), errors="coerce").to_numpy()
    existing_umi = pd.to_numeric(obs.get("umi_count_Unique", np.nan), errors="coerce").to_numpy()
    gene_mismatch = np.isfinite(existing_genes) & (existing_genes != genes)
    umi_mismatch = np.isfinite(existing_umi) & ~np.isclose(existing_umi, totals, rtol=0, atol=1e-5)

    qc = pd.DataFrame(
        {
            "cell_id": obs.index.astype(str),
            "sample_id": sample_id,
            "n_genes_unique": genes,
            "total_counts_unique": totals,
            "mt_fraction": mt_fraction,
            "ribo_fraction": ribo_fraction,
            "hb_fraction": hb_fraction,
            "hard_pass": hard_pass,
            "low_genes": low_genes,
            "low_umi": low_umi,
            "high_mt": high_mt,
            "adaptive_signal_count": adaptive_signal_count,
            "adaptive_fail": adaptive_fail,
            "high_complexity": high_complexity,
            "scrublet_score": full_scores,
            "scrublet_predicted": full_scrublet,
            "doublet_confirmed": False,
            "ambient_suspect": False,
            "qc_pass": qc_pass,
            "source_gene_count_mismatch": gene_mismatch,
            "source_umi_count_mismatch": umi_mismatch,
        },
        index=obs.index,
    )
    n_source = len(qc)
    n_pass = int(qc_pass.sum())
    retention = n_pass / n_source if n_source else 0.0
    sample_status = (
        "passed"
        if n_pass >= config.qc.min_sample_cells and retention >= config.qc.min_sample_retention
        else "failed_qc"
    )
    table_path = output_dir / f"{sample_id}.qc.parquet"
    with atomic_output(table_path) as partial:
        qc.to_parquet(partial, index=False, compression="zstd")
    summary_path = output_dir / f"{sample_id}.qc.json"
    summary = {
        "schema_version": 1,
        "created_at": utc_now(),
        "sample_id": sample_id,
        "source_path": str(source_path.resolve()),
        "config_hash": config.digest,
        "n_source": n_source,
        "n_hard_pass": int(hard_pass.sum()),
        "n_adaptive_fail": int((hard_pass & adaptive_fail).sum()),
        "n_pass": n_pass,
        "retention": retention,
        "sample_status": sample_status,
        "n_gene_count_mismatch": int(gene_mismatch.sum()),
        "n_umi_count_mismatch": int(umi_mismatch.sum()),
        "thresholds": thresholds,
        "scrublet": scrublet_report,
        "doublets_removed_before_coarse_clustering": False,
        "ambient_correction_run": False,
    }
    write_json_atomic(summary_path, summary)
    return SampleQCResult(sample_id, table_path, summary_path, sample_status, n_source, n_pass, retention)


def load_qc_table(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    required = {"cell_id", "sample_id", "qc_pass", "doublet_confirmed"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"QC table missing columns: {sorted(missing)}")
    return frame
