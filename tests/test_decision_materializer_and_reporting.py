from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from cosra.decision_materializer import materialize_annotation_decisions
from cosra.reporting import FORMAL_CELL_INDEX_COLUMNS, refresh_committed_cell_indexes
from cosra.utils import sha256_file, write_json_atomic


def test_materialize_compact_gpt_decision_uses_ranked_markers(config, tmp_path: Path) -> None:
    cohort_id = "cohort-a"
    repair_dir = config.paths.output_dir / "repair" / cohort_id
    repair_dir.mkdir(parents=True)
    write_json_atomic(
        repair_dir / "annotation_decision.template.json",
        {
            "cohort_id": cohort_id,
            "catalog_version": "1.1.0",
            "catalog_hash": "catalog-hash",
            "marker_manifest_hash": "marker-hash",
            "labels": {"0": {}},
            "allowed_cell_types": [
                {
                    "cosra_id": "COSRA:0230",
                    "display_name": "Fibroblast lineage",
                    "annotation_level": "L2",
                }
            ],
        },
    )
    pd.DataFrame(
        {
            "cluster": ["0", "0", "0"],
            "gene_symbol": ["Dcn", "Col1a2", "Lum"],
            "marker_rank": [1, 2, 3],
        }
    ).to_parquet(repair_dir / "markers_ttest_top100.parquet", index=False)
    spec_path = tmp_path / "calls.json"
    write_json_atomic(
        spec_path,
        {
            "schema_version": 1,
            "reviewer": "Codex/GPT",
            "cohorts": {cohort_id: {"0": ["COSRA:0230", "Probable"]}},
        },
    )

    result = materialize_annotation_decisions(config, spec_path)
    decision = json.loads(
        (repair_dir / "annotation_decision.gpt.json").read_text(encoding="utf-8")
    )

    assert result["valid"]
    assert decision["labels"]["0"]["cosra_id"] == "COSRA:0230"
    assert decision["labels"]["0"]["supporting_markers"] == ["Dcn", "Col1a2", "Lum"]
    assert "conservative L2 call" in decision["labels"]["0"]["rationale"]


def test_refresh_cell_index_uses_committed_h5ad_obs(config) -> None:
    cohort_id = "cohort-b"
    cohort_dir = config.paths.output_dir / "cohorts" / cohort_id
    repair_dir = config.paths.output_dir / "repair" / cohort_id
    cohort_dir.mkdir(parents=True)
    repair_dir.mkdir(parents=True)
    index = pd.Index(["c1", "c2"], name="cell_id")
    obs = pd.DataFrame(index=index)
    values = {
        "sample_id": ["S1", "S1"],
        "source_cell_id": ["a", "b"],
        "cluster_original": ["old", "old"],
        "cluster": ["0", "0"],
        "cosra_cell_type_id": ["COSRA:0230", "COSRA:0230"],
        "cell_type_level_1": ["Mesenchymal", "Mesenchymal"],
        "cell_type_level_2": ["Fibroblast lineage", "Fibroblast lineage"],
        "cell_type_level_3": ["", ""],
        "cell_type": ["Fibroblast lineage", "Fibroblast lineage"],
        "annotation_resolution": ["L2", "L2"],
        "annotation_confidence": ["Confirmed", "Confirmed"],
        "annotation_method": ["Leiden + Scanpy t-test + GPT"] * 2,
        "annotation_marker_method": ["Scanpy rank_genes_groups t-test"] * 2,
        "catalog_version": ["1.1.0", "1.1.0"],
        "repair_decision_hash": ["decision", "decision"],
    }
    for column in FORMAL_CELL_INDEX_COLUMNS:
        obs[column] = values[column]
    adata = ad.AnnData(
        X=sparse.csr_matrix(np.array([[1], [2]], dtype=np.int32)),
        obs=obs,
        var=pd.DataFrame(index=["g1"]),
    )
    h5ad_path = cohort_dir / f"{cohort_id}.annotated.h5ad"
    adata.write_h5ad(h5ad_path, compression="gzip")
    manifest_path = cohort_dir / f"{cohort_id}.manifest.json"
    write_json_atomic(manifest_path, {"cohort_id": cohort_id})
    write_json_atomic(
        repair_dir / "repair_manifest.json",
        {"status": "committed", "cohort_id": cohort_id},
    )

    paths = refresh_committed_cell_indexes(config)
    frame = pd.read_csv(paths[0], keep_default_na=False)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert frame["cell_id"].tolist() == ["c1", "c2"]
    assert frame["catalog_version"].unique().tolist() == ["1.1.0"]
    assert frame["cell_type"].unique().tolist() == ["Fibroblast lineage"]
    assert manifest["cell_index_sha256"] == sha256_file(paths[0])
    assert manifest["cell_index_catalog_version"] == "1.1.0"
