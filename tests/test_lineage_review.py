from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cosra.analysis import (
    apply_lineage_clustering_decision,
    validate_lineage_clustering_decision,
)


def _evidence(path: str) -> dict:
    return {
        "lineages": [
            {
                "lineage": "Sensory epithelial",
                "status": "needs_review",
                "candidate_path": path,
                "resolutions": [
                    {
                        "resolution": 0.4,
                        "stable_gate": True,
                    }
                ],
            }
        ]
    }


def test_lineage_decision_requires_every_refinable_lineage(tmp_path, config) -> None:
    candidate = tmp_path / "lineage.parquet"
    pd.DataFrame({"cell_id": ["c1", "c2"], "r0.4_s0": ["0", "1"]}).to_parquet(candidate)
    evidence = _evidence(candidate.name)
    valid = {
        "phase": "lineage",
        "lineage_choices": {
            "Sensory epithelial": {
                "action": "refine",
                "resolution": 0.4,
                "seed": 0,
                "rationale": "Stable split",
            }
        },
    }
    choices = validate_lineage_clustering_decision(evidence, valid, tmp_path, config)
    assert choices["Sensory epithelial"]["action"] == "refine"
    with pytest.raises(ValueError, match="choice mismatch"):
        validate_lineage_clustering_decision(
            evidence, {"phase": "lineage", "lineage_choices": {}}, tmp_path, config
        )


def test_lineage_refinement_replaces_instead_of_crossing_coarse_labels(
    tmp_path, config, monkeypatch
) -> None:
    candidate = tmp_path / "lineage.parquet"
    cell_ids = ["c1", "c2", "c3", "c4"]
    pd.DataFrame(
        {
            "cell_id": cell_ids,
            "r0.4_s0": ["0", "1", "0", "1"],
        }
    ).to_parquet(candidate)
    adata = ad.AnnData(
        X=sparse.csr_matrix(np.ones((4, 1), dtype=np.int32)),
        obs=pd.DataFrame(
            {"cluster": pd.Categorical(["coarse_a", "coarse_a", "coarse_b", "coarse_b"])},
            index=cell_ids,
        ),
    )
    adata.uns["cosra"] = {}
    decision = {
        "phase": "lineage",
        "lineage_choices": {
            "Sensory epithelial": {
                "action": "refine",
                "resolution": 0.4,
                "seed": 0,
                "rationale": "Stable lineage-wide split",
            }
        },
    }
    monkeypatch.setattr("cosra.analysis._write_h5ad_atomic", lambda *args, **kwargs: None)

    result = apply_lineage_clustering_decision(
        adata, _evidence(candidate.name), decision, config, tmp_path
    )

    assert set(result.obs["cluster"].astype(str)) == {
        "sensory-epithelial_0",
        "sensory-epithelial_1",
    }
    assert not result.obs["cluster"].astype(str).str.contains("__").any()
