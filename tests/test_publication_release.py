from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def test_publication_obs_promotes_fine_labels_and_preserves_coarse() -> None:
    from cosra.publication_release import apply_fine_patch_to_obs

    index = pd.Index(["c1", "c2"], name="cell_id")
    obs = pd.DataFrame(
        {
            "atlas_cluster": pd.Categorical(["0", "1"]),
            "atlas_cell_type_level_1": pd.Categorical(["Epithelial", "Epithelial"]),
            "atlas_cell_type_level_2": pd.Categorical(["Supporting cell", "Supporting cell"]),
            "atlas_cell_type_level_3": pd.Categorical(["", ""]),
            "atlas_cosra_cell_type_id": pd.Categorical(["COSRA:0001", "COSRA:0001"]),
            "atlas_annotation_confidence": pd.Categorical(["Confirmed", "Confirmed"]),
            "atlas_annotation_resolution": pd.Categorical(["L2", "L2"]),
            "atlas_review_status": pd.Categorical(["reviewed", "reviewed"]),
        },
        index=index,
    )
    patch = pd.DataFrame(
        {
            "fine_subcluster": ["supporting_cell::0", "supporting_cell::1"],
            "atlas_fine_coarse_cluster": ["0", "1"],
            "atlas_fine_l1": ["Epithelial", "Epithelial"],
            "atlas_fine_l2": ["Supporting cell", "Supporting cell"],
            "atlas_fine_l3_candidate": ["Deiters cell", ""],
            "atlas_fine_l3": ["Deiters cell", ""],
            "atlas_fine_display_name": ["Deiters cell", "Supporting cell"],
            "atlas_fine_cosra_id": ["COSRA:1001", "COSRA:0001"],
            "atlas_fine_annotation_level": ["L3", "L2"],
            "atlas_fine_annotation_confidence": ["High", "Low"],
            "atlas_fine_state": ["", "cycling"],
            "atlas_fine_reason_code": ["marker_confirmed", "parent_fallback"],
            "atlas_fine_age_applicability": ["compatible", "not_applicable_parent_fallback"],
            "atlas_fine_catalog_version": ["1.1.0", "1.1.0"],
        },
        index=index,
    )

    result = apply_fine_patch_to_obs(
        obs,
        patch,
        expert_review_hash="abc123",
        reviewer_identity_complete=True,
    )

    assert result["atlas_coarse_cell_type_level_2"].astype(str).tolist() == [
        "Supporting cell",
        "Supporting cell",
    ]
    assert result["atlas_cell_type_display"].astype(str).tolist() == [
        "Deiters cell",
        "Supporting cell",
    ]
    assert result["atlas_annotation_level"].astype(str).tolist() == ["L3", "L2"]
    assert result["atlas_expert_review_status"].astype(str).unique().tolist() == ["approved"]
    assert result["atlas_expert_review_hash"].astype(str).unique().tolist() == ["abc123"]


def test_publication_obs_rejects_misaligned_patch() -> None:
    import pytest

    from cosra.publication_release import apply_fine_patch_to_obs

    obs = pd.DataFrame(index=["c1", "c2"])
    patch = pd.DataFrame(index=["c2", "c1"])
    with pytest.raises(ValueError, match="not exactly aligned"):
        apply_fine_patch_to_obs(
            obs,
            patch,
            expert_review_hash="hash",
            reviewer_identity_complete=False,
        )


def test_logical_csr_hash_ignores_obs_changes(tmp_path) -> None:
    from cosra.publication_release import _logical_csr_sha256

    matrix = sparse.csr_matrix(np.asarray([[1, 0, 2], [0, 3, 0]], dtype=np.int32))
    first = tmp_path / "first.h5ad"
    second = tmp_path / "second.h5ad"
    ad.AnnData(matrix, obs=pd.DataFrame({"label": ["a", "b"]})).write_h5ad(
        first, compression="gzip"
    )
    ad.AnnData(matrix, obs=pd.DataFrame({"label": ["x", "y"]})).write_h5ad(
        second, compression="gzip"
    )

    assert _logical_csr_sha256(first) == _logical_csr_sha256(second)


def test_publication_boolean_normalization_does_not_treat_false_string_as_true() -> None:
    import pytest

    from cosra.publication_release import _as_bool_series

    values = pd.Series([True, False, "true", "False", "1", "0", "yes", "no", ""])
    assert _as_bool_series(values).tolist() == [
        True,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        False,
    ]
    with pytest.raises(ValueError, match="unrecognized boolean"):
        _as_bool_series(pd.Series(["maybe"]))


def test_study_author_metadata_covers_all_atlas_cohorts() -> None:
    from cosra.publication_release import STUDY_AUTHOR_METADATA

    authors = pd.DataFrame(STUDY_AUTHOR_METADATA)
    assert len(authors) == 15
    assert authors["study_accession"].is_unique
    assert authors["author_source_url"].ne("").all()
    assert authors["linked_publication_title"].ne("").all()
    assert authors["publication_first_author"].ne("").all()
    assert authors["publication_last_author"].ne("").all()
    assert authors["corresponding_author"].ne("").all()
    assert authors["publication_doi_curated"].ne("").all()
    assert authors["publication_pubmed_id_curated"].ne("").all()


def test_repository_verification_rejects_placeholder_doi(config, tmp_path) -> None:
    import pytest

    from cosra.publication_release import verify_downloaded_release

    with pytest.raises(ValueError, match="real public repository DOI"):
        verify_downloaded_release(config, tmp_path, doi="DOI_INPUT_REQUIRED")


def test_v1_cleanup_requires_repository_verification(config) -> None:
    import pytest

    from cosra.publication_release import cleanup_v1_atlas_after_doi

    with pytest.raises(RuntimeError, match="has not been completed"):
        cleanup_v1_atlas_after_doi(config, confirm_doi="10.5281/zenodo.123")


def test_latex_manuscript_parsing_reads_title_abstract_and_headings() -> None:
    import pytest

    from cosra.publication_release import parse_latex_manuscript

    source = "\n".join(
        [
            r"\documentclass{article} % \section{Results}",
            r"\title{An atlas of \emph{Mus musculus} cochlea}",
            r"\begin{document}",
            r"\begin{abstract}",
            "",
            r"Counts use \texttt{GeneFull\_Ex50pAS}; 95.14\% of 321,152 cells have a label.",
            "",
            r"\end{abstract}",
            r"\section{Background \& Summary}\label{background--summary}",
            r"\subsection{Input data}",
            r"\section{Methods}",
            r"\end{document}",
        ]
    )
    parsed = parse_latex_manuscript(source)

    assert parsed["title"] == "An atlas of Mus musculus cochlea"
    assert parsed["abstract"] == "Counts use GeneFull_Ex50pAS; 95.14% of 321,152 cells have a label."
    assert parsed["headings"] == {"Background & Summary", "Methods"}
    assert "321,152" in parsed["text"]
    with pytest.raises(ValueError, match="Abstract"):
        parse_latex_manuscript(r"\title{Atlas}")
