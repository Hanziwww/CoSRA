"""Build and validate the lightweight Scientific Data release candidate.

The publication stage never reruns QC, integration, clustering, or marker
ranking.  It promotes the already validated v1.0.0 atlas by atomically copying
the existing compressed HDF5 objects except ``obs``/``uns``, then writing the
expert-reviewed metadata contract.  Counts, embeddings, graphs, source H5ADs,
and cohort H5ADs remain read-only.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import anndata as ad
import h5py
import numpy as np
import pandas as pd

from .atlas_prepare import atlas_root
from .config import CosraConfig
from .publication_sample_design import apply_publication_sample_design
from .utils import (
    recorded_path,
    ResourceMonitor,
    atomic_output,
    sha256_file,
    sha256_text,
    utc_now,
    write_json_atomic,
)


PUBLICATION_VERSION = "1.1.0"
PUBLICATION_SCHEMA_VERSION = 1
PUBLICATION_OBS_CONTRACT_VERSION = 2
PUBLICATION_FILENAME = f"cosra_mouse_cochlea_atlas_v{PUBLICATION_VERSION}.h5ad"
AUTHOR_PLACEHOLDER = "AUTHOR_INPUT_REQUIRED"
DOI_PLACEHOLDERS = {
    AUTHOR_PLACEHOLDER,
    "DOI_INPUT_REQUIRED",
    "GITHUB_INPUT_REQUIRED",
}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT_TEX_PATH = (
    PROJECT_ROOT / "docs" / "manuscript" / "latex" / "CoSRA_Scientific_Data_Descriptor.tex"
)


STUDY_AUTHOR_METADATA: tuple[dict[str, str], ...] = (
    {
        "study_accession": "SRP279938",
        "linked_publication_title": "Mapping the regulatory landscape of auditory hair cells from single-cell multi-omics data",
        "publication_first_author": "Shuze Wang",
        "publication_last_author": "Joerg Waldhaus",
        "corresponding_author": "Joerg Waldhaus",
        "corresponding_author_email": "joergwal@med.umich.edu",
        "author_source_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC8494220/",
        "publication_doi_curated": "10.1101/gr.271080.120",
        "publication_pubmed_id_curated": "33837132",
    },
    {
        "study_accession": "SRP303518",
        "linked_publication_title": "Single-Cell RNA-Seq of Cisplatin-Treated Adult Stria Vascularis Identifies Cell Type-Specific Regulatory Networks and Novel Therapeutic Gene Targets",
        "publication_first_author": "Ian A. Taukulis",
        "publication_last_author": "Michael Hoa",
        "corresponding_author": "Michael Hoa",
        "corresponding_author_email": "michael.hoa@nih.gov",
        "author_source_url": "https://www.frontiersin.org/journals/molecular-neuroscience/articles/10.3389/fnmol.2021.718241/full",
        "publication_doi_curated": "10.3389/fnmol.2021.718241",
        "publication_pubmed_id_curated": "34566577",
    },
    {
        "study_accession": "SRP307104",
        "linked_publication_title": "A cell-type-specific atlas of the inner ear transcriptional response to acoustic trauma",
        "publication_first_author": "Beatrice Milon",
        "publication_last_author": "Ronna Hertzano",
        "corresponding_author": "Ronna Hertzano",
        "corresponding_author_email": "rhertzano@som.umaryland.edu",
        "author_source_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC8709734/",
        "publication_doi_curated": "10.1016/j.celrep.2021.109758",
        "publication_pubmed_id_curated": "34592158",
    },
    {
        "study_accession": "SRP315352",
        "linked_publication_title": "Cochlear organoids reveal transcriptional programs of postnatal hair cell differentiation from supporting cells",
        "publication_first_author": "Gurmannat Kalra",
        "publication_last_author": "Albert S. B. Edge",
        "corresponding_author": "Albert S. B. Edge",
        "corresponding_author_email": "albert_edge@meei.harvard.edu",
        "author_source_url": "https://pubmed.ncbi.nlm.nih.gov/37952154/",
        "publication_doi_curated": "10.1016/j.celrep.2023.113421",
        "publication_pubmed_id_curated": "37952154",
    },
    {
        "study_accession": "SRP316064",
        "linked_publication_title": "High-resolution transcriptional dissection of in vivo Atoh1-mediated hair cell conversion in mature cochleae identifies Isl1 as a co-reprogramming factor",
        "publication_first_author": "Tetsuji Yamashita",
        "publication_last_author": "Jian Zuo",
        "corresponding_author": "Charles Gawad; Jian Zuo",
        "corresponding_author_email": "charles.gawad@stjude.org; jianzuo@creighton.edu",
        "author_source_url": "https://journals.plos.org/plosgenetics/article?id=10.1371/journal.pgen.1007552",
        "publication_doi_curated": "10.1371/journal.pgen.1007552",
        "publication_pubmed_id_curated": "30063705",
    },
    {
        "study_accession": "SRP332719",
        "linked_publication_title": "Cellular reprogramming with ATOH1, GFI1, and POU4F3 implicate epigenetic changes and cell-cell signaling as obstacles to hair cell regeneration in mature mammals",
        "publication_first_author": "Amrita A. Iyer",
        "publication_last_author": "Andrew K. Groves",
        "corresponding_author": "Andrew K. Groves",
        "corresponding_author_email": "akgroves@bcm.edu",
        "author_source_url": "https://elifesciences.org/articles/79712",
        "publication_doi_curated": "10.7554/eLife.79712",
        "publication_pubmed_id_curated": "36445327",
    },
    {
        "study_accession": "SRP334826",
        "linked_publication_title": "Cochlear transcript diversity and its role in auditory functions implied by an otoferlin short isoform",
        "publication_first_author": "Huihui Liu",
        "publication_last_author": "Hao Wu",
        "corresponding_author": "Hao Wu",
        "corresponding_author_email": "wuhao@sh9hospital.org.cn",
        "author_source_url": "https://www.nature.com/articles/s41467-023-38621-3",
        "publication_doi_curated": "10.1038/s41467-023-38621-3",
        "publication_pubmed_id_curated": "37248244",
    },
    {
        "study_accession": "SRP374451",
        "linked_publication_title": "3D reconstruction of the mouse cochlea from scRNA-seq data suggests morphogen-based principles in apex-to-base specification",
        "publication_first_author": "Shuze Wang",
        "publication_last_author": "Joerg Waldhaus",
        "corresponding_author": "Joerg Waldhaus",
        "corresponding_author_email": "joergwal@med.umich.edu",
        "author_source_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11187690/",
        "publication_doi_curated": "10.1016/j.devcel.2024.03.028",
        "publication_pubmed_id_curated": "38593801",
    },
    {
        "study_accession": "SRP375006",
        "linked_publication_title": "Profiling mouse cochlear cell maturation using 10x Genomics single-cell transcriptomics",
        "publication_first_author": "Zhenhang Xu",
        "publication_last_author": "Jian Zuo",
        "corresponding_author": "Jian Zuo",
        "corresponding_author_email": "jianzuo@creighton.edu",
        "author_source_url": "https://www.frontiersin.org/journals/cellular-neuroscience/articles/10.3389/fncel.2022.962106/full",
        "publication_doi_curated": "10.3389/fncel.2022.962106",
        "publication_pubmed_id_curated": "36060279",
    },
    {
        "study_accession": "SRP401834",
        "linked_publication_title": "SoxC transcription factors shape the epigenetic landscape to establish competence for sensory differentiation in the mammalian organ of Corti",
        "publication_first_author": "Xizi Wang",
        "publication_last_author": "Ksenia Gnedeva",
        "corresponding_author": "Neil Segil; Ksenia Gnedeva",
        "corresponding_author_email": "nsegil@usc.edu; gnedeva@usc.edu",
        "author_source_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC10450657/",
        "publication_doi_curated": "10.1073/pnas.2301301120",
        "publication_pubmed_id_curated": "37585469",
    },
    {
        "study_accession": "SRP407224",
        "linked_publication_title": "Spatially distinct otic mesenchyme cells show molecular and functional heterogeneity patterns before hearing onset",
        "publication_first_author": "Kevin P. Rose",
        "publication_last_author": "Ronna Hertzano",
        "corresponding_author": "Ronna Hertzano",
        "corresponding_author_email": "ronna.hertzano@nih.gov",
        "author_source_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC10502415/",
        "publication_doi_curated": "10.1016/j.isci.2023.107769",
        "publication_pubmed_id_curated": "37720106",
    },
    {
        "study_accession": "SRP440152",
        "linked_publication_title": "ISL1 and POU4F1 Directly Interact to Regulate the Differentiation and Survival of Inner Ear Sensory Neurons",
        "publication_first_author": "Mingqin Xu",
        "publication_last_author": "Lin Gan",
        "corresponding_author": "Lin Gan",
        "corresponding_author_email": "ligan@augusta.edu",
        "author_source_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC10883659/",
        "publication_doi_curated": "10.1523/JNEUROSCI.1718-23.2024",
        "publication_pubmed_id_curated": "38267260",
    },
    {
        "study_accession": "SRP533082",
        "linked_publication_title": "Jag1 represses Notch activation in lateral supporting cells and inhibits an outer hair cell fate in the medial cochlea",
        "publication_first_author": "Sandra de Haan",
        "publication_last_author": "Emma R. Andersson",
        "corresponding_author": "Emma R. Andersson",
        "corresponding_author_email": "emma.andersson@ki.se",
        "author_source_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11574350/",
        "publication_doi_curated": "10.1242/dev.202949",
        "publication_pubmed_id_curated": "39373109",
    },
    {
        "study_accession": "SRP537477",
        "linked_publication_title": "Blood-labyrinth barrier damage mediated by granzymes from cytotoxic lymphocytes results in hearing loss in systemic lupus erythematosus",
        "publication_first_author": "Zihe Zhao",
        "publication_last_author": "Xia Gao",
        "corresponding_author": "Xiaoyun Qian; Renjie Chai; Guoqiang Wan; Xia Gao",
        "corresponding_author_email": "qxy522@163.com; renjiec@seu.edu.cn; guoqiangwan@nju.edu.cn; gaoxia@nju.edu.cn",
        "author_source_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12377648/",
        "publication_doi_curated": "10.1073/pnas.2423240122",
        "publication_pubmed_id_curated": "40794837",
    },
    {
        "study_accession": "SRP543579",
        "linked_publication_title": "Defects in hair cells disrupt the development of auditory peripheral circuitry",
        "publication_first_author": "Riley T. Bottom",
        "publication_last_author": "Ulrich Müller",
        "corresponding_author": "Ulrich Müller",
        "corresponding_author_email": "",
        "author_source_url": "https://www.nature.com/articles/s41467-024-55275-x",
        "publication_doi_curated": "10.1038/s41467-024-55275-x",
        "publication_pubmed_id_curated": "39738090",
    },
)


def publication_atlas_root(config: CosraConfig) -> Path:
    return config.paths.output_dir / "atlas" / f"v{PUBLICATION_VERSION}"


def publication_root(config: CosraConfig) -> Path:
    return config.paths.output_dir / "publication" / f"scientific_data_v{PUBLICATION_VERSION}"


def publication_atlas_path(config: CosraConfig) -> Path:
    return publication_atlas_root(config) / PUBLICATION_FILENAME


def _reviewer_identity_complete(name: str) -> bool:
    value = str(name).strip()
    return bool(value) and value != AUTHOR_PLACEHOLDER


def _write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as partial:
        frame.to_csv(partial, index=False, encoding="utf-8", lineterminator="\n")


def _copy_atomic(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(destination) as partial:
        shutil.copyfile(source, partial)


def _refresh_table_manifest(table_root: Path, **summary: Any) -> dict[str, Any]:
    files = []
    for path in sorted(table_root.iterdir()):
        if path.is_file() and path.name != "table_manifest.json" and not path.name.endswith(".partial"):
            files.append(
                {
                    "path": str(path.resolve()),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    result = {
        "schema_version": PUBLICATION_SCHEMA_VERSION,
        "created_at": utc_now(),
        **summary,
        "files": files,
    }
    write_json_atomic(table_root / "table_manifest.json", result)
    return result


def _as_bool_series(values: pd.Series) -> pd.Series:
    """Normalize persisted boolean-like metadata without treating ``"False"`` as true."""

    series = pd.Series(values, index=values.index)
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.fillna(False).astype(bool)
    normalized = series.fillna("").astype(str).str.strip().str.lower()
    unknown = ~normalized.isin({"true", "false", "1", "0", "yes", "no", "y", "n", ""})
    if bool(unknown.any()):
        examples = sorted(set(normalized.loc[unknown]))[:5]
        raise ValueError(f"unrecognized boolean values: {examples}")
    return normalized.isin({"true", "1", "yes", "y"})


def _build_cohort_sample_metadata_with_authors(
    *,
    sample_table: pd.DataFrame,
    sample_design: pd.DataFrame,
    master: pd.DataFrame,
    audit: pd.DataFrame,
) -> pd.DataFrame:
    """Join publication authorship and source metadata to included atlas samples."""

    authors = pd.DataFrame(STUDY_AUTHOR_METADATA)
    if len(authors) != 15 or not authors["study_accession"].is_unique:
        raise ValueError("study author metadata must contain 15 unique study accessions")

    included_master = master.loc[
        master["srx_accession"].isin(sample_table["sample_id"])
    ].copy()
    if len(included_master) != len(sample_table) or not included_master["srx_accession"].is_unique:
        raise ValueError("included sample metadata must map one-to-one to the source master")

    source_columns = {
        "srx_accession": "sample_id",
        "study_accession": "study_accession",
        "study_title": "cohort_title",
        "gse_accession": "gse_accession",
        "bioproject": "bioproject_accession",
        "biosample": "biosample_accession",
        "sra_sample_accession": "sra_sample_accession",
        "gsm_accession": "geo_sample_accession",
        "sra_run_accessions": "sra_run_accessions",
        "local_h5ad_file_name": "source_h5ad_file",
        "sra_sample_title": "sample_title",
        "tissue": "tissue",
        "mapped_region": "cochlear_region",
        "attr_compartment": "cochlear_compartment",
        "tenx_chemistry_version_text": "tenx_chemistry",
        "pipeline_reference_genome_mentions": "source_reference_genome",
        "instrument": "sequencing_instrument",
        "sra_contact_name": "repository_contact_name",
        "sra_contact_email": "repository_contact_email",
    }
    source = included_master[list(source_columns)].rename(columns=source_columns)

    audit_columns = {
        "srx_accession": "sample_id",
        "cell_or_nucleus": "cell_or_nucleus",
        "technology": "technology",
        "biological_unit_id": "biological_unit_id",
        "source_evidence_status": "source_evidence_status",
        "source_evidence_urls": "source_evidence_urls",
    }
    included_audit = audit.loc[audit["srx_accession"].isin(sample_table["sample_id"])].copy()
    if len(included_audit) != len(sample_table) or not included_audit["srx_accession"].is_unique:
        raise ValueError("included samples must map one-to-one to the source audit")
    audit_metadata = included_audit[list(audit_columns)].rename(columns=audit_columns)

    design_columns = [
        "sample_id",
        "source_age",
        "source_age_stage",
        "curated_age",
        "curated_age_stage",
        "age_curation_action",
        "age_evidence",
        "design_evidence",
    ]
    design = sample_design[design_columns].copy()
    if len(design) != len(sample_table) or not design["sample_id"].is_unique:
        raise ValueError("publication sample design must contain one row per included sample")

    normalized = sample_table.rename(
        columns={
            "atlas_experimental_group": "experimental_group",
            "atlas_perturbation_class": "perturbation_class",
            "atlas_condition_display": "condition_display",
            "atlas_abundance_eligible": "abundance_eligible",
            "n_cells": "qc_pass_cells",
        }
    )[
        [
            "sample_id",
            "cohort_id",
            "sex",
            "strain",
            "genotype",
            "treatment",
            "condition_role",
            "experimental_group",
            "perturbation_class",
            "condition_display",
            "assay_mode",
            "target_enriched",
            "abundance_eligible",
            "qc_pass_cells",
        ]
    ]

    result = normalized.merge(source, on="sample_id", validate="one_to_one")
    result = result.merge(audit_metadata, on="sample_id", validate="one_to_one")
    result = result.merge(design, on="sample_id", validate="one_to_one")
    result = result.merge(authors, on="study_accession", validate="many_to_one")
    result["associated_author_or_contact"] = result["corresponding_author"].where(
        result["corresponding_author"].ne(""), result["repository_contact_name"]
    )
    result["associated_author_role"] = np.where(
        result["corresponding_author"].ne(""),
        "Publication corresponding author(s)",
        "SRA repository contact; no linked publication verified",
    )
    result.insert(0, "sample_status", "included_in_atlas")

    columns = [
        "cohort_id",
        "study_accession",
        "cohort_title",
        "linked_publication_title",
        "publication_first_author",
        "publication_last_author",
        "corresponding_author",
        "corresponding_author_email",
        "associated_author_or_contact",
        "associated_author_role",
        "author_source_url",
        "repository_contact_name",
        "repository_contact_email",
        "publication_doi_curated",
        "publication_pubmed_id_curated",
        "gse_accession",
        "bioproject_accession",
        "sample_id",
        "sample_status",
        "sra_run_accessions",
        "biosample_accession",
        "sra_sample_accession",
        "geo_sample_accession",
        "source_h5ad_file",
        "sample_title",
        "tissue",
        "cochlear_region",
        "cochlear_compartment",
        "source_age",
        "source_age_stage",
        "curated_age",
        "curated_age_stage",
        "age_curation_action",
        "sex",
        "strain",
        "genotype",
        "treatment",
        "condition_role",
        "experimental_group",
        "perturbation_class",
        "condition_display",
        "cell_or_nucleus",
        "assay_mode",
        "technology",
        "target_enriched",
        "abundance_eligible",
        "qc_pass_cells",
        "biological_unit_id",
        "tenx_chemistry",
        "source_reference_genome",
        "sequencing_instrument",
        "source_evidence_status",
        "age_evidence",
        "design_evidence",
        "source_evidence_urls",
    ]
    result = result[columns].sort_values(["study_accession", "sample_id"]).reset_index(drop=True)
    if len(result) != 46 or result["sample_id"].nunique() != 46:
        raise ValueError("cohort/sample author table must contain 46 unique included samples")
    if result["cohort_id"].nunique() != 15:
        raise ValueError("cohort/sample author table must contain 15 cohorts")
    if result["associated_author_or_contact"].eq("").any():
        raise ValueError("every included cohort must have an associated author or repository contact")
    return result


def build_expert_review(
    config: CosraConfig,
    *,
    reviewer_name: str = AUTHOR_PLACEHOLDER,
    reviewer_orcid: str = "",
    reviewer_affiliation: str = "",
    force: bool = False,
) -> dict[str, Any]:
    """Record manually assigned final labels while preserving development provenance."""

    source_root = atlas_root(config)
    destination_root = publication_atlas_root(config)
    source_decision_path = source_root / "atlas_fine_annotation.decision.json"
    source_summary_path = source_root / "atlas_fine_annotations.csv"
    if not source_decision_path.exists() or not source_summary_path.exists():
        raise FileNotFoundError("validated fine-annotation decision artifacts are missing")

    output_csv = destination_root / "expert_fine_annotation_review.csv"
    output_json = destination_root / "expert_fine_annotation_review.decision.json"
    source_decision_hash = sha256_file(source_decision_path)
    if output_json.exists() and output_csv.exists() and not force:
        existing = json.loads(output_json.read_text(encoding="utf-8"))
        if (
            existing.get("reviewer", {}).get("name") == reviewer_name
            and existing.get("source_development_decision_sha256") == source_decision_hash
        ):
            return existing | {
                "csv_path": str(output_csv.resolve()),
                "json_path": str(output_json.resolve()),
                "reused": True,
            }

    decision = json.loads(source_decision_path.read_text(encoding="utf-8"))
    cluster_summary = pd.read_csv(source_summary_path, keep_default_na=False)
    summary_by_id = cluster_summary.set_index("fine_subcluster")
    assignments = decision.get("assignments", [])
    if len(assignments) != 68:
        raise ValueError(f"expert review requires exactly 68 fine subclusters, found {len(assignments)}")
    if len({str(item["fine_subcluster"]) for item in assignments}) != 68:
        raise ValueError("fine decision contains duplicated fine_subcluster identifiers")

    reviewed_at = utc_now()
    reviewer = {
        "name": str(reviewer_name).strip() or AUTHOR_PLACEHOLDER,
        "orcid": str(reviewer_orcid).strip(),
        "affiliation": str(reviewer_affiliation).strip(),
        "role": "Cochlear-domain annotation reviewer",
    }
    rows: list[dict[str, Any]] = []
    canonical_assignments: list[dict[str, Any]] = []
    for item in assignments:
        fine_id = str(item["fine_subcluster"])
        if fine_id not in summary_by_id.index:
            raise ValueError(f"fine decision is absent from cluster summary: {fine_id}")
        l2 = str(item["l2"])
        l3 = str(item.get("l3") or "")
        display = l3 or l2
        expert_decision = "manual_l3_assignment" if l3 else "manual_parent_l2_fallback"
        row = {
            "fine_subcluster": fine_id,
            "coarse_l2": l2,
            "development_candidate_l3": l3,
            "development_candidate_display": display,
            "expert_final_l3": l3,
            "expert_final_display": display,
            "expert_decision": expert_decision,
            "annotation_level": "L3" if l3 else "L2",
            "confidence": str(item["confidence"]),
            "state": str(item.get("state", "")),
            "reason_code": str(item["reason_code"]),
            "evidence_markers": ";".join(map(str, item["evidence_markers"])),
            "rationale": str(item["rationale"]),
            "n_cells": int(summary_by_id.loc[fine_id, "n_cells"]),
            "n_samples": int(summary_by_id.loc[fine_id, "n_samples"]),
            "n_cohorts": int(summary_by_id.loc[fine_id, "n_cohorts"]),
            "reviewer_name": reviewer["name"],
            "reviewer_orcid": reviewer["orcid"],
            "reviewer_affiliation": reviewer["affiliation"],
            "reviewed_at": reviewed_at,
            "expert_review_status": (
                "approved" if _reviewer_identity_complete(reviewer["name"])
                else "pending_reviewer_identity"
            ),
        }
        rows.append(row)
        canonical_assignments.append(
            {
                "fine_subcluster": fine_id,
                "final_l2": l2,
                "final_l3": l3 or None,
                "final_display": display,
                "decision": expert_decision,
                "confidence": row["confidence"],
                "state": row["state"],
                "reason_code": row["reason_code"],
            }
        )

    payload: dict[str, Any] = {
        "schema_version": PUBLICATION_SCHEMA_VERSION,
        "atlas_version": PUBLICATION_VERSION,
        "catalog_version": str(decision["catalog_version"]),
        "created_at": reviewed_at,
        "reviewer": reviewer,
        "reviewer_identity_complete": _reviewer_identity_complete(reviewer["name"]),
        "review_scope": "All 68 within-L2 Leiden fine subclusters",
        "review_method": (
            "Han Wang independently examined the Scanpy t-test marker evidence "
            "and biological context for every cluster and manually assigned the "
            "final closed-vocabulary label or parent fallback. Development-stage "
            "candidate fields were not treated as annotations."
        ),
        "source_development_reviewer": str(decision.get("reviewer", "")),
        "source_development_decision_path": str(source_decision_path.resolve()),
        "source_development_decision_sha256": source_decision_hash,
        "assignments": canonical_assignments,
    }
    payload["decision_hash"] = sha256_text(payload)
    frame = pd.DataFrame(rows)
    frame["expert_decision_hash"] = payload["decision_hash"]
    _write_csv_atomic(frame, output_csv)
    payload["review_csv_sha256"] = sha256_file(output_csv)
    write_json_atomic(output_json, payload)
    return payload | {
        "csv_path": str(output_csv.resolve()),
        "json_path": str(output_json.resolve()),
        "reused": False,
    }


def apply_fine_patch_to_obs(
    obs: pd.DataFrame,
    patch: pd.DataFrame,
    *,
    expert_review_hash: str,
    reviewer_identity_complete: bool,
) -> pd.DataFrame:
    """Apply the publication label contract to an aligned atlas obs table."""

    obs = obs.copy()
    patch = patch.copy()
    obs.index = obs.index.astype(str)
    patch.index = patch.index.astype(str)
    if not obs.index.equals(patch.index):
        raise ValueError("fine annotation patch is not exactly aligned to atlas obs")
    required_patch = {
        "fine_subcluster",
        "atlas_fine_coarse_cluster",
        "atlas_fine_l1",
        "atlas_fine_l2",
        "atlas_fine_l3_candidate",
        "atlas_fine_l3",
        "atlas_fine_display_name",
        "atlas_fine_cosra_id",
        "atlas_fine_annotation_level",
        "atlas_fine_annotation_confidence",
        "atlas_fine_state",
        "atlas_fine_reason_code",
        "atlas_fine_age_applicability",
        "atlas_fine_catalog_version",
    }
    missing = required_patch - set(patch.columns)
    if missing:
        raise ValueError(f"fine annotation patch lacks fields: {sorted(missing)}")

    coarse_fields = {
        "atlas_cluster": "atlas_coarse_cluster",
        "atlas_cell_type_level_1": "atlas_coarse_cell_type_level_1",
        "atlas_cell_type_level_2": "atlas_coarse_cell_type_level_2",
        "atlas_cell_type_level_3": "atlas_coarse_cell_type_level_3",
        "atlas_cosra_cell_type_id": "atlas_coarse_cosra_cell_type_id",
        "atlas_annotation_confidence": "atlas_coarse_annotation_confidence",
        "atlas_annotation_resolution": "atlas_coarse_annotation_resolution",
        "atlas_review_status": "atlas_coarse_review_status",
    }
    for source, destination in coarse_fields.items():
        if source in obs.columns and destination not in obs.columns:
            obs[destination] = obs[source]

    mapping = {
        "fine_subcluster": "fine_subcluster",
        "atlas_fine_l1": "atlas_cell_type_level_1",
        "atlas_fine_l2": "atlas_cell_type_level_2",
        "atlas_fine_l3_candidate": "atlas_l3_candidate",
        "atlas_fine_l3": "atlas_cell_type_level_3",
        "atlas_fine_display_name": "atlas_cell_type_display",
        "atlas_fine_cosra_id": "atlas_cosra_cell_type_id",
        "atlas_fine_annotation_level": "atlas_annotation_level",
        "atlas_fine_annotation_confidence": "atlas_annotation_confidence",
        "atlas_fine_state": "atlas_state",
        "atlas_fine_reason_code": "atlas_annotation_reason_code",
        "atlas_fine_age_applicability": "atlas_age_applicability",
        "atlas_fine_catalog_version": "atlas_catalog_version",
    }
    for source, destination in mapping.items():
        obs[destination] = patch[source].astype(str).to_numpy()

    obs["atlas_annotation_resolution"] = obs["atlas_annotation_level"]
    obs["atlas_l3_status"] = np.where(
        obs["atlas_annotation_level"].astype(str).eq("L3"),
        "expert_reviewed_l3",
        "expert_reviewed_parent_l2_fallback",
    )
    obs["atlas_version"] = PUBLICATION_VERSION
    obs["atlas_annotation_method"] = (
        "scANVI_L2_plus_within_L2_Leiden_Scanpy_ttest_GPT_assisted_expert_reviewed"
    )
    obs["atlas_marker_method"] = "scanpy_t-test_full_gene_counts"
    obs["atlas_expert_review_status"] = (
        "approved" if reviewer_identity_complete else "pending_reviewer_identity"
    )
    obs["atlas_expert_review_hash"] = expert_review_hash

    categorical_columns = set(mapping.values()) | {
        "atlas_annotation_resolution",
        "atlas_l3_status",
        "atlas_version",
        "atlas_annotation_method",
        "atlas_marker_method",
        "atlas_expert_review_status",
        "atlas_expert_review_hash",
        *coarse_fields.values(),
    }
    for column in categorical_columns:
        if column in obs.columns:
            obs[column] = obs[column].fillna("").astype(str).astype("category")
    obs.index.name = "cell_id"
    return obs


def _logical_csr_sha256(path: Path, *, chunk_values: int = 8_000_000) -> str:
    """Hash the logical CSR arrays without materializing the count matrix."""

    digest = hashlib.sha256()
    with h5py.File(path, "r") as handle:
        x = handle["X"]
        digest.update(str(tuple(int(v) for v in x.attrs["shape"])).encode("ascii"))
        for name in ("data", "indices", "indptr"):
            dataset = x[name]
            digest.update(name.encode("ascii"))
            digest.update(str(dataset.dtype).encode("ascii"))
            digest.update(str(tuple(dataset.shape)).encode("ascii"))
            for start in range(0, int(dataset.shape[0]), chunk_values):
                values = np.asarray(dataset[start : min(start + chunk_values, dataset.shape[0])])
                digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def _validate_h5ad_structure(
    path: Path,
    *,
    expected_obs: pd.Index,
    expected_var: pd.Index,
) -> None:
    with h5py.File(path, "r") as handle:
        if "raw" in handle:
            raise ValueError("publication H5AD must not contain .raw")
        if "layers" in handle and list(handle["layers"].keys()):
            raise ValueError("publication H5AD must not contain expression layers")
        if not np.issubdtype(handle["X"]["data"].dtype, np.integer):
            raise ValueError("publication H5AD counts are not integer encoded")
    atlas = ad.read_h5ad(path, backed="r")
    try:
        if atlas.shape != (321_152, 32_285):
            raise ValueError(f"publication H5AD shape mismatch: {atlas.shape}")
        if not atlas.obs_names.equals(expected_obs):
            raise ValueError("publication H5AD cell order changed")
        if not atlas.var_names.equals(expected_var):
            raise ValueError("publication H5AD gene order changed")
        required_obsm = {
            "X_pca_unintegrated": 50,
            "X_scvi": 30,
            "X_scanvi": 30,
            "X_umap": 2,
        }
        for key, dimensions in required_obsm.items():
            if key not in atlas.obsm or atlas.obsm[key].shape != (321_152, dimensions):
                raise ValueError(f"publication H5AD has invalid {key}")
        for key in ("distances", "connectivities"):
            if key not in atlas.obsp or atlas.obsp[key].shape != (321_152, 321_152):
                raise ValueError(f"publication H5AD has invalid {key}")
    finally:
        atlas.file.close()


def build_publication_atlas(
    config: CosraConfig,
    expert_review: dict[str, Any],
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Atomically create the self-contained v1.1.0 atlas."""

    source_root = atlas_root(config)
    destination_root = publication_atlas_root(config)
    source_manifest_path = source_root / "final_export_manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    source_path = recorded_path(source_manifest["path"])
    destination_path = publication_atlas_path(config)
    manifest_path = destination_root / "publication_export_manifest.json"
    source_sha256 = sha256_file(source_path)
    if source_sha256 != str(source_manifest["sha256"]):
        raise ValueError("validated v1.0.0 atlas hash changed before publication promotion")
    if destination_path.exists() and manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            existing.get("source_atlas_sha256") == source_sha256
            and existing.get("expert_review_hash") == expert_review["decision_hash"]
            and existing.get("publication_obs_contract_version")
            == PUBLICATION_OBS_CONTRACT_VERSION
        ):
            return existing | {"reused": True}

    source_atlas = ad.read_h5ad(source_path, backed="r")
    try:
        source_obs = source_atlas.obs.copy()
        source_var = source_atlas.var_names.copy()
        source_uns = copy.deepcopy(dict(source_atlas.uns))
    finally:
        source_atlas.file.close()
    patch = pd.read_parquet(source_root / "atlas_fine_annotation_patch.parquet")
    publication_obs = apply_fine_patch_to_obs(
        source_obs,
        patch,
        expert_review_hash=str(expert_review["decision_hash"]),
        reviewer_identity_complete=bool(expert_review["reviewer_identity_complete"]),
    )
    publication_obs, sample_design, sample_design_report = apply_publication_sample_design(
        publication_obs,
        catalog_path=config.paths.catalog_dir / "cell_types.csv",
    )
    sample_design_path = destination_root / "sample_design_review.csv"
    _write_csv_atomic(sample_design, sample_design_path)

    cosra_uns = dict(source_uns.get("cosra_atlas", {}))
    cosra_uns.update(
        {
            "atlas_version": PUBLICATION_VERSION,
            "publication_obs_contract_version": PUBLICATION_OBS_CONTRACT_VERSION,
            "publication_created_at": utc_now(),
            "source_atlas_version": str(config.atlas.version),
            "source_atlas_sha256": source_sha256,
            "fine_annotation_method": (
                "within-L2 Leiden, Scanpy t-test markers, and manual expert assignment by Han Wang"
            ),
            "expert_review_hash": str(expert_review["decision_hash"]),
            "expert_reviewer": str(expert_review["reviewer"]["name"]),
            "expert_reviewer_identity_complete": bool(
                expert_review["reviewer_identity_complete"]
            ),
            "sample_design_hash": sample_design_report["sample_design_hash"],
            "sample_design_age_corrections": sample_design_report[
                "n_age_values_corrected"
            ],
            "sample_design_unknown_age_stages": sample_design_report[
                "unknown_age_stages_after_curation"
            ],
            "age_parent_fallback_cells": sample_design_report[
                "age_parent_fallback_cells"
            ],
            "perturbation_context_age_exception_cells": sample_design_report[
                "perturbation_context_age_exception_cells"
            ],
            "source_counts": (
                "Public SRA-derived STARsolo GeneFull_Ex50pAS matrices; "
                "X stores filtered Unique counts."
            ),
            "source_count_release": "scBaseCount 2026-01-12",
            "source_count_execution_scope": (
                "Upstream quantification; CoSRA processing began from the "
                "sample-level H5AD count matrices."
            ),
            "source_count_reproduction_spec": (
                "Version-pinned reproduction specification: SRA Toolkit "
                "3.4.1, STAR 2.7.11b, and refdata-gex-mm10-2020-A."
            ),
        }
    )
    source_uns["cosra_atlas"] = cosra_uns

    resource_path = destination_root / "publication_build_resources.json"
    with ResourceMonitor(
        resource_path,
        config.paths.output_dir,
        max_ram_gb=6.0,
        max_gpu_gb=0.1,
    ) as monitor:
        with atomic_output(destination_path, suffix=".partial") as partial:
            # A fresh HDF5 container avoids the free-space bloat caused by
            # deleting the large categorical obs table from a byte-for-byte
            # file copy. HDF5 object copy preserves the existing chunking and
            # compression while keeping X/embeddings/graphs logically exact.
            with h5py.File(source_path, "r") as source, h5py.File(partial, "w") as handle:
                for key, value in source.attrs.items():
                    handle.attrs[key] = value
                for key in source.keys():
                    if key not in {"obs", "uns"}:
                        source.copy(key, handle, name=key)
                kwargs = {
                    "compression": "gzip",
                    "compression_opts": config.output.compression_level,
                }
                ad.io.write_elem(handle, "obs", publication_obs, dataset_kwargs=kwargs)
                ad.io.write_elem(handle, "uns", source_uns, dataset_kwargs=kwargs)
                handle.flush()
            _validate_h5ad_structure(
                partial,
                expected_obs=publication_obs.index,
                expected_var=source_var,
            )
            source_x_hash = _logical_csr_sha256(source_path)
            output_x_hash = _logical_csr_sha256(partial)
            if source_x_hash != output_x_hash:
                raise ValueError("logical CSR counts changed during v1.1.0 promotion")

    manifest = {
        "schema_version": PUBLICATION_SCHEMA_VERSION,
        "created_at": utc_now(),
        "atlas_version": PUBLICATION_VERSION,
        "publication_obs_contract_version": PUBLICATION_OBS_CONTRACT_VERSION,
        "path": str(destination_path.resolve()),
        "sha256": sha256_file(destination_path),
        "size_bytes": destination_path.stat().st_size,
        "shape": [321_152, 32_285],
        "nnz": 826_289_153,
        "logical_csr_sha256": source_x_hash,
        "source_atlas_path": str(source_path.resolve()),
        "source_atlas_sha256": source_sha256,
        "source_atlas_unchanged": sha256_file(source_path) == source_sha256,
        "expert_review_hash": str(expert_review["decision_hash"]),
        "expert_reviewer_identity_complete": bool(
            expert_review["reviewer_identity_complete"]
        ),
        "sample_design_path": str(sample_design_path.resolve()),
        "sample_design_sha256": sha256_file(sample_design_path),
        "sample_design": sample_design_report,
        "peak_process_tree_rss_gb": monitor.peak_rss_bytes / 1_000_000_000,
        "source_h5ads_modified": False,
    }
    write_json_atomic(manifest_path, manifest)
    return manifest | {"reused": False}


def _obs_description(column: str) -> str:
    exact = {
        "fine_subcluster": "Within-L2 Leiden fine-subcluster identifier used for expert review.",
        "atlas_cell_type_level_1": "Final expert-reviewed atlas L1 lineage.",
        "atlas_cell_type_level_2": "Final expert-reviewed atlas L2 cell type.",
        "atlas_cell_type_level_3": "Final expert-reviewed atlas L3 cell type; empty for parent fallback.",
        "atlas_cell_type_display": "Primary display label: L3 when available, otherwise L2.",
        "atlas_cosra_cell_type_id": "Stable CoSRA ID for the final annotation level.",
        "atlas_annotation_level": "Final annotation resolution (L2 or L3).",
        "atlas_annotation_confidence": "Expert-reviewed confidence (High, Medium, or Low).",
        "atlas_state": "Cell state separated from cell identity.",
        "atlas_annotation_reason_code": "Machine-readable reason for the final label or fallback.",
        "atlas_age_applicability": "Age-window compatibility or parent-fallback status.",
        "atlas_expert_review_status": "Whether the named-author expert identity is complete.",
        "atlas_expert_review_hash": "Immutable hash of the 68-cluster expert decision.",
        "atlas_abundance_eligible": "True only for cells allowed in descriptive abundance summaries.",
        "atlas_experimental_group": "Publication-curated reference/control, perturbation, or mixed-pool group; source condition fields remain unchanged.",
        "atlas_perturbation_class": "Publication-curated biological perturbation class, or None/reference.",
        "atlas_condition_display": "Compact publication-facing sample condition label.",
        "atlas_pre_age_correction_l3": "Previous fine L3 label retained only when corrected age metadata required parent-L2 fallback.",
        "source_cell_type": "Source-provided annotation retained for audit only; never treated as truth.",
    }
    if column in exact:
        return exact[column]
    if column.startswith("atlas_coarse_"):
        return "Pre-fine atlas field retained for annotation provenance."
    if column.startswith("pre_atlas_"):
        return "Cohort-level annotation retained from before global atlas integration."
    if column.startswith("atlas_l2_"):
        return "scANVI L2 prediction or uncertainty field; not the sole annotation truth."
    if column.startswith("source_"):
        return "Source-dataset field retained for provenance or audit."
    if column in {"qc_pass", "hard_pass", "low_genes", "low_umi", "high_mt"}:
        return "Sample-level CoSRA quality-control field."
    if column in {"total_counts_unique", "n_genes_unique", "mt_fraction", "ribo_fraction", "hb_fraction"}:
        return "Metric recomputed from STARsolo Unique counts."
    return "Field retained from the validated CoSRA atlas; see Methods and release README."


def build_publication_tables(
    config: CosraConfig,
    expert_review: dict[str, Any],
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Create compact sample, cohort, provenance, and data-dictionary tables."""

    root = publication_root(config)
    table_root = root / "tables"
    table_root.mkdir(parents=True, exist_ok=True)
    atlas_path = publication_atlas_path(config)
    if not atlas_path.exists():
        raise FileNotFoundError("build the publication H5AD before publication tables")
    atlas = ad.read_h5ad(atlas_path, backed="r")
    try:
        obs = atlas.obs.copy()
    finally:
        atlas.file.close()

    source_master = config.paths.sample_master

    sample_columns = [
        "sample_id",
        "cohort_id",
        "age",
        "age_stage",
        "sex",
        "strain",
        "genotype",
        "treatment",
        "condition_role",
        "atlas_experimental_group",
        "atlas_perturbation_class",
        "atlas_condition_display",
        "assay_mode",
        "target_enriched",
        "atlas_abundance_eligible",
    ]
    available = [column for column in sample_columns if column in obs.columns]
    samples = obs.reset_index().groupby("sample_id", sort=True, observed=True)
    sample_table = samples[available[1:]].first().reset_index()
    cell_counts = samples.size().rename("n_cells").reset_index()
    sample_table = sample_table.merge(cell_counts, on="sample_id", validate="one_to_one")
    sample_path = table_root / "included_samples_46.csv"
    _write_csv_atomic(sample_table, sample_path)
    sample_design_path = table_root / "sample_design_review_46.csv"
    _copy_atomic(publication_atlas_root(config) / "sample_design_review.csv", sample_design_path)

    cohort_rows: list[dict[str, Any]] = []
    for cohort_id, group in obs.groupby("cohort_id", observed=True, sort=True):
        sample_meta = group.groupby("sample_id", observed=True).first()
        abundance = _as_bool_series(group["atlas_abundance_eligible"])
        cohort_rows.append(
            {
                "cohort_id": str(cohort_id),
                "study_accession": str(cohort_id).split("__", 1)[0].upper(),
                "n_samples": int(group["sample_id"].nunique()),
                "n_cells": int(len(group)),
                "assay_mode": ";".join(sorted(set(group["assay_mode"].astype(str)))),
                "age_stages": ";".join(sorted(set(group["age_stage"].astype(str)))),
                "target_enriched_samples": int(_as_bool_series(sample_meta["target_enriched"]).sum()),
                "abundance_eligible_samples": int(
                    _as_bool_series(sample_meta["atlas_abundance_eligible"]).sum()
                ),
                "abundance_eligible_cells": int(abundance.sum()),
            }
        )
    cohort_table = pd.DataFrame(cohort_rows)
    cohort_path = table_root / "cohorts_15.csv"
    _write_csv_atomic(cohort_table, cohort_path)

    audit = pd.read_csv(
        config.paths.output_dir / "audit" / "source_audit.csv",
        keep_default_na=False,
        low_memory=False,
    )
    master = pd.read_csv(source_master, keep_default_na=False, low_memory=False)

    # Publication scope starts from the 47 author-selected SRX experiments.  The
    # broader discovery audit remains internal and is not copied into the release.
    selected_audit = audit.loc[audit["v1_status"].eq("include")].copy()
    selected_ids = selected_audit["srx_accession"].astype(str)
    selected_master = master.loc[master["srx_accession"].isin(selected_ids)].copy()
    if len(selected_master) != 47 or selected_master["srx_accession"].nunique() != 47:
        raise ValueError("publication selection table must contain 47 unique SRX experiments")
    selected_source_columns = {
        "srx_accession": "sample_id",
        "study_accession": "study_accession",
        "study_title": "cohort_title",
        "gse_accession": "gse_accession",
        "bioproject": "bioproject_accession",
        "biosample": "biosample_accession",
        "sra_sample_accession": "sra_sample_accession",
        "gsm_accession": "geo_sample_accession",
        "sra_run_accessions": "sra_run_accessions",
        "local_h5ad_file_name": "source_h5ad_file",
        "sra_sample_title": "sample_title",
        "tissue": "tissue",
        "mapped_region": "cochlear_region",
        "attr_age": "source_age",
        "attr_sex": "source_sex",
        "attr_strain": "source_strain",
        "attr_genotype": "source_genotype",
        "attr_treatment": "source_treatment",
        "tenx_chemistry_version_text": "tenx_chemistry",
        "pipeline_reference_genome_mentions": "source_reference_genome",
        "instrument": "sequencing_instrument",
        "local_h5ad_n_obs": "source_h5ad_cells",
        "sample_metadata_qc_status": "source_metadata_qc_status",
    }
    selected_source = selected_master[list(selected_source_columns)].rename(
        columns=selected_source_columns
    )
    selected_audit_columns = [
        "srx_accession",
        "cohort_id",
        "cell_or_nucleus",
        "technology",
        "condition_role",
        "target_enriched",
        "abundance_eligible",
        "v1_status",
        "v1_reason",
        "source_evidence_status",
        "source_evidence_urls",
    ]
    selected_evidence = selected_audit[selected_audit_columns].rename(
        columns={"srx_accession": "sample_id", "v1_status": "selection_status"}
    )
    selected_samples = selected_source.merge(
        selected_evidence, on="sample_id", validate="one_to_one"
    ).sort_values(["study_accession", "sample_id"])
    selected_samples_path = table_root / "selected_sra_samples_47.csv"
    _write_csv_atomic(selected_samples, selected_samples_path)
    legacy_source_output = table_root / "source_sample_master_141.csv"
    if legacy_source_output.exists():
        legacy_source_output.unlink()

    citation_columns = [
        "study_accession",
        "study_title",
        "study_pubmed_id",
        "study_pubmed_title",
        "study_pubmed_journal",
        "study_pubmed_year",
        "study_pubmed_doi",
        "study_pubmed_first_author",
        "study_pubmed_last_author",
        "study_pubmed_url",
    ]
    citations = master[[column for column in citation_columns if column in master]].copy()
    citations = citations.drop_duplicates("study_accession")
    audit_studies = (
        audit.loc[audit["v1_status"].eq("include"), ["study_accession", "gse_accession", "source_evidence_urls"]]
        .drop_duplicates("study_accession")
    )
    citations = audit_studies.merge(citations, on="study_accession", how="left", validate="one_to_one")
    citations["count_feature"] = "STARsolo GeneFull_Ex50pAS Unique"
    curated_citations = pd.DataFrame(STUDY_AUTHOR_METADATA).rename(
        columns={
            "linked_publication_title": "study_pubmed_title",
            "publication_first_author": "study_pubmed_first_author",
            "publication_last_author": "study_pubmed_last_author",
            "publication_doi_curated": "study_pubmed_doi",
            "publication_pubmed_id_curated": "study_pubmed_id",
            "author_source_url": "study_pubmed_url",
        }
    )
    curated_columns = [
        "study_accession",
        "study_pubmed_title",
        "study_pubmed_first_author",
        "study_pubmed_last_author",
        "study_pubmed_doi",
        "study_pubmed_id",
        "study_pubmed_url",
        "corresponding_author",
        "corresponding_author_email",
    ]
    citations = citations.merge(
        curated_citations[curated_columns],
        on="study_accession",
        how="left",
        validate="one_to_one",
        suffixes=("", "_curated"),
    )
    for column in (
        "study_pubmed_title",
        "study_pubmed_first_author",
        "study_pubmed_last_author",
        "study_pubmed_doi",
        "study_pubmed_id",
        "study_pubmed_url",
    ):
        curated = f"{column}_curated"
        existing = citations[column].fillna("").astype(str).str.strip()
        citations[column] = citations[column].where(existing.ne(""), citations[curated])
        citations = citations.drop(columns=curated)
    citation_path = table_root / "source_study_citations.csv"
    _write_csv_atomic(citations, citation_path)

    sample_design_table = pd.read_csv(sample_design_path, keep_default_na=False)
    cohort_sample_metadata = _build_cohort_sample_metadata_with_authors(
        sample_table=sample_table,
        sample_design=sample_design_table,
        master=master,
        audit=audit,
    )
    cohort_sample_metadata_path = table_root / "cohort_sample_metadata_with_authors.csv"
    _write_csv_atomic(cohort_sample_metadata, cohort_sample_metadata_path)
    sample_title = cohort_sample_metadata["sample_title"].astype(str)
    fallback_name = (
        cohort_sample_metadata["condition_display"].astype(str)
        + " ("
        + cohort_sample_metadata["sample_id"].astype(str)
        + ")"
    )
    cohort_sample_metadata["sample_display_name"] = sample_title.where(
        sample_title.ne(""), fallback_name
    )
    summary_columns = [
        "cohort_id",
        "study_accession",
        "cohort_title",
        "linked_publication_title",
        "publication_first_author",
        "publication_last_author",
        "corresponding_author",
        "corresponding_author_email",
        "publication_doi_curated",
        "publication_pubmed_id_curated",
        "gse_accession",
        "bioproject_accession",
        "sample_id",
        "sample_display_name",
        "source_h5ad_file",
        "sra_run_accessions",
        "biosample_accession",
        "geo_sample_accession",
        "sample_title",
        "tissue",
        "cochlear_region",
        "curated_age",
        "curated_age_stage",
        "sex",
        "strain",
        "genotype",
        "treatment",
        "experimental_group",
        "perturbation_class",
        "condition_display",
        "cell_or_nucleus",
        "assay_mode",
        "technology",
        "target_enriched",
        "abundance_eligible",
        "qc_pass_cells",
        "tenx_chemistry",
        "source_reference_genome",
        "sequencing_instrument",
        "source_evidence_status",
        "source_evidence_urls",
    ]
    cohort_sample_summary = cohort_sample_metadata[summary_columns].copy()
    cohort_sample_summary_path = table_root / "cohort_included_samples_metadata.csv"
    _write_csv_atomic(cohort_sample_summary, cohort_sample_summary_path)

    dictionary = pd.DataFrame(
        {
            "column": obs.columns.astype(str),
            "dtype": [str(obs[column].dtype) for column in obs.columns],
            "description": [_obs_description(str(column)) for column in obs.columns],
        }
    )
    dictionary_path = table_root / "atlas_obs_data_dictionary.csv"
    _write_csv_atomic(dictionary, dictionary_path)

    source_review_csv = recorded_path(expert_review["csv_path"])
    expert_output = table_root / "expert_fine_annotation_review_68.csv"
    _copy_atomic(source_review_csv, expert_output)
    for source, name in (
        (atlas_root(config) / "atlas_fine_annotation_evidence.csv", "fine_annotation_evidence.csv"),
        (atlas_root(config) / "atlas_fine_subcluster_markers_top100.parquet", "fine_subcluster_markers_top100.parquet"),
        (config.paths.catalog_dir / "cell_types.csv", "cell_types.csv"),
    ):
        destination = table_root / name
        if force or not destination.exists() or sha256_file(source) != sha256_file(destination):
            _copy_atomic(source, destination)

    result = _refresh_table_manifest(
        table_root,
        n_selected_sra_samples=int(len(selected_samples)),
        n_included_samples=int(len(sample_table)),
        n_cohorts=int(len(cohort_table)),
        n_source_studies=int(len(citations)),
        n_cohort_sample_author_rows=int(len(cohort_sample_metadata)),
        n_obs_fields=int(len(dictionary)),
    )
    return result


def build_model_archive(config: CosraConfig, *, force: bool = False) -> dict[str, Any]:
    """Archive one selected mapping model without duplicating both validation seeds."""

    source_root = atlas_root(config)
    model_root = source_root / "models" / "cohort_id_seed0"
    if not model_root.exists():
        raise FileNotFoundError(f"selected scANVI model is missing: {model_root}")
    destination = publication_root(config) / "models" / "cosra_scanvi_cohort_id_seed0.tar.gz"
    if destination.exists() and not force:
        return {
            "path": str(destination.resolve()),
            "size_bytes": destination.stat().st_size,
            "sha256": sha256_file(destination),
            "reused": True,
        }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(destination) as partial:
        with tarfile.open(partial, "w:gz", compresslevel=6) as archive:
            archive.add(model_root, arcname="model/cohort_id_seed0")
            archive.add(source_root / "atlas_hvgs.csv.gz", arcname="model/atlas_hvgs.csv.gz")
            archive.add(
                source_root / "input_manifest.json",
                arcname="model/input_manifest.json",
            )
            archive.add(Path("config/cosra.yaml"), arcname="model/cosra.yaml")
    return {
        "path": str(destination.resolve()),
        "size_bytes": destination.stat().st_size,
        "sha256": sha256_file(destination),
        "reused": False,
    }


def _record_dimensions(path: Path) -> str:
    if path.suffix.lower() == ".csv":
        return f"{sum(1 for _ in path.open('r', encoding='utf-8')) - 1} rows"
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        return f"{pq.ParquetFile(path).metadata.num_rows} rows"
    if path.suffix.lower() == ".h5ad":
        atlas = ad.read_h5ad(path, backed="r")
        try:
            return f"{atlas.n_obs} cells x {atlas.n_vars} genes"
        finally:
            atlas.file.close()
    return "archive"


def build_publication_documents(config: CosraConfig, *, force: bool = False) -> dict[str, Any]:
    """Copy data-facing documentation and generate manuscript Tables 1 and 2."""

    root = publication_root(config)
    table_root = root / "tables"
    documentation_root = root / "documentation"
    notebook_root = root / "notebooks"
    documentation_root.mkdir(parents=True, exist_ok=True)
    notebook_root.mkdir(parents=True, exist_ok=True)

    source_documents = {
        PROJECT_ROOT / "docs" / "release" / "DATASET_README.md": documentation_root / "README.md",
        PROJECT_ROOT / "docs" / "release" / "DATA_DICTIONARY.md": documentation_root / "DATA_DICTIONARY.md",
        PROJECT_ROOT / "docs" / "release" / "DATA_LICENSE_CC_BY_4.0.txt": documentation_root / "DATA_LICENSE_CC_BY_4.0.txt",
        PROJECT_ROOT / "docs" / "release" / "zenodo_metadata.json": documentation_root / "zenodo_metadata.json",
        PROJECT_ROOT / "examples" / "cosra_v1_1_quickstart.ipynb": notebook_root / "cosra_v1_1_quickstart.ipynb",
        PROJECT_ROOT / "examples" / "cosra_v1_1_quickstart.py": notebook_root / "cosra_v1_1_quickstart.py",
    }
    for source, destination in source_documents.items():
        if not source.exists():
            raise FileNotFoundError(f"publication source document is missing: {source}")
        if force or not destination.exists() or sha256_file(source) != sha256_file(destination):
            _copy_atomic(source, destination)

    cohorts = pd.read_csv(table_root / "cohorts_15.csv", keep_default_na=False)
    citations = pd.read_csv(table_root / "source_study_citations.csv", keep_default_na=False)
    citation_fields = [
        "study_accession",
        "study_title",
        "study_pubmed_doi",
        "gse_accession",
    ]
    table_1 = cohorts.merge(
        citations[citation_fields],
        on="study_accession",
        how="left",
        validate="one_to_one",
    )
    table_1.insert(2, "cohort_status", "succeeded")
    table_1["target_enrichment_status"] = np.select(
        [
            table_1["target_enriched_samples"].eq(0),
            table_1["target_enriched_samples"].eq(table_1["n_samples"]),
        ],
        ["none", "all samples"],
        default="mixed",
    )
    table_1["abundance_eligibility"] = np.select(
        [
            table_1["abundance_eligible_samples"].eq(0),
            table_1["abundance_eligible_samples"].eq(table_1["n_samples"]),
        ],
        ["none", "all samples"],
        default="partial",
    )
    table_1_path = table_root / "Table_1_included_cohorts.csv"
    _write_csv_atomic(table_1, table_1_path)

    record_specs = [
        (
            publication_atlas_path(config),
            "Self-contained sparse raw-count atlas, metadata, embeddings, and final graph",
            "CC BY 4.0 for CoSRA compilation; upstream terms retained",
        ),
        (
            table_root / "selected_sra_samples_47.csv",
            "Author-selected SRA experiments and source-level inclusion evidence",
            "CC BY 4.0 compilation",
        ),
        (table_root / "included_samples_46.csv", "Included sample metadata and cell counts", "CC BY 4.0"),
        (
            table_root / "cohort_included_samples_metadata.csv",
            "Compact English cohort, publication-author, and included-sample metadata table",
            "CC BY 4.0",
        ),
        (
            table_root / "cohort_sample_metadata_with_authors.csv",
            "Cohort authorship, study title, and sample-level metadata for all included atlas samples",
            "CC BY 4.0",
        ),
        (table_root / "sample_design_review_46.csv", "Publication-curated age and perturbation design audit", "CC BY 4.0"),
        (table_1_path, "Manuscript Table 1 cohort summary", "CC BY 4.0"),
        (
            table_root / "expert_fine_annotation_review_68.csv",
            "Manual expert annotation audit with retained development provenance",
            "CC BY 4.0",
        ),
        (table_root / "cell_types.csv", "Closed cell-type vocabulary", "CC BY 4.0"),
        (table_root / "fine_subcluster_markers_top100.parquet", "Fine-subcluster Scanpy t-test marker rankings", "CC BY 4.0"),
        (root / "figure_source_data" / "figure_4a_marker_dotplot_source.parquet", "Publication marker expression and detection snapshot", "CC BY 4.0"),
        (root / "models" / "cosra_scanvi_cohort_id_seed0.tar.gz", "Final mapping model, HVGs, manifest, and configuration", "BSD-3-Clause code; model metadata CC BY 4.0"),
    ]
    records: list[dict[str, Any]] = []
    for path, purpose, license_name in record_specs:
        if not path.exists():
            raise FileNotFoundError(f"publication data record is missing: {path}")
        relative = (
            str(path.relative_to(root)).replace("\\", "/")
            if root in path.parents
            else f"atlas/{path.name}"
        )
        records.append(
            {
                "file": relative,
                "format": path.suffix.lower().lstrip(".") or "archive",
                "dimensions": _record_dimensions(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "purpose": purpose,
                "license": license_name,
            }
        )
    table_2 = pd.DataFrame(records)
    table_2_path = table_root / "Table_2_data_records.csv"
    _write_csv_atomic(table_2, table_2_path)

    table_manifest = _refresh_table_manifest(
        table_root,
        n_selected_sra_samples=47,
        n_included_samples=46,
        n_cohorts=15,
        n_source_studies=15,
        n_cohort_sample_author_rows=46,
        n_obs_fields=112,
    )
    files = []
    for destination in source_documents.values():
        files.append(
            {
                "path": str(destination.resolve()),
                "size_bytes": destination.stat().st_size,
                "sha256": sha256_file(destination),
            }
        )
    result = {
        "schema_version": PUBLICATION_SCHEMA_VERSION,
        "created_at": utc_now(),
        "documents": files,
        "table_1": str(table_1_path.resolve()),
        "table_2": str(table_2_path.resolve()),
        "table_manifest_sha256": sha256_file(table_root / "table_manifest.json"),
        "n_table_files": len(table_manifest["files"]),
    }
    write_json_atomic(documentation_root / "documentation_manifest.json", result)
    return result


def build_code_release_bundle(config: CosraConfig, *, force: bool = False) -> dict[str, Any]:
    """Create a small, source-only code bundle suitable for a separate GitHub release."""

    root = publication_root(config) / "code_release"
    destination = root / f"cosra_code_v{PUBLICATION_VERSION}.zip"
    manifest_path = root / "code_release_manifest.json"
    if destination.exists() and manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if sha256_file(destination) == existing.get("sha256"):
            return existing | {"reused": True}

    fixed = [
        ".gitignore",
        "README.md",
        "LICENSE",
        "CITATION.cff",
        "pyproject.toml",
        "config/environment/requirements-cosra-lock.in",
        "config/environment/requirements-cosra.lock",
        "config/environment/requirements-torch-cu128.txt",
        "requirements.txt",
        "config/cosra.yaml",
        "config/annotation_decisions_remaining_v1_1.json",
        "catalog/cell_types.csv",
        "scripts/README.md",
        "docs/README.md",
        "examples/cosra_v1_1_quickstart.py",
        "examples/cosra_v1_1_quickstart.ipynb",
    ]
    source_paths = [PROJECT_ROOT / item for item in fixed]
    for pattern in ("cosra/**/*.py", "tests/**/*.py", "scripts/**/*.py"):
        source_paths.extend(sorted(PROJECT_ROOT.glob(pattern)))
    source_paths = sorted({path.resolve() for path in source_paths if path.is_file()})
    banned_suffixes = {".h5ad", ".npy", ".npz", ".pt", ".ckpt", ".parquet"}
    if any(path.suffix.lower() in banned_suffixes for path in source_paths):
        raise ValueError("code-release allowlist unexpectedly contains data or model artifacts")

    rows = []
    for source in source_paths:
        relative = source.relative_to(PROJECT_ROOT.resolve()).as_posix()
        rows.append(
            {
                "path": relative,
                "size_bytes": source.stat().st_size,
                "sha256": sha256_file(source),
            }
        )
    manifest_csv = pd.DataFrame(rows).to_csv(index=False, lineterminator="\n")
    root.mkdir(parents=True, exist_ok=True)
    with atomic_output(destination) as partial:
        with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for source in source_paths:
                archive.write(source, source.relative_to(PROJECT_ROOT.resolve()).as_posix())
            archive.writestr("CODE_BUNDLE_MANIFEST.csv", manifest_csv)
    with zipfile.ZipFile(destination, "r") as archive:
        bad_member = archive.testzip()
        members = archive.namelist()
    if bad_member is not None:
        raise ValueError(f"code-release ZIP failed integrity testing at {bad_member}")
    if any(name.lower().endswith(tuple(banned_suffixes)) for name in members):
        raise ValueError("code-release ZIP contains a prohibited data or model artifact")
    result = {
        "schema_version": PUBLICATION_SCHEMA_VERSION,
        "created_at": utc_now(),
        "path": str(destination.resolve()),
        "size_bytes": destination.stat().st_size,
        "sha256": sha256_file(destination),
        "n_source_files": len(source_paths),
        "n_zip_members": len(members),
        "license": "BSD-3-Clause",
        "contains_data_or_models": False,
        "github_url": "https://github.com/Hanziwww/CoSRA",
    }
    write_json_atomic(manifest_path, result)
    return result


def validate_publication_atlas(config: CosraConfig) -> dict[str, Any]:
    """Run the publication-specific, low-memory acceptance contract."""

    source_root = atlas_root(config)
    destination_root = publication_atlas_root(config)
    atlas_path = publication_atlas_path(config)
    manifest_path = destination_root / "publication_export_manifest.json"
    expert_path = destination_root / "expert_fine_annotation_review.decision.json"
    expert_csv_path = destination_root / "expert_fine_annotation_review.csv"
    if not all(path.exists() for path in (atlas_path, manifest_path, expert_path, expert_csv_path)):
        raise FileNotFoundError("publication atlas or expert-review artifacts are incomplete")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expert = json.loads(expert_path.read_text(encoding="utf-8"))
    expert_table = pd.read_csv(expert_csv_path, keep_default_na=False)
    source_manifest = json.loads(
        (source_root / "final_export_manifest.json").read_text(encoding="utf-8")
    )
    source_path = recorded_path(source_manifest["path"])

    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    checks["expert_review_68"] = (
        len(expert_table) == 68 and expert_table["fine_subcluster"].is_unique
    )
    checks["expert_review_hash"] = (
        expert_table["expert_decision_hash"].nunique() == 1
        and expert_table["expert_decision_hash"].iloc[0] == expert["decision_hash"]
        and manifest["expert_review_hash"] == expert["decision_hash"]
    )
    checks["reviewer_identity_complete"] = bool(expert["reviewer_identity_complete"])
    details["reviewer_name"] = str(expert["reviewer"]["name"])
    checks["source_atlas_hash_unchanged"] = sha256_file(source_path) == source_manifest["sha256"]
    checks["publication_file_hash"] = sha256_file(atlas_path) == manifest["sha256"]
    checks["logical_counts_match"] = (
        _logical_csr_sha256(atlas_path) == manifest["logical_csr_sha256"]
    )

    atlas = ad.read_h5ad(atlas_path, backed="r")
    try:
        checks["shape"] = atlas.shape == (321_152, 32_285)
        checks["unique_cell_index"] = bool(atlas.obs_names.is_unique)
        source = ad.read_h5ad(source_path, backed="r")
        try:
            checks["cell_order"] = atlas.obs_names.equals(source.obs_names)
            checks["gene_order"] = atlas.var_names.equals(source.var_names)
        finally:
            source.file.close()
        required = {
            "fine_subcluster",
            "atlas_cell_type_level_1",
            "atlas_cell_type_level_2",
            "atlas_cell_type_level_3",
            "atlas_cell_type_display",
            "atlas_cosra_cell_type_id",
            "atlas_annotation_level",
            "atlas_annotation_confidence",
            "atlas_state",
            "atlas_annotation_reason_code",
            "atlas_age_applicability",
            "atlas_catalog_version",
            "atlas_expert_review_status",
            "atlas_expert_review_hash",
            "atlas_coarse_cell_type_level_2",
            "atlas_experimental_group",
            "atlas_perturbation_class",
            "atlas_condition_display",
            "atlas_pre_age_correction_l3",
        }
        checks["required_obs"] = required.issubset(atlas.obs.columns)
        obs = atlas.obs.copy()
        checks["obsm_dimensions"] = all(
            key in atlas.obsm and atlas.obsm[key].shape == (321_152, dimensions)
            for key, dimensions in {
                "X_pca_unintegrated": 50,
                "X_scvi": 30,
                "X_scanvi": 30,
                "X_umap": 2,
            }.items()
        )
        checks["obsp_dimensions"] = all(
            key in atlas.obsp and atlas.obsp[key].shape == (321_152, 321_152)
            for key in ("distances", "connectivities")
        )
    finally:
        atlas.file.close()
    with h5py.File(atlas_path, "r") as handle:
        checks["no_raw"] = "raw" not in handle
        checks["no_layers"] = "layers" not in handle or not list(handle["layers"].keys())
        checks["csr_int32"] = (
            "csr" in str(handle["X"].attrs.get("encoding-type", ""))
            and handle["X"]["data"].dtype == np.dtype("int32")
            and int(handle["X"]["data"].shape[0]) == 826_289_153
        )
        nonnegative = True
        for start in range(0, int(handle["X"]["data"].shape[0]), 8_000_000):
            values = handle["X"]["data"][start : start + 8_000_000]
            if values.size and int(values.min()) < 0:
                nonnegative = False
                break
        checks["nonnegative_counts"] = nonnegative

    levels = obs["atlas_annotation_level"].astype(str)
    details["l3_cells"] = int(levels.eq("L3").sum())
    details["l3_coverage"] = float(levels.eq("L3").mean())
    details["parent_fallback_cells"] = int(levels.eq("L2").sum())
    details["fine_subclusters"] = int(obs["fine_subcluster"].nunique())
    details["fine_display_types"] = int(obs["atlas_cell_type_display"].nunique())
    details["abundance_eligible_cells"] = int(
        _as_bool_series(obs["atlas_abundance_eligible"]).sum()
    )
    age_fallback_cells = int(manifest.get("sample_design", {}).get("age_parent_fallback_cells", 0))
    checks["fine_annotation_contract"] = (
        details["l3_cells"] == 305_952 - age_fallback_cells
        and details["parent_fallback_cells"] == 15_200 + age_fallback_cells
        and details["fine_subclusters"] == 68
        and details["fine_display_types"] == 41
    )
    details["age_stage_counts"] = {
        str(key): int(value) for key, value in obs["age_stage"].astype(str).value_counts().items()
    }
    details["experimental_group_counts"] = {
        str(key): int(value)
        for key, value in obs.groupby("sample_id", observed=True)["atlas_experimental_group"]
        .first()
        .astype(str)
        .value_counts()
        .items()
    }
    checks["all_sample_ages_resolved"] = (
        "unknown" not in details["age_stage_counts"]
        and "" not in details["age_stage_counts"]
        and manifest.get("sample_design", {}).get("unknown_age_stages_after_curation") == 0
    )
    checks["sample_design_46"] = (
        manifest.get("sample_design", {}).get("n_samples") == 46
        and sum(details["experimental_group_counts"].values()) == 46
    )
    allowed_l3_age_status = {"compatible", "perturbation_induced_developmental_program"}
    l3_age_status = set(
        obs.loc[levels.eq("L3"), "atlas_age_applicability"].astype(str).unique()
    )
    checks["l3_age_applicability_resolved"] = l3_age_status <= allowed_l3_age_status
    details["l3_age_applicability"] = sorted(l3_age_status)
    checks["abundance_eligible_lock"] = details["abundance_eligible_cells"] == 253_848
    checks["expert_hash_in_all_cells"] = (
        obs["atlas_expert_review_hash"].astype(str).nunique() == 1
        and obs["atlas_expert_review_hash"].astype(str).iloc[0] == expert["decision_hash"]
    )
    checks["no_partial_files"] = not any(
        path.name.endswith(".partial")
        for path in publication_atlas_root(config).rglob("*")
        if path.is_file()
    )
    details["publication_size_gb"] = atlas_path.stat().st_size / 1_000_000_000
    checks["publication_size_under_15gb"] = details["publication_size_gb"] < 15
    report = {
        "schema_version": PUBLICATION_SCHEMA_VERSION,
        "validated_at": utc_now(),
        "atlas_path": str(atlas_path.resolve()),
        "atlas_sha256": sha256_file(atlas_path),
        "checks": checks,
        "details": details,
        "valid": all(checks.values()),
        "publication_blockers": [name for name, passed in checks.items() if not passed],
    }
    write_json_atomic(destination_root / "publication_validation_report.json", report)
    return report


def _latex_plain_text(text: str) -> str:
    """Reduce LaTeX source to plain text for word counts and substring checks."""

    text = re.sub(r"(?<!\\)%.*", "", text)
    text = re.sub(r"\\([_%&#$])", r"\1", text)
    text = re.sub(r"\\[A-Za-z]+\*?", " ", text)
    text = text.replace("{", "").replace("}", "").replace("~", " ")
    return re.sub(r"[ \t]+", " ", text)


def _latex_command_arguments(text: str, command: str) -> list[str]:
    """Return the brace-delimited argument of every ``\\command{...}``, in order."""

    arguments: list[str] = []
    for match in re.finditer(rf"\\{command}\*?\s*\{{", text):
        depth = 1
        start = match.end()
        for position in range(start, len(text)):
            if text[position - 1] == "\\":
                continue
            if text[position] == "{":
                depth += 1
            elif text[position] == "}":
                depth -= 1
                if depth == 0:
                    arguments.append(text[start:position])
                    break
    return arguments


def parse_latex_manuscript(source: str) -> dict[str, Any]:
    """Extract the title, abstract, section headings, and plain text of the LaTeX manuscript."""

    source = re.sub(r"(?<!\\)%.*", "", source)
    titles = _latex_command_arguments(source, "title")
    if not titles:
        raise ValueError("manuscript title could not be parsed")
    abstract_match = re.search(r"\\begin\{abstract\}(.+?)\\end\{abstract\}", source, flags=re.DOTALL)
    if abstract_match is None:
        raise ValueError("manuscript Abstract could not be parsed")
    headings = {_latex_plain_text(heading).strip() for heading in _latex_command_arguments(source, "section")}
    if re.search(r"\\begin\{thebibliography\}", source):
        headings.add("References")
    return {
        "title": _latex_plain_text(titles[0]).strip(),
        "abstract": _latex_plain_text(abstract_match.group(1)).strip(),
        "headings": headings,
        "text": _latex_plain_text(source),
    }


def validate_publication_package(
    config: CosraConfig,
    *,
    atlas_validation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate manuscript, figures, tables, notebook, bundle, and external release gates."""

    root = publication_root(config)
    atlas_validation = atlas_validation or validate_publication_atlas(config)
    technical_checks: dict[str, bool] = {}
    details: dict[str, Any] = {}

    core_atlas_checks = {
        key: value
        for key, value in atlas_validation["checks"].items()
        if key != "reviewer_identity_complete"
    }
    technical_checks["atlas_engineering_contract"] = all(core_atlas_checks.values())

    manuscript_path = MANUSCRIPT_TEX_PATH
    parsed_manuscript = parse_latex_manuscript(manuscript_path.read_text(encoding="utf-8"))
    manuscript = parsed_manuscript["text"]
    title = parsed_manuscript["title"]
    abstract = parsed_manuscript["abstract"]
    abstract_words = re.findall(r"[A-Za-z0-9]+(?:[’'-][A-Za-z0-9]+)*", abstract)
    details["title"] = title
    details["title_characters"] = len(title)
    details["abstract_words"] = len(abstract_words)
    technical_checks["title_under_110_characters"] = len(title) <= 110
    technical_checks["abstract_under_170_words"] = len(abstract_words) <= 170
    technical_checks["abstract_single_paragraph"] = "\n\n" not in abstract
    required_headings = {
        "Background & Summary",
        "Methods",
        "Data Records",
        "Technical Validation",
        "Usage Notes",
        "Data Availability",
        "Code Availability",
        "References",
        "Funding",
    }
    # Author contributions, competing interests and acknowledgements are entered in the journal's
    # submission system (SNAPP) and must not be in the manuscript file.
    system_statements = {"Author Contributions", "Competing Interests", "Acknowledgements"}
    manuscript_headings = parsed_manuscript["headings"]
    technical_checks["required_data_descriptor_headings"] = required_headings.issubset(manuscript_headings)
    technical_checks["no_results_or_discussion_heading"] = not bool(
        {"Results", "Discussion"} & manuscript_headings
    )
    technical_checks["no_statements_captured_by_submission_system"] = not bool(
        system_statements & manuscript_headings
    )
    lower_manuscript = manuscript.lower()
    technical_checks["no_prohibited_integration_claim"] = not any(
        phrase in lower_manuscript
        for phrase in ("universal atlas", "complete atlas", "cell-level correction")
    )
    # Numbers stated in the revised (round-1) manuscript; each traces to a release table or a
    # revision analysis receipt in outputs/cosra/revision/r1.
    locked_metric_strings = {
        "321,152",
        "32,285",
        "826,289,153",
        "305,549",
        "15,603",
        "253,848",
        "67,304",
        "61,381",
        "270,229",
        "50,923",
        "18,697",
        "23,091",
        "4,759",
        "0.404",
        "0.437",
        "1.001",
        "0.785",
        "0.841",
        "0.189",
        "0.857",
        "89.6",
        "0.265",
    }
    missing_metric_strings = sorted(value for value in locked_metric_strings if value not in manuscript)
    details["missing_locked_metric_strings"] = missing_metric_strings
    technical_checks["manuscript_locked_metrics_present"] = not missing_metric_strings
    # The article describes the scBaseCount matrices that were used; the version-pinned specification
    # for requantifying reads (SRA Toolkit 3.4.1, STAR 2.7.11b) was not used and is documented in the README only.
    technical_checks["cosra_starsolo_provenance_statement"] = (
        "2.7.11" in manuscript
        and "refdata-gex-mm10-2020-A" in manuscript
        and "one filtered STARsolo" in manuscript
    )

    table_root = root / "tables"
    table_expectations = {
        "selected_sra_samples_47.csv": 47,
        "included_samples_46.csv": 46,
        "cohort_included_samples_metadata.csv": 46,
        "cohort_sample_metadata_with_authors.csv": 46,
        "sample_design_review_46.csv": 46,
        "cohorts_15.csv": 15,
        "Table_1_included_cohorts.csv": 15,
        "expert_fine_annotation_review_68.csv": 68,
    }
    table_counts = {}
    for filename, expected in table_expectations.items():
        path = table_root / filename
        table_counts[filename] = len(pd.read_csv(path, keep_default_na=False)) if path.exists() else -1
        technical_checks[f"table_{filename}_rows"] = table_counts[filename] == expected
    details["table_rows"] = table_counts
    cohort_sample_authors_path = table_root / "cohort_sample_metadata_with_authors.csv"
    cohort_sample_authors = pd.read_csv(cohort_sample_authors_path, keep_default_na=False)
    technical_checks["cohort_sample_author_table_complete"] = bool(
        len(cohort_sample_authors) == 46
        and cohort_sample_authors["sample_id"].nunique() == 46
        and cohort_sample_authors["cohort_id"].nunique() == 15
        and cohort_sample_authors["associated_author_or_contact"].ne("").all()
        and cohort_sample_authors["cohort_title"].ne("").all()
        and cohort_sample_authors["linked_publication_title"].ne("").all()
        and cohort_sample_authors["publication_first_author"].ne("").all()
        and cohort_sample_authors["corresponding_author"].ne("").all()
    )
    technical_checks["table_2_present"] = (table_root / "Table_2_data_records.csv").exists()
    technical_checks["obs_dictionary_112"] = len(
        pd.read_csv(table_root / "atlas_obs_data_dictionary.csv", keep_default_na=False)
    ) == 112
    sample_design = pd.read_csv(
        table_root / "sample_design_review_46.csv", keep_default_na=False
    )
    # Pandas reductions return numpy.bool_, which the standard-library JSON
    # encoder cannot serialize.  Keep validation reports dependency-neutral by
    # normalizing these checks to native Python booleans at the boundary.
    technical_checks["sample_age_unknown_zero"] = bool(
        len(sample_design) == 46
        and not sample_design["curated_age_stage"].isin({"", "unknown"}).any()
    )
    technical_checks["sample_perturbation_design_complete"] = bool(
        sample_design["atlas_experimental_group"].ne("").all()
        and sample_design["atlas_perturbation_class"].ne("").all()
    )

    figure_manifest_path = root / "figures" / "figure_manifest.json"
    figure_manifest = json.loads(figure_manifest_path.read_text(encoding="utf-8"))
    figures = figure_manifest.get("figures", [])
    expected_figure_groups = {"Figure 1": 9, "Figure 2": 10, "Figure 3": 6, "Figure 4": 9}
    technical_checks["figure_count_34"] = len(figures) == 34
    technical_checks["figure_group_counts"] = all(
        len(figure_manifest.get("main_figure_groups", {}).get(group, [])) == expected
        for group, expected in expected_figure_groups.items()
    )
    technical_checks["figures_600_dpi_english"] = all(
        item.get("language") == "English"
        and all(abs(float(value) - 600.0) < 1.0 for value in item.get("dpi", []))
        for item in figures
    )
    technical_checks["figure_sources_present_and_hashed"] = all(
        recorded_path(item["source_data"]).exists()
        and sha256_file(recorded_path(item["source_data"])) == item["source_data_sha256"]
        and recorded_path(item["path"]).exists()
        and sha256_file(recorded_path(item["path"])) == item["sha256"]
        for item in figures
    )
    assembly_flow = pd.read_csv(
        root / "figure_source_data" / "figure_1a_assembly_flow.csv"
    )
    technical_checks["figure_1a_sra_starsolo_flow"] = bool(
        assembly_flow["stage"].tolist()
        == [
            "SRA sample selection",
            "FASTQ conversion and uniform STARsolo quantification",
            "QC-pass atlas samples",
            "Integrated cohorts",
            "Atlas cells",
        ]
        and assembly_flow["value"].astype(int).tolist()
        == [47, 47, 46, 15, 321_152]
    )
    technical_checks["heatmap_x_labels_45_degrees"] = (
        figure_manifest.get("heatmap_x_tick_rotation_degrees") == 45
    )
    technical_checks["scanpy_umap"] = figure_manifest.get("umap_api") == "scanpy.pl.umap"
    technical_checks["umap_typography_unchanged"] = (
        figure_manifest.get("umap_typography") == "scanpy_default_unchanged"
    )
    non_umap_typography = figure_manifest.get("non_umap_typography", {})
    technical_checks["balanced_non_umap_typography"] = (
        float(non_umap_typography.get("title", 0.0)) == 10.5
        and float(non_umap_typography.get("axis_label", 0.0)) == 9.0
        and float(non_umap_typography.get("tick", 0.0)) == 8.0
        and float(non_umap_typography.get("dense_tick", 0.0)) >= 6.5
        and float(non_umap_typography.get("legend", 0.0)) >= 7.5
    )
    technical_checks["figure_axes_grids_removed"] = figure_manifest.get("axes_grid") is False

    composite_manifest_path = root / "composite_figures" / "composite_figure_manifest.json"
    composite_manifest = json.loads(composite_manifest_path.read_text(encoding="utf-8"))
    composites = composite_manifest.get("composites", [])
    technical_checks["four_composite_figures"] = len(composites) == 4
    technical_checks["composites_from_saved_panels_only"] = (
        composite_manifest.get("expression_data_opened") is False
        and composite_manifest.get("composition_method")
        == "saved_png_compact_row_packing_aspect_preserving"
    )
    technical_checks["composite_hashes_and_dpi"] = all(
        recorded_path(item["path"]).is_file()
        and sha256_file(recorded_path(item["path"])) == item.get("sha256")
        and all(abs(float(value) - 600.0) < 1.0 for value in item.get("dpi", []))
        for item in composites
    )
    technical_checks["composite_source_panels_hashed"] = all(
        recorded_path(panel["source_path"]).is_file()
        and sha256_file(recorded_path(panel["source_path"])) == panel.get("source_sha256")
        for item in composites
        for panel in item.get("panels", [])
    )
    packed_rows = [
        row
        for item in composites
        for row in item.get("layout_rows", [])
    ]
    technical_checks["composite_rows_compact"] = bool(
        len(composites) == 4
        and all(item.get("layout_mode") == "packed_rows" for item in composites)
        and packed_rows
        and all(
            float(row.get("horizontal_fill_fraction", 0.0)) >= 0.80
            for row in packed_rows
        )
    )
    technical_checks["composite_panel_area_fill"] = bool(
        composites
        and all(
            float(item.get("panel_pixel_fill_fraction", 0.0)) >= 0.78
            for item in composites
        )
    )
    row_panel_scales: dict[tuple[str, int], list[float]] = {}
    for item in composites:
        figure_name = str(item.get("figure", ""))
        for panel in item.get("panels", []):
            key = (figure_name, int(panel.get("slot_row", -1)))
            row_panel_scales.setdefault(key, []).append(
                float(panel.get("scale_factor", 0.0))
            )
    technical_checks["composite_row_scales_uniform"] = bool(
        row_panel_scales
        and all(max(values) - min(values) <= 0.001 for values in row_panel_scales.values())
    )
    figure_2_composite = next(
        (item for item in composites if item.get("figure") == "Figure 2"),
        {},
    )
    technical_checks["figure_2_compact_four_row_layout"] = bool(
        figure_2_composite.get("pixel_dimensions", [0, 0])[0] == 11000
        and figure_2_composite.get("pixel_dimensions", [0, 0])[1] <= 11000
        and [
            row.get("panel_labels")
            for row in figure_2_composite.get("layout_rows", [])
        ]
        == [["a", "b", "c"], ["d", "e", "f"], ["g"], ["h", "i", "j"]]
        and all(
            float(row.get("horizontal_fill_fraction", 0.0)) >= 0.88
            for row in figure_2_composite.get("layout_rows", [])
        )
    )
    protected_wide_panels = {
        "Figure_2c_umap_by_l2.png",
        "Figure_2d_umap_by_fine_type.png",
        "Figure_4a_i_marker_dotplot_epithelial.png",
        "Figure_4a_ii_marker_dotplot_neural_and_glial.png",
        "Figure_4a_iii_marker_dotplot_mesenchymal_and_vascular.png",
        "Figure_4a_iv_marker_dotplot_immune_and_erythroid.png",
    }
    wide_panel_records = [
        panel
        for item in composites
        for panel in item.get("panels", [])
        if panel.get("filename") in protected_wide_panels
    ]
    technical_checks["wide_panels_preserve_readable_scale"] = (
        {item.get("filename") for item in wide_panel_records} == protected_wide_panels
        and all(float(item.get("scale_factor", 0.0)) >= 0.90 for item in wide_panel_records)
    )

    notebook_path = root / "notebooks" / "cosra_v1_1_quickstart.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    technical_checks["notebook_schema"] = (
        notebook.get("nbformat") == 4
        and len(notebook.get("cells", [])) >= 5
        and all(not cell.get("outputs") for cell in notebook.get("cells", []) if cell.get("cell_type") == "code")
    )
    technical_checks["notebook_backed_access"] = "backed='r'" in notebook_path.read_text(encoding="utf-8")

    code_manifest_path = root / "code_release" / "code_release_manifest.json"
    code_manifest = json.loads(code_manifest_path.read_text(encoding="utf-8"))
    code_bundle_path = recorded_path(code_manifest["path"])
    technical_checks["code_bundle_hash"] = (
        code_bundle_path.exists() and sha256_file(code_bundle_path) == code_manifest["sha256"]
    )
    technical_checks["code_bundle_excludes_data"] = not bool(code_manifest["contains_data_or_models"])
    with zipfile.ZipFile(code_bundle_path, "r") as archive:
        technical_checks["code_bundle_zip_integrity"] = archive.testzip() is None

    technical_checks["no_publication_partials"] = not any(
        path.name.endswith(".partial") for path in root.rglob("*") if path.is_file()
    )
    technical_valid = all(technical_checks.values())

    placeholder_hits: dict[str, list[str]] = {}
    placeholder_files = [
        manuscript_path,
        root / "documentation" / "README.md",
        root / "documentation" / "RELEASE_CHECKLIST.md",
        root / "documentation" / "zenodo_metadata.json",
        PROJECT_ROOT / "CITATION.cff",
    ]
    for path in placeholder_files:
        if not path.exists():
            continue
        content = path.read_text(encoding="utf-8")
        hits = sorted(value for value in DOI_PLACEHOLDERS if value in content)
        if hits:
            placeholder_hits[str(path.resolve())] = hits
    details["placeholder_hits"] = placeholder_hits

    repository_verification_path = root / "repository_verification.json"
    repository_verified = False
    repository_doi = ""
    if repository_verification_path.exists():
        repository = json.loads(repository_verification_path.read_text(encoding="utf-8"))
        repository_doi = str(repository.get("doi", ""))
        repository_verified = bool(repository.get("verified")) and bool(repository_doi)
        repository_verified = repository_verified and all(
            bool(item.get("sha256_match")) for item in repository.get("files", [])
        )
        repository_verified = repository_verified and bool(repository.get("atlas_backed_opened"))
    details["repository_verification_path"] = str(repository_verification_path.resolve())
    details["repository_doi"] = repository_doi

    publication_blockers: list[str] = []
    if not technical_valid:
        publication_blockers.append("local_technical_validation_failed")
    if not atlas_validation["checks"].get("reviewer_identity_complete", False):
        publication_blockers.append("named_expert_identity_and_signature_required")
    if placeholder_hits:
        publication_blockers.append("author_doi_or_repository_placeholders_remain")
    if not repository_verified:
        publication_blockers.append("public_repository_redownload_verification_required")

    report = {
        "schema_version": PUBLICATION_SCHEMA_VERSION,
        "validated_at": utc_now(),
        "technical_checks": technical_checks,
        "technical_valid": technical_valid,
        "atlas_validation": atlas_validation,
        "details": details,
        "publication_blockers": publication_blockers,
        "publication_ready": not publication_blockers,
    }
    write_json_atomic(root / "publication_package_validation.json", report)
    return report


def verify_downloaded_release(
    config: CosraConfig,
    downloaded_directory: Path,
    *,
    doi: str,
) -> dict[str, Any]:
    """Verify a repository re-download against the local release manifest."""

    doi = str(doi).strip()
    if not doi or doi in DOI_PLACEHOLDERS or "INPUT_REQUIRED" in doi:
        raise ValueError("a real public repository DOI is required")
    downloaded_directory = downloaded_directory.resolve()
    if not downloaded_directory.is_dir():
        raise FileNotFoundError(f"download directory does not exist: {downloaded_directory}")

    root = publication_root(config)
    inventory_path = root / "zenodo_upload_manifest.csv"
    inventory = pd.read_csv(inventory_path, keep_default_na=False)
    rows: list[dict[str, Any]] = []
    atlas_download: Path | None = None
    for item in inventory.itertuples(index=False):
        relative = Path(str(item.relative_release_path))
        exact = downloaded_directory / relative
        flat = downloaded_directory / relative.name
        if exact.is_file():
            located = exact
        elif flat.is_file():
            located = flat
        else:
            located = exact
        present = located.is_file()
        observed_hash = sha256_file(located) if present else ""
        hash_matches = present and observed_hash == str(item.sha256)
        rows.append(
            {
                "relative_release_path": relative.as_posix(),
                "downloaded_path": str(located.resolve()),
                "present": present,
                "expected_sha256": str(item.sha256),
                "observed_sha256": observed_hash,
                "sha256_match": hash_matches,
            }
        )
        if relative.name == PUBLICATION_FILENAME and present:
            atlas_download = located

    atlas_backed_opened = False
    atlas_shape: list[int] = []
    if atlas_download is not None:
        atlas = ad.read_h5ad(atlas_download, backed="r")
        try:
            atlas_shape = [int(atlas.n_obs), int(atlas.n_vars)]
            atlas_backed_opened = atlas.shape == (321_152, 32_285)
        finally:
            atlas.file.close()
    verified = bool(rows) and all(item["sha256_match"] for item in rows) and atlas_backed_opened
    result = {
        "schema_version": PUBLICATION_SCHEMA_VERSION,
        "verified_at": utc_now(),
        "doi": doi,
        "downloaded_directory": str(downloaded_directory),
        "inventory_sha256": sha256_file(inventory_path),
        "n_files_expected": len(rows),
        "n_files_verified": sum(bool(item["sha256_match"]) for item in rows),
        "atlas_backed_opened": atlas_backed_opened,
        "atlas_shape": atlas_shape,
        "files": rows,
        "verified": verified,
    }
    write_json_atomic(root / "repository_verification.json", result)
    return result


def cleanup_v1_atlas_after_doi(config: CosraConfig, *, confirm_doi: str) -> dict[str, Any]:
    """Delete only the superseded v1.0 H5AD after the DOI recovery gate passes."""

    root = publication_root(config)
    verification_path = root / "repository_verification.json"
    if not verification_path.exists():
        raise RuntimeError("repository re-download verification has not been completed")
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    if not verification.get("verified"):
        raise RuntimeError("repository re-download verification did not pass")
    if str(confirm_doi).strip() != str(verification.get("doi", "")).strip():
        raise ValueError("--confirm-doi does not match the verified repository DOI")

    source_manifest_path = atlas_root(config) / "final_export_manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    legacy_path = recorded_path(source_manifest["path"]).resolve()
    expected_legacy_parent = (config.paths.output_dir / "atlas" / "v1.0.0").resolve()
    if legacy_path.parent != expected_legacy_parent or legacy_path.name != "cosra_mouse_cochlea_atlas_v1.0.0.h5ad":
        raise RuntimeError(f"refusing unexpected cleanup target: {legacy_path}")
    replacement = publication_atlas_path(config).resolve()
    replacement_manifest = json.loads(
        (publication_atlas_root(config) / "publication_export_manifest.json").read_text(encoding="utf-8")
    )
    if not replacement.exists() or sha256_file(replacement) != replacement_manifest["sha256"]:
        raise RuntimeError("local v1.1 replacement is missing or has changed")
    if not legacy_path.exists():
        return {
            "status": "already_removed",
            "legacy_path": str(legacy_path),
            "replacement_path": str(replacement),
            "doi": str(confirm_doi).strip(),
        }
    legacy_hash = sha256_file(legacy_path)
    if legacy_hash != source_manifest["sha256"]:
        raise RuntimeError("legacy v1.0 H5AD hash changed; cleanup refused")
    cleanup_record = {
        "schema_version": PUBLICATION_SCHEMA_VERSION,
        "created_at": utc_now(),
        "status": "authorized",
        "legacy_path": str(legacy_path),
        "legacy_size_bytes": legacy_path.stat().st_size,
        "legacy_sha256": legacy_hash,
        "replacement_path": str(replacement),
        "replacement_sha256": replacement_manifest["sha256"],
        "doi": str(confirm_doi).strip(),
        "repository_verification_sha256": sha256_file(verification_path),
    }
    cleanup_path = root / "v1.0_h5ad_cleanup.json"
    write_json_atomic(cleanup_path, cleanup_record)
    legacy_path.unlink()
    cleanup_record["status"] = "deleted"
    cleanup_record["deleted_at"] = utc_now()
    cleanup_record["recoverable_from"] = str(confirm_doi).strip()
    write_json_atomic(cleanup_path, cleanup_record)
    return cleanup_record


def write_release_manifest(config: CosraConfig) -> dict[str, Any]:
    """Create a DOI-upload inventory without duplicating the 2-GB H5AD."""

    root = publication_root(config)
    doi = "DOI_INPUT_REQUIRED"
    draft_state_path = root / "zenodo_draft_state.json"
    if draft_state_path.is_file():
        try:
            draft_state = json.loads(draft_state_path.read_text(encoding="utf-8"))
            reserved_doi = str(draft_state.get("reserved_doi", "")).strip()
            if re.fullmatch(r"10\.5281/zenodo\.\d+", reserved_doi):
                doi = reserved_doi
        except (OSError, json.JSONDecodeError):
            pass
    candidates = [
        publication_atlas_path(config),
        publication_atlas_root(config) / "publication_export_manifest.json",
        publication_atlas_root(config) / "publication_validation_report.json",
        publication_atlas_root(config) / "expert_fine_annotation_review.csv",
        publication_atlas_root(config) / "expert_fine_annotation_review.decision.json",
        root / "models" / "cosra_scanvi_cohort_id_seed0.tar.gz",
        root / "publication_package_validation.json",
        *sorted((root / "tables").glob("*")),
        *sorted((root / "figures").glob("*")),
        *sorted((root / "composite_figures").glob("*")),
        *sorted((root / "figure_source_data").glob("*")),
        *sorted((root / "notebooks").glob("*")),
        *sorted((root / "documentation").glob("*")),
    ]
    rows: list[dict[str, Any]] = []
    for path in candidates:
        if path.is_file() and not path.name.endswith(".partial"):
            rows.append(
                {
                    "relative_release_path": (
                        str(path.relative_to(root))
                        if root in path.parents
                        else f"atlas/{path.name}"
                    ),
                    "local_path": str(path.resolve()),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    inventory = pd.DataFrame(rows).sort_values("relative_release_path", kind="mergesort")
    inventory_path = root / "zenodo_upload_manifest.csv"
    _write_csv_atomic(inventory, inventory_path)
    result = {
        "schema_version": PUBLICATION_SCHEMA_VERSION,
        "created_at": utc_now(),
        "atlas_version": PUBLICATION_VERSION,
        "doi": doi,
        "n_files": int(len(inventory)),
        "total_size_bytes": int(inventory["size_bytes"].sum()),
        "inventory_path": str(inventory_path.resolve()),
        "inventory_sha256": sha256_file(inventory_path),
    }
    write_json_atomic(root / "release_manifest.json", result)
    return result


def build_publication_release(
    config: CosraConfig,
    *,
    reviewer_name: str = AUTHOR_PLACEHOLDER,
    reviewer_orcid: str = "",
    reviewer_affiliation: str = "",
    force: bool = False,
) -> dict[str, Any]:
    """Build every local component of the Scientific Data release candidate."""

    review = build_expert_review(
        config,
        reviewer_name=reviewer_name,
        reviewer_orcid=reviewer_orcid,
        reviewer_affiliation=reviewer_affiliation,
        force=force,
    )
    atlas = build_publication_atlas(config, review, force=force)
    tables = build_publication_tables(config, review, force=force)
    model = build_model_archive(config, force=force)
    from .publication_figures import build_publication_figures
    from .publication_composite import compose_publication_figures

    figures = build_publication_figures(config, force=force)
    composites = compose_publication_figures(config, force=force)
    documents = build_publication_documents(config, force=force)
    code_bundle = build_code_release_bundle(config, force=force)
    atlas_validation = validate_publication_atlas(config)
    manifest = write_release_manifest(config)
    validation = validate_publication_package(config, atlas_validation=atlas_validation)
    manifest = write_release_manifest(config)
    return {
        "schema_version": PUBLICATION_SCHEMA_VERSION,
        "atlas_version": PUBLICATION_VERSION,
        "review": review,
        "atlas": atlas,
        "tables": tables,
        "model": model,
        "figures": figures,
        "composites": composites,
        "documents": documents,
        "code_bundle": code_bundle,
        "validation": validation,
        "release_manifest": manifest,
        "publication_ready": bool(validation["publication_ready"]),
    }
