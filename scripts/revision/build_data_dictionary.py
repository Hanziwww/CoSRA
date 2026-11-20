"""Rewrite the atlas obs data dictionary with a specific description of every field (release 1.2.0).

The v1.1.0 dictionary described most fields only as "retained from the validated CoSRA atlas". This script
writes one row per obs field with its group, dtype, description and observed values, and fails if a field
is missing or undocumented. Values are read from the release H5AD (obs only).

Output: outputs/cosra/revision/r1/release/atlas_obs_data_dictionary.csv
"""

from __future__ import annotations

import _common as C  # noqa: I001
import pandas as pd

OLD = C.TABLES / "atlas_obs_data_dictionary.csv"

COHORT_LABEL = "Cohort-level label assigned within the cohort before integration"
GROUPS = {
    "Identifiers and provenance": {
        "sample_id": "SRA experiment accession (SRX) of the cell's sample.",
        "source_cell_id": "Cell barcode in the source scBaseCount matrix.",
        "biological_unit_id": "BioSample accession of the sample, used as the biological unit; one BioSample can pool "
                              "several animals.",
        "biological_unit_status": "How biological_unit_id was derived ('repository_identifier' for every cell).",
        "cohort_id": "Cohort: study, species, native primary tissue, cell or nucleus input and 10x technology.",
        "atlas_source_h5ad": "Cohort H5AD of the pipeline that supplied the cell (relative path).",
        "atlas_source_row": "Row of the cell in that cohort H5AD.",
    },
    "Source metadata as reported": {
        "age": "Age of the sample as free text: the value of the sample metadata or, for 14 samples, the value taken from "
               "another field of the source records or from the publication (see sample_design_review_46.csv).",
        "sex": "Sex as reported in the source metadata; empty when not reported.",
        "strain": "Mouse strain as reported in the source metadata.",
        "genotype": "Genotype as reported in the source metadata.",
        "treatment": "Treatment as reported in the source metadata.",
        "condition": "Source condition field; empty for every cell in this release.",
        "region": "Cochlear region of the sample from the source audit (cochlea, organ_of_Corti, stria_vascularis).",
        "source_cell_type": "Automated cell-type label supplied with the scBaseCount matrix; kept for audit and never "
                            "used as truth.",
        "source_cell_ontology_term_id": "Cell Ontology term supplied with the scBaseCount matrix; kept for audit.",
        "condition_role": "Design role from the source audit before curation (core_reference, matched_control, "
                          "perturbation, unresolved_reference_role); superseded by atlas_experimental_group.",
    },
    "Harmonized design (CoSRA)": {
        "age_stage": "Curated life stage: embryonic, P0-P7, P8-P21 or P22+.",
        "assay_mode": "Assay: cell_10x_rna, nucleus_10x_rna or nucleus_multiome_rna; categorical covariate of scVI "
                      "and scANVI.",
        "target_enriched": "True if the sample came from a preparation that enriched selected cell types.",
        "abundance_eligible": "Sample-level abundance eligibility from the source audit (same as "
                              "atlas_abundance_eligible).",
        "atlas_experimental_group": "Curated design group: Reference/control, Perturbation or Mixed "
                                    "control/perturbation pool.",
        "atlas_perturbation_class": "Curated perturbation class, or None/reference.",
        "atlas_condition_display": "Short description of the sample condition.",
        "atlas_abundance_eligible": "True only for cells from abundance-eligible samples; use these cells alone for "
                                    "composition summaries.",
    },
    "Quality control": {
        "n_genes_unique": "Detected genes (genes with at least one Unique count), recomputed from the count matrix.",
        "total_counts_unique": "Total Unique UMI counts (library size), recomputed from the count matrix.",
        "mt_fraction": "Fraction of Unique counts from mitochondrial genes (symbols beginning mt-).",
        "ribo_fraction": "Fraction of Unique counts from ribosomal protein genes (Rps, Rpl).",
        "hb_fraction": "Fraction of Unique counts from haemoglobin genes (Hba, Hbb).",
        "hard_pass": "Passed the hard floors of at least 200 detected genes and 500 UMIs.",
        "low_genes": "Adaptive signal: log1p detected genes more than three MADs below the sample median.",
        "low_umi": "Adaptive signal: log1p UMIs more than three MADs below the sample median.",
        "high_mt": "Adaptive signal: mitochondrial fraction more than three MADs above the sample median.",
        "adaptive_signal_count": "Number of adaptive signals (0-3).",
        "adaptive_fail": "Two or more adaptive signals (cell removed); False for every atlas cell.",
        "high_complexity": "Genes or UMIs (log1p) more than three MADs above the sample median; a warning used with "
                           "Scrublet to confirm doublets.",
        "scrublet_score": "Scrublet doublet score within the sample.",
        "scrublet_predicted": "Scrublet doublet call within the sample.",
        "doublet_confirmed": "Predicted doublet with high complexity or lineage conflict (removed); False for every "
                             "atlas cell.",
        "ambient_suspect": "Placeholder for an ambient-RNA flag; no ambient correction or flagging was run, so it is "
                           "False for every cell (see hb_fraction).",
        "qc_pass": "Passed sample-level quality control; True for every atlas cell.",
        "source_gene_count_mismatch": "Recomputed detected genes differ from the source field.",
        "source_umi_count_mismatch": "Recomputed UMIs differ from the source field.",
    },
    "Cohort-level annotation (before integration)": {
        "cluster_original": "Leiden cluster within the cohort before label repair (cohort-specific identifier).",
        "cluster": "Leiden cluster within the cohort used for the cohort-level label (cohort-specific identifier).",
        "cosra_cell_type_id": f"{COHORT_LABEL}: catalog identifier (COSRA:nnnn).",
        "cell_type_level_1": f"{COHORT_LABEL}: L1 lineage.",
        "cell_type_level_2": f"{COHORT_LABEL}: L2 class.",
        "cell_type_level_3": f"{COHORT_LABEL}: L3 type; empty when the label is at L1 or L2.",
        "cell_type": f"{COHORT_LABEL}: display label at its own level.",
        "annotation_resolution": f"{COHORT_LABEL}: level (L1, L2 or L3).",
        "annotation_confidence": f"{COHORT_LABEL}: confidence.",
        "catalog_version": f"{COHORT_LABEL}: catalog version.",
        "repair_decision_hash": f"{COHORT_LABEL}: hash of the decision record.",
        "annotation_method": f"{COHORT_LABEL}: method (Leiden clustering, Scanpy t-test markers, catalog-constrained "
                             "language-model candidates reviewed by the authors).",
        "annotation_marker_method": f"{COHORT_LABEL}: marker ranking method.",
        "pre_atlas_cosra_cell_type_id": "Copy of cosra_cell_type_id kept under the pre_atlas prefix.",
        "pre_atlas_cell_type_level_1": "Copy of cell_type_level_1 kept under the pre_atlas prefix.",
        "pre_atlas_cell_type_level_2": "Copy of cell_type_level_2 kept under the pre_atlas prefix.",
        "pre_atlas_cell_type_level_3": "Copy of cell_type_level_3 kept under the pre_atlas prefix.",
        "pre_atlas_cell_type": "Copy of cell_type kept under the pre_atlas prefix.",
        "pre_atlas_annotation_resolution": "Copy of annotation_resolution kept under the pre_atlas prefix.",
        "pre_atlas_annotation_confidence": "Copy of annotation_confidence kept under the pre_atlas prefix.",
        "pre_atlas_catalog_version": "Copy of catalog_version kept under the pre_atlas prefix.",
        "pre_atlas_repair_decision_hash": "Copy of repair_decision_hash kept under the pre_atlas prefix.",
        "pre_atlas_annotation_method": "Copy of annotation_method kept under the pre_atlas prefix.",
        "pre_atlas_annotation_marker_method": "Copy of annotation_marker_method kept under the pre_atlas prefix.",
    },
    "Integration model (scANVI)": {
        "atlas_l2_seed": "L2 label that supervised scANVI ('Unknown' = unlabelled).",
        "atlas_seed_source": "How the seed label was derived: confirmed_current_level, probable_l3_parent_l2, "
                             "developmental_provisional_anchor or unlabeled.",
        "atlas_l2_prediction": "scANVI predicted L2 class (seed 0).",
        "atlas_l2_probability": "scANVI probability of the predicted class.",
        "atlas_l2_second_prediction": "Second most probable scANVI class.",
        "atlas_l2_second_probability": "Probability of the second most probable class.",
        "atlas_l2_margin": "Difference between the two highest class probabilities.",
        "atlas_l2_normalized_entropy": "Entropy of the class probabilities divided by its maximum.",
        "atlas_prediction_high_confidence": "Prediction met the high-confidence rule on probability and margin.",
        "atlas_prediction_seed_agreement": "L2 predictions of the two scANVI training seeds agree.",
    },
    "Coarse atlas annotation": {
        "atlas_cluster": "Leiden cluster of the integrated graph (resolution 0.8; 56 clusters).",
        "atlas_l2_current": "L2 assignment of the coarse review, before fine subclustering.",
        "atlas_review_status": "How the coarse L2 was set: not_required, reviewed_cluster_assignment or "
                               "reviewed_scanvi_cellwise.",
        "atlas_review_decision_hash": "Hash of the coarse review decision record.",
        "atlas_coarse_cluster": "Copy of atlas_cluster kept with the coarse labels.",
        "atlas_coarse_cell_type_level_1": "Coarse L1 lineage before fine annotation.",
        "atlas_coarse_cell_type_level_2": "Coarse L2 class before fine annotation.",
        "atlas_coarse_cell_type_level_3": "Coarse L3 type before fine annotation, if any.",
        "atlas_coarse_cosra_cell_type_id": "Catalog identifier of the coarse label.",
        "atlas_coarse_annotation_confidence": "Confidence of the coarse label.",
        "atlas_coarse_annotation_resolution": "Level of the coarse label.",
        "atlas_coarse_review_status": "Copy of atlas_review_status kept with the coarse labels.",
    },
    "Final annotation": {
        "fine_subcluster": "Lineage-restricted subcluster (class::index) whose decision is in the annotation record.",
        "atlas_l3_candidate": "L3 candidate of the subcluster before the life-stage check; empty when none.",
        "atlas_cell_type_level_1": "Final L1 lineage.",
        "atlas_l1_annotation_source": "Kept from version 1.0.0: atlas_l2 (L1 derived from the coarse L2 class) or "
                                      "scanvi_prediction_fallback (73 cells whose coarse label stayed Unknown took the "
                                      "parent of their top scANVI prediction). The final L1 follows the fine annotation.",
        "atlas_cell_type_level_2": "Final L2 class.",
        "atlas_cell_type_level_3": "Final L3 type; empty for a parent-level (L2) label.",
        "atlas_cell_type_display": "Final display label: the L3 type when present, otherwise the L2 class.",
        "atlas_annotation_level": "Level of the final label (L2 or L3).",
        "atlas_annotation_resolution": "Level of the final label (same as atlas_annotation_level).",
        "atlas_cosra_cell_type_id": "Catalog identifier of the final label at its level.",
        "atlas_annotation_confidence": "Confidence of the final label (High, Medium, Low).",
        "atlas_l3_status": "Status of the L3 assignment: expert_reviewed_l3, expert_reviewed_parent_l2_fallback, "
                           "expert_reviewed_l3_perturbation_context or metadata_age_parent_l2_fallback.",
        "atlas_age_applicability": "Compatibility of the final label with the sample's life stage: compatible, "
                                   "incompatible_parent_fallback, not_applicable_parent_fallback or "
                                   "perturbation_induced_developmental_program.",
        "atlas_pre_age_correction_l3": "L3 label before the audit of source ages, for cells that the audit moved to "
                                       "L2; empty otherwise.",
        "atlas_state": "Cell state recorded separately from identity, as free text proposed with the subcluster label "
                       "(for example cycling, myelinating; 21 values, not part of the catalog); empty when none.",
        "atlas_annotation_reason_code": "Reason for the final label (for example marker_confirmed, "
                                        "catalog_single_leaf, parent_fallback_nondiscriminatory).",
        "atlas_expert_review_status": "Review status of the subcluster decision ('approved').",
        "atlas_expert_review_hash": "Hash of the 68-subcluster annotation record.",
        "atlas_annotation_method": "Method of the final labels (scANVI L2, lineage-restricted Leiden subclusters, "
                                   "Scanpy t-test markers, language-model candidates, expert review).",
        "atlas_marker_method": "Marker ranking method of the final labels.",
        "atlas_catalog_version": "Catalog version of the final labels.",
        "atlas_version": "Atlas version.",
    },
}


def main() -> None:
    out = C.output_dir("release")
    old = pd.read_csv(OLD)
    described = {column: (group, text) for group, fields in GROUPS.items() for column, text in fields.items()}
    missing = sorted(set(old["column"]) - set(described))
    extra = sorted(set(described) - set(old["column"]))
    if missing or extra:
        raise SystemExit(f"undocumented fields: {missing}; unknown fields: {extra}")
    obs = C.h5_read_obs(C.ATLAS_V11, list(old["column"]))
    rows = []
    for column, dtype in zip(old["column"], old["dtype"]):
        group, text = described[column]
        values = obs[column]
        n_unique = int(values.astype(str).nunique())
        if dtype in {"str", "category", "bool"} and n_unique <= 12:
            counts = values.astype(str).value_counts()
            observed = "; ".join(f"{k or '(empty)'} ({v:,})" for k, v in counts.items())
        elif dtype in {"str", "category"}:
            observed = f"{n_unique:,} distinct values"
        else:
            numeric = pd.to_numeric(values, errors="coerce")
            observed = f"min {numeric.min():.4g}; median {numeric.median():.4g}; max {numeric.max():.4g}"
        rows.append({"column": column, "group": group, "dtype": dtype, "description": text, "observed_values": observed})
    table = pd.DataFrame(rows)
    C.write_table(table, out / "atlas_obs_data_dictionary.csv")
    C.write_receipt(out, "data_dictionary", inputs=[OLD], outputs=[out / "atlas_obs_data_dictionary.csv"],
                    results={"fields": len(table), "groups": table["group"].value_counts().to_dict()})
    print(table.groupby("group").size().to_string())


if __name__ == "__main__":
    main()
