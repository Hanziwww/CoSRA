"""Assemble the validation workbook of the data record from the saved analysis tables.

Writes outputs/cosra/revision/r1/workbook/validation_tables.xlsx with one sheet per table and a README sheet that
describes every sheet. Every value is copied from a saved analysis output; nothing is recomputed here. The same
tables, with their receipts, are in validation/validation_tables.zip of the data record.
"""

from __future__ import annotations

import json
from pathlib import Path

import _common as C  # noqa: I001
import pandas as pd

R = C.REVISION_ROOT
EXPECTED = Path(__file__).resolve().parent / "a7_expected_mapping_gse234926.csv"


def sheets() -> list[tuple[str, str, pd.DataFrame]]:
    a1, a2, a3, a5, a6, a7, a8 = (R / name for name in ("a1_selection", "a2_qc", "a3_integration", "a5_capped",
                                                        "a6_stage_markers", "a7_query", "a8_spatial"))
    receipt = json.loads((a7 / "a7_query_mapping_receipt.json").read_text(encoding="utf-8"))
    overall = {k: v for k, v in receipt["results"].items() if not isinstance(v, (dict, list))}
    overall.update({f"shared_space_{k}": v for k, v in receipt["results"]["shared_space_check"].items()})
    return [
        ("selection_funnel", "Experiments remaining at each selection step, with the criterion and the exclusions.",
         pd.read_csv(a1 / "selection_funnel.csv")),
        ("selection_log", "Every matched or reviewed experiment: identifiers, organism, region, material, assay, input "
         "cells, last step passed, step and reason of exclusion and, for atlas samples, their design.",
         pd.read_csv(a1 / "selection_log.csv")),
        ("source_files", "Input matrix of each of the 47 selected experiments: bucket address and download URL, size, "
         "SHA-256 and MD5 (base64) of the local copy, and the size, MD5, CRC32C and generation reported by the public "
         "bucket; matches_bucket is True when size and MD5 agree.", pd.read_csv(R / "release" / "source_files_47.csv")),
        ("design_by_cohort", "Reference, perturbation and mixed-pool samples and cells per study.",
         pd.read_csv(a1 / "design_by_cohort.csv")),
        ("per_sample_qc", "Quality control per experiment: input cells, cells removed by the fixed floors, by the "
         "two-signal rule and as doublets, retained cells, thresholds (log1p for genes and UMIs, fraction for "
         "mitochondrial counts) and medians and quartiles of the quality metrics.", pd.read_csv(a2 / "per_sample_qc.csv")),
        ("qc_by_cohort", "The same counts per cohort.", pd.read_csv(a2 / "qc_reconciliation.csv")),
        ("metric_components", "Components and composites of batch mixing and conservation for the unintegrated "
         "principal components, scVI and both scANVI seeds, with each label set.",
         pd.read_csv(a3 / "metric_components.csv")),
        ("within_cohort_structure", "Enrichment of neighbours for a cell's own covariate value within cohort and "
         "class, per embedding and covariate, and the retention relative to the unintegrated space.",
         pd.read_csv(a3 / "covariate_enrichment.csv")),
        ("type_purity_mixing", "Per display label and embedding: cells and cohorts in the scored sample, fraction of "
         "same-label neighbours, observed and expected share of neighbours from other cohorts, and their ratio.",
         pd.read_csv(a3 / "celltype_purity_mixing.csv")),
        ("lineage_purity", "Fraction of neighbours from the same lineage, per lineage and embedding.",
         pd.read_csv(a3 / "lineage_purity.csv")),
        ("cohort_checks", "Per cohort: atlas cells, accuracy and macro recall with the labels of the cohort masked, and the "
         "enrichment of neighbours for the cell's own cohort without and with integration.",
         pd.read_csv(a3 / "cohort_size_checks.csv")),
        ("scib_benchmark", "Default scib-metrics benchmark (version 0.6) of the three embeddings on the scored "
         "sample, cohort as batch, with cohort-level labels and with final labels; scores without min-max scaling.",
         pd.read_csv(a3 / "scib_benchmark.csv")),
        ("seed_agreement", "Two scANVI training seeds: agreement of class predictions, adjusted Rand index of the "
         "cluster partitions and median Jaccard index of the sets of 30 nearest neighbours; and, for the released "
         "model, the share of cells that agree with the majority lineage (L1) and class (L2) of their 15 nearest "
         "neighbours.", pd.read_csv(C.FIGURE_SOURCE / "figure_3d_graph_stability.csv")),
        ("structure_by_model", "Structure within cohorts retained relative to the unintegrated space, per covariate "
         "and model; the model with the sample as batch variable is given for all covariates together.",
         pd.read_csv(C.ROOT / "outputs" / "cosra" / "publication" / "scientific_data_v1.2.0" / "figure_source_data"
                     / "figure_3c_covariate_retention.csv")),
        ("capped_retraining", "Released model and a model trained on at most 10,000 cells per cohort: composites, "
         "agreement of class predictions and agreement of each cell's type with the majority type of its neighbours.",
         pd.read_csv(a5 / "comparison.csv")),
        ("capped_per_label", "Per display label: fraction of same-label neighbours and mixing between cohorts in the "
         "released and the retrained latent space.", pd.read_csv(a5 / "per_type.csv")),
        ("marker_panel", "Marker panel: genes per display label with their source.",
         pd.read_csv(C.FIGURE_SOURCE / "figure_4_marker_panel_snapshot.csv")),
        ("stage_marker_ranks", "Panel genes of each label in each life stage with at least 20 cells: detection, mean "
         "log-normalized expression and rank of the label among all labels present at that stage.",
         pd.read_csv(a6 / "stage_marker_specificity.csv")),
        ("stage_marker_summary", "Per display label: life stages with at least 20 cells and the number of panel genes "
         "ranked among the three highest labels at every stage.", pd.read_csv(a6 / "stage_marker_summary.csv")),
        ("query_expected", "Mapping test (GSE234926): correspondence between author types and atlas labels, fixed "
         "before the mapping (score_fine False: no counterpart type in the catalogue, scored at class level only).",
         pd.read_csv(EXPECTED, keep_default_na=False)),
        ("query_summary", "Per author type: nuclei, expected class and type, most frequent atlas label and its share, "
         "agreement at class and type level, agreement of the scANVI class prediction and median vote share.",
         pd.read_csv(a7 / "query_summary.csv")),
        ("query_vs_atlas_labels", "Nuclei of each author type assigned to each atlas display label (majority label "
         "of the 30 nearest atlas cells).", pd.read_csv(a7 / "author_vs_cosra.csv")),
        ("query_overall", "Overall statistics of the mapping test: gene matching, agreement, vote shares and the "
         "comparison of 2,000 re-embedded atlas cells with their released coordinates.",
         pd.DataFrame({"statistic": list(overall), "value": list(overall.values())})),
        ("spatial_marker_sets", "Marker genes of atlas types used for the GeoMx profiles (genes detected in GeoMx).",
         pd.read_csv(a8 / "marker_genes.csv")),
        ("spatial_scores", "Score of the marker set of each atlas type in each GeoMx segment (raw and relative to "
         "the overall signal of the segment).", pd.read_csv(a8 / "marker_scores.csv")),
        ("spatial_contrasts", "Per type: median scores by segment type and condition, and Mann-Whitney tests between "
         "segment types in control animals with Benjamini-Hochberg adjustment.",
         pd.read_csv(a8 / "region_contrast.csv").filter(regex="^(?!.*share)")),
    ]


def main() -> None:
    out_dir = C.output_dir("workbook")
    path = out_dir / "validation_tables.xlsx"
    tables = sheets()
    readme = pd.DataFrame([{"sheet": name, "rows": len(frame), "description": text} for name, text, frame in tables])
    partial = path.with_name(path.name + ".partial.xlsx")
    with pd.ExcelWriter(partial, engine="openpyxl") as writer:
        readme.to_excel(writer, sheet_name="README", index=False)
        for name, _, frame in tables:
            if len(name) > 31:
                raise ValueError(f"sheet name too long: {name}")
            frame.to_excel(writer, sheet_name=name, index=False)
    partial.replace(path)
    C.write_receipt(out_dir, "validation_workbook", inputs=[], outputs=[path],
                    results={"sheets": readme.to_dict("records")})
    print(readme[["sheet", "rows"]].to_string(index=False))


if __name__ == "__main__":
    main()
