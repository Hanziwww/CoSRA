"""A1. Rebuild the sample-selection funnel and a per-experiment selection log.

Answers reviewer comments R2.3 (how the 47 experiments were chosen; whether a
wild-type-only pool would be larger) and supplies the retrieval facts for
editor comment E2.1.

Inputs are the saved inventory report, the manual review decisions, the
CoSRA source audit, the study-level source decisions, the release tables and
the per-sample QC records. Nothing is recomputed from expression data.

Outputs (outputs/cosra/revision/r1/a1_selection/):
  selection_funnel.csv      one row per selection stage
  selection_log.csv         one row per screened experiment that reached review
  design_by_cohort.csv      reference/perturbation/mixed samples and cells per cohort
  a1_selection_receipt.json inputs, outputs and headline numbers
"""

from __future__ import annotations

import re

import _common as C  # noqa: I001  (must precede pandas: sets thread limits)
import pandas as pd

SUMMARY = C.ROOT / "docs" / "reports" / "summary.md"
REVIEW = C.ROOT / "config" / "review_decisions.csv"
SOURCE_AUDIT = C.ROOT / "outputs" / "cosra" / "audit" / "source_audit.csv"
SOURCE_DECISIONS = C.ROOT / "config" / "cosra_source_decisions.csv"
SELECTED_47 = C.TABLES / "selected_sra_samples_47.csv"
INCLUDED_46 = C.TABLES / "included_samples_46.csv"
DESIGN_46 = C.TABLES / "sample_design_review_46.csv"

MATERIAL_REASON = {
    "organoid": "Stem-cell-derived organoid, not native tissue",
    "explant": "Cultured explant, not native tissue",
    "vestibular_primary": "Vestibular organ, not cochlea",
    "unclear_or_out_of_scope": "Inner-ear region not specified in the source record",
}


def screening_counts(text: str) -> dict[str, int]:
    """Parse the screening table of the saved inventory report."""

    def number(label: str) -> int:
        match = re.search(rf"^\|\s*{re.escape(label)}\s*\|\s*([\d,]+)\s*\|", text, flags=re.MULTILINE)
        if match is None:
            raise ValueError(f"screening row not found in {SUMMARY}: {label}")
        return int(match.group(1).replace(",", ""))

    vetoes = re.search(r"([\d,]+) text matches and ([\d,]+) samples rejected by context rules", text)
    tier_b = re.search(r"The lexicon flagged ([\d,]+) weak-evidence records", text)
    release = re.search(r"release is `([0-9-]+)` in `(gs://[^`]+)`", text)
    snapshot = re.search(r"metadata snapshot was retrieved ([0-9T:+-]+)", text)
    if not (vetoes and tier_b and release and snapshot):
        raise ValueError("inventory report is missing veto, tier or release statements")
    return {
        "scbasecount": number("scBaseCount"),
        "human_mouse": number("Human and mouse"),
        "lexicon": number("Lexicon matches"),
        "span_vetoed_hits": int(vetoes.group(1).replace(",", "")),
        "context_vetoed_samples": int(vetoes.group(2).replace(",", "")),
        "tier_b": int(tier_b.group(1).replace(",", "")),
        "included": number("Included"),
        "release": release.group(1),
        "bucket": release.group(2),
        "snapshot": snapshot.group(1),
    }


def qc_record(sample_id: str) -> dict:
    import json

    matches = sorted(C.COHORT_ROOT.glob(f"*/evidence/qc/{sample_id}.qc.json"))
    if not matches:
        raise FileNotFoundError(f"QC record missing for {sample_id}")
    return json.loads(matches[0].read_text(encoding="utf-8"))


def main() -> None:
    out = C.output_dir("a1_selection")
    report = SUMMARY.read_text(encoding="utf-8")
    counts = screening_counts(report)

    review = pd.read_csv(REVIEW, encoding="utf-8-sig")
    audit = pd.read_csv(SOURCE_AUDIT, low_memory=False, keep_default_na=False)
    decisions = pd.read_csv(SOURCE_DECISIONS, keep_default_na=False)
    selected = pd.read_csv(SELECTED_47, keep_default_na=False)
    included = pd.read_csv(INCLUDED_46, keep_default_na=False)
    design = pd.read_csv(DESIGN_46, keep_default_na=False)

    # Consistency checks between the saved report and the per-record tables.
    tier_a = int((audit["srx_accession"].notna()).sum()) - int((review["decision"] == "accept").sum())
    assert len(audit) == counts["included"] == 141, (len(audit), counts["included"])
    assert counts["lexicon"] == tier_a + counts["tier_b"], (counts["lexicon"], tier_a, counts["tier_b"])
    n_review = len(review)
    n_review_accept = int((review["decision"] == "accept").sum())
    n_review_reject = int((review["decision"] == "reject").sum())
    n_sra_recovered = int(review["review_reason"].str.contains("found_via_sra").sum())
    assert n_review == counts["tier_b"] + n_sra_recovered

    mouse = audit[audit["organism"] == "Mus musculus"]
    native = mouse[mouse["source_category"] == "native_mouse_cochlea"]
    selected_ids = set(selected["sample_id"])
    included_ids = set(included["sample_id"])
    assert selected_ids <= set(native["srx_accession"]) and len(selected_ids) == 47
    assert included_ids <= selected_ids and len(included_ids) == 46
    failed_ids = sorted(selected_ids - included_ids)
    failed_qc = {sample: qc_record(sample) for sample in failed_ids}

    def cells(frame: pd.DataFrame) -> int:
        return int(pd.to_numeric(frame["obs_count"], errors="coerce").fillna(0).sum())

    material_excluded = mouse[mouse["source_category"] != "native_mouse_cochlea"]
    publication_excluded = native[~native["srx_accession"].isin(selected_ids)]
    funnel_rows = [
        {
            "stage": "scBaseCount release experiments (10x, 27 species)",
            "n_experiments": counts["scbasecount"],
            "excluded_at_stage": None,
            "criterion": f"scBaseCount release {counts['release']} in {counts['bucket']}; "
            f"metadata snapshot {counts['snapshot']}",
        },
        {
            "stage": "Human or mouse",
            "n_experiments": counts["human_mouse"],
            "excluded_at_stage": counts["scbasecount"] - counts["human_mouse"],
            "criterion": "Organism is Homo sapiens or Mus musculus",
        },
        {
            "stage": "Inner-ear lexicon match",
            "n_experiments": counts["lexicon"],
            "excluded_at_stage": counts["human_mouse"] - counts["lexicon"],
            "criterion": (
                f"Inner-ear term in metadata after vetoes ({counts['span_vetoed_hits']} look-alike text hits "
                f"blocked, {counts['context_vetoed_samples']} samples removed by context rules); "
                f"{tier_a} strong (tissue field) and {counts['tier_b']} weak-evidence matches"
            ),
        },
        {
            "stage": "Inner-ear experiments after manual review",
            "n_experiments": len(audit),
            "n_studies": int(audit["study_accession"].nunique()),
            "n_source_cells": cells(audit),
            "excluded_at_stage": n_review_reject,
            "criterion": (
                f"{n_review} weak-evidence or SRA-recovered records reviewed manually: "
                f"{n_review_accept} accepted, {n_review_reject} rejected"
            ),
        },
        {
            "stage": "Mouse",
            "n_experiments": len(mouse),
            "n_studies": int(mouse["study_accession"].nunique()),
            "n_source_cells": cells(mouse),
            "excluded_at_stage": len(audit) - len(mouse),
            "criterion": "CoSRA v1 is restricted to mouse",
        },
        {
            "stage": "Native primary cochlear tissue",
            "n_experiments": len(native),
            "n_studies": int(native["study_accession"].nunique()),
            "n_source_cells": cells(native),
            "excluded_at_stage": len(material_excluded),
            "criterion": "; ".join(
                f"{MATERIAL_REASON[key].split(',')[0].lower()} {value}"
                for key, value in material_excluded["source_category"].value_counts().items()
            ),
        },
        {
            "stage": "Dataset-linked peer-reviewed publication (selected)",
            "n_experiments": len(selected_ids),
            "n_studies": int(selected["study_accession"].nunique()),
            "n_source_cells": cells(native[native["srx_accession"].isin(selected_ids)]),
            "excluded_at_stage": len(publication_excluded),
            "criterion": "No dataset-linked peer-reviewed publication: "
            + ", ".join(
                f"{study} ({n})" for study, n in publication_excluded["study_accession"].value_counts().items()
            ),
        },
        {
            "stage": "Passed sample-level quality control (atlas)",
            "n_experiments": len(included_ids),
            "n_studies": int(included["cohort_id"].nunique()),
            "n_source_cells": cells(native[native["srx_accession"].isin(included_ids)]),
            "n_qc_pass_cells": int(included["n_cells"].astype(int).sum()),
            "excluded_at_stage": len(failed_ids),
            "criterion": "; ".join(
                f"{sample}: {record['n_source']:,} source cells, none met the hard gene and UMI floors"
                for sample, record in failed_qc.items()
                if record["n_hard_pass"] == 0
            ),
        },
    ]
    funnel = pd.DataFrame(funnel_rows)
    funnel.insert(0, "stage_order", range(1, len(funnel) + 1))
    C.write_table(funnel, out / "selection_funnel.csv")

    # Per-experiment selection log: records rejected at manual review, then every included
    # inner-ear experiment followed to the stage at which it left the funnel.
    log_rows: list[dict] = []
    for row in review[review["decision"] == "reject"].itertuples(index=False):
        log_rows.append(
            {
                "srx_accession": row.srx_accession,
                "organism": row.organism,
                "recorded_tissue": row.tissue,
                "last_stage_passed": "Inner-ear lexicon match",
                "excluded_at": "Manual review",
                "exclusion_reason": f"{row.review_reason}: {row.reason}",
                "status": "excluded",
            }
        )
    design_lookup = design.set_index("sample_id")
    included_lookup = included.set_index("sample_id")
    for row in audit.itertuples(index=False):
        record = {
            "srx_accession": row.srx_accession,
            "study_accession": row.study_accession,
            "gse_accession": row.gse_accession,
            "organism": row.organism,
            "mapped_region": row.mapped_region,
            "material_category": row.source_category,
            "cell_or_nucleus": row.cell_or_nucleus,
            "technology": row.technology,
            "n_source_cells": row.obs_count,
        }
        if row.organism != "Mus musculus":
            record.update(last_stage_passed="Inner-ear experiments after manual review", excluded_at="Mouse",
                          exclusion_reason="Human material; CoSRA v1 is restricted to mouse", status="excluded")
        elif row.source_category != "native_mouse_cochlea":
            record.update(last_stage_passed="Mouse", excluded_at="Native primary cochlear tissue",
                          exclusion_reason=MATERIAL_REASON[row.source_category], status="excluded")
        elif row.srx_accession not in selected_ids:
            record.update(last_stage_passed="Native primary cochlear tissue",
                          excluded_at="Dataset-linked peer-reviewed publication",
                          exclusion_reason=row.v1_reason, status="excluded")
        elif row.srx_accession not in included_ids:
            qc = failed_qc[row.srx_accession]
            record.update(last_stage_passed="Dataset-linked peer-reviewed publication (selected)",
                          excluded_at="Sample-level quality control",
                          exclusion_reason=(f"{qc['n_source']:,} source cells; {qc['n_hard_pass']} met the hard "
                                            "gene and UMI floors"), status="excluded")
        else:
            sample_design = design_lookup.loc[row.srx_accession]
            sample = included_lookup.loc[row.srx_accession]
            record.update(last_stage_passed="Passed sample-level quality control (atlas)", excluded_at="",
                          exclusion_reason="", status="atlas",
                          cohort_id=sample["cohort_id"], age_stage=sample["age_stage"],
                          experimental_group=sample_design["atlas_experimental_group"],
                          perturbation_class=sample_design["atlas_perturbation_class"],
                          target_enriched=sample["target_enriched"],
                          abundance_eligible=sample["atlas_abundance_eligible"],
                          n_qc_pass_cells=int(sample["n_cells"]))
        log_rows.append(record)
    log = pd.DataFrame(log_rows)
    C.write_table(log, out / "selection_log.csv")

    # Design per cohort and the reference-only ("wild-type") subset.
    merged = included.merge(
        design[["sample_id", "study_accession"]], on="sample_id", how="left", validate="one_to_one"
    )
    merged["n_cells"] = merged["n_cells"].astype(int)
    groups = {"Reference/control": "reference", "Perturbation": "perturbation"}
    merged["design"] = merged["atlas_experimental_group"].map(groups).fillna("mixed_pool")
    per_cohort = (
        merged.pivot_table(index="study_accession", columns="design", values="n_cells",
                           aggfunc=["count", "sum"], fill_value=0)
    )
    per_cohort.columns = [f"{'n_samples' if agg == 'count' else 'n_cells'}_{design_name}"
                          for agg, design_name in per_cohort.columns]
    per_cohort = per_cohort.reset_index()
    for column in ["n_samples_reference", "n_samples_perturbation", "n_samples_mixed_pool",
                   "n_cells_reference", "n_cells_perturbation", "n_cells_mixed_pool"]:
        if column not in per_cohort:
            per_cohort[column] = 0
    per_cohort["n_samples"] = per_cohort.filter(like="n_samples_").sum(axis=1)
    per_cohort["n_cells"] = per_cohort.filter(like="n_cells_").sum(axis=1)
    C.write_table(per_cohort, out / "design_by_cohort.csv")

    reference = merged[merged["design"] == "reference"]
    results = {
        "funnel": {row["stage"]: int(row["n_experiments"]) for row in funnel_rows},
        "manual_review": {"reviewed": n_review, "accepted": n_review_accept, "rejected": n_review_reject,
                          "sra_recovered_records": n_sra_recovered},
        "material_exclusions": material_excluded["source_category"].value_counts().to_dict(),
        "publication_exclusions": publication_excluded["study_accession"].value_counts().to_dict(),
        "qc_failures": {sample: {"n_source": record["n_source"], "n_hard_pass": record["n_hard_pass"]}
                        for sample, record in failed_qc.items()},
        "atlas_design_counts": merged["design"].value_counts().to_dict(),
        "reference_only_pool": {
            "samples": len(reference),
            "cohorts": int(reference["study_accession"].nunique()),
            "cells": int(reference["n_cells"].sum()),
        },
        "atlas_cells": int(merged["n_cells"].sum()),
    }
    C.write_receipt(
        out, "a1_selection",
        inputs=[SUMMARY, REVIEW, SOURCE_AUDIT, SOURCE_DECISIONS, SELECTED_47, INCLUDED_46, DESIGN_46],
        outputs=[out / "selection_funnel.csv", out / "selection_log.csv", out / "design_by_cohort.csv"],
        results=results,
    )
    print(funnel[["stage_order", "stage", "n_experiments", "excluded_at_stage"]].to_string(index=False))
    print({key: results[key] for key in ("atlas_design_counts", "reference_only_pool", "atlas_cells")})


if __name__ == "__main__":
    main()
