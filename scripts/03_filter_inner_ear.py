"""Filter the scBaseCount sample universe down to confirmed inner-ear samples.

Runs the shared matcher over every free-text and ontology field of the human and
mouse samples and records the evidence behind each hit. Samples with anatomical
evidence in the `tissue` field are accepted outright (Tier A); samples resting on
weaker evidence (Tier B) are kept only when `config/review_decisions.csv` says the
manual pass confirmed them.

Outputs
  data/interim/candidates.parquet / .csv   confirmed samples with evidence columns
  data/interim/filter_stats.json           funnel counts, including what was dropped
"""

from __future__ import annotations

import pandas as pd

from common import (
    DATA_INTERIM,
    TARGET_TAXA,
    apply_review_decisions,
    ensure_dirs,
    load_review_decisions,
    log,
    require,
    write_json,
)
from matching import (
    ALLEN_REGION_CODE,
    BARE_AUDITORY,
    BARE_EAR,
    INVITRO_EAR_MODEL,
    OTHER_ORGAN,
    OTIC_INTENT,
    PLACEHOLDER,
    VESTIBULAR_TUMOR,
    InnerEarMatcher,
    MatchResult,
)


def suggest_call(record: dict, result: MatchResult) -> tuple[str, str]:
    """Pre-judge a review-queue row so the human pass is a confirmation, not a triage."""
    reason = result.review_reason()
    tissue = str(record.get("tissue") or "").strip()
    weak_fields = sorted({h.field for h in result.hits if h.tier == "A" and h.strength == "weak"})
    support = " | ".join(str(record.get(f) or "") for f in ("cell_line", "perturbation", "disease"))
    all_text = f"{tissue} | {support}"

    if ALLEN_REGION_CODE.search(tissue) or BARE_AUDITORY.match(tissue):
        return "reject", (
            f"'{tissue}' is a central-nervous-system region label (Allen Brain Atlas nomenclature); "
            "the central auditory pathway is outside the agreed scope"
        )
    if INVITRO_EAR_MODEL.search(tissue) and OTIC_INTENT.search(all_text):
        return "accept", (
            "Stem-cell derived material with an explicit otic / inner-ear differentiation protocol; "
            "the anatomical evidence sits in the perturbation or cell-line field rather than in `tissue`"
        )
    if VESTIBULAR_TUMOR.search(tissue):
        return "uncertain", (
            "Vestibular schwannoma: a tumour of the vestibulocochlear nerve sheath. In scope if you want "
            "ear-related pathology, out of scope if you need inner-ear sensory tissue"
        )
    if VESTIBULAR_TUMOR.search(support) and (OTHER_ORGAN.search(tissue) or PLACEHOLDER.match(tissue)):
        return "reject", (
            f"Vestibular schwannoma appears only as study context; the sequenced material is '{tissue}'"
        )
    if "ontology_id_only" in reason:
        if OTHER_ORGAN.search(tissue):
            return "reject", (
                f"scBaseCount's tissue_ontology_term_id contradicts its own tissue text ('{tissue}') - "
                "an annotation error rather than inner-ear material"
            )
        if PLACEHOLDER.match(tissue) and (OTHER_ORGAN.search(support) or support.strip(" |")):
            return "reject", (
                f"Tissue text is the placeholder '{tissue}' and the supporting fields point elsewhere "
                f"({support[:90]}); the inner-ear ontology ID is not trustworthy on its own"
            )
        return "uncertain", (
            f"Only the ontology ID says inner ear; the tissue text '{tissue}' neither confirms nor "
            "contradicts it, so the original study needs a look"
        )
    if BARE_EAR.match(tissue):
        return "reject", (
            f"'{tissue}' without further qualification denotes pinna skin in mouse immunology and "
            "dermatology work, not the inner ear"
        )
    if weak_fields and OTHER_ORGAN.search(tissue):
        return "reject", (
            f"The sequenced tissue is another organ ('{tissue}'); the inner-ear wording comes from "
            f"{', '.join(weak_fields)} - patient comorbidity, treatment history or annotation noise"
        )
    if "ambiguous_keyword_only" in reason:
        if OTHER_ORGAN.search(tissue):
            return "reject", f"Only an ambiguous keyword matched and the tissue is another organ ('{tissue}')"
        return "uncertain", f"Only an ambiguous keyword matched on tissue '{tissue}'; needs the study context to judge"
    return "uncertain", f"Weak evidence from {', '.join(weak_fields) or 'ambiguous keywords'}; check the study"


def main() -> None:
    ensure_dirs()
    universe_path = require(DATA_INTERIM / "samples_universe.parquet", "scripts/01_fetch_scbasecount_metadata.py")
    matcher = InnerEarMatcher()
    log(f"lexicon: {len(matcher.tier_a)} Tier A rules, {len(matcher.tier_b)} Tier B rules, "
        f"{len(matcher.span_excl)} span vetoes, {len(matcher.ctx_excl)} context vetoes, "
        f"{len(matcher.onto_ids)} ontology IDs "
        f"({len(matcher.onto_blocklist)} blocked, {len(matcher.onto_veto_ids)} counter-signals)")

    universe = pd.read_parquet(universe_path)
    target = universe[universe["organism"].isin(TARGET_TAXA)].copy()
    log(f"universe {len(universe):,} SRX -> {len(target):,} SRX for {TARGET_TAXA}")

    rows: list[dict] = []
    n_span_vetoed = 0
    n_context_dropped = 0
    for record in target.to_dict("records"):
        result = matcher.match_record(record)
        n_span_vetoed += len(result.span_vetoed)
        if not result.matched:
            continue
        if result.droppable():
            n_context_dropped += 1
            continue

        regions = result.regions(matcher.region_order)
        pool = result.accepted() or result.hits
        tier = result.tier()
        suggested, note = ("accept", "Anatomical inner-ear term in the tissue field") if tier == "A" else suggest_call(record, result)
        enriched = dict(record)
        enriched.update(
            {
                "match_tier": tier,
                "review_status": "auto_accept" if tier == "A" else "need_review",
                "review_reason": result.review_reason(),
                "suggested_call": suggested,
                "suggestion_note": note,
                "mapped_region": regions[0] if regions else "",
                "all_regions": "; ".join(regions),
                "match_fields": "; ".join(dict.fromkeys(h.field for h in pool)),
                "match_rules": "; ".join(dict.fromkeys(h.rule for h in pool)),
                "match_evidence": result.evidence(),
                "context_veto": result.context_flags(),
                "sample_kind": matcher.sample_kind(record),
            }
        )
        rows.append(enriched)

    matched = pd.DataFrame(rows)
    if matched.empty:
        raise SystemExit("No inner-ear candidates matched - check config/inner_ear_terms.yaml")
    n_matched = len(matched)
    n_tier_b_matched = int((matched["match_tier"] == "B").sum())

    decisions = load_review_decisions()
    candidates, n_rejected = apply_review_decisions(matched, decisions, label="Tier B samples")

    # Strong evidence needs no verdict; weak evidence without one is still pending.
    unreviewed = candidates["review_decision"] == "not_reviewed"
    candidates.loc[unreviewed & (candidates["match_tier"] == "A"), "review_decision"] = "auto_accepted"
    candidates.loc[unreviewed & (candidates["match_tier"] == "B"), "review_decision"] = "pending_review"
    n_pending = int((candidates["review_decision"] == "pending_review").sum())
    if n_pending:
        log(f"WARNING: {n_pending} Tier B samples are not in config/review_decisions.csv yet - "
            f"see the suggested_call column and add a verdict")

    ordered = ["srx_accession", "organism", "match_tier", "review_decision", "mapped_region",
               "sample_kind", "tissue", "tissue_ontology_term_id", "disease", "perturbation", "cell_line",
               "obs_count", "review_reason", "review_note"]
    rest = [c for c in candidates.columns if c not in ordered]
    candidates = candidates[[c for c in ordered if c in candidates.columns] + rest].sort_values(
        ["match_tier", "organism", "mapped_region", "obs_count"], ascending=[True, True, True, False]
    )

    candidates.to_parquet(DATA_INTERIM / "candidates.parquet", index=False)
    candidates.to_csv(DATA_INTERIM / "candidates.csv", index=False, encoding="utf-8-sig")
    write_json(
        DATA_INTERIM / "filter_stats.json",
        {
            "universe_total": len(universe),
            "universe_human_mouse": len(target),
            "lexicon_matched": n_matched,
            "span_vetoed_hits": n_span_vetoed,
            "context_vetoed_samples": n_context_dropped,
            "tier_b_matched": n_tier_b_matched,
            "tier_b_rejected_in_review": n_rejected,
            "tier_b_pending_review": n_pending,
            "confirmed": len(candidates),
        },
    )

    log(f"confirmed: {len(candidates):,} SRX, {int(candidates['obs_count'].sum()):,} cells")
    log(f"  lexicon matched {n_matched:,}, of which {n_rejected:,} rejected in manual review")
    log(f"  span-veto blocked {n_span_vetoed:,} look-alike hits, "
        f"context veto dropped {n_context_dropped:,} samples outright")
    log("")
    log("by evidence tier:")
    for tier, n in candidates["match_tier"].value_counts().items():
        cells = int(candidates.loc[candidates["match_tier"] == tier, "obs_count"].sum())
        log(f"    Tier {tier}: {n:>4} samples, {cells:>10,} cells")
    log("by organism x tier:")
    for (organism, tier), n in candidates.groupby(["organism", "match_tier"]).size().items():
        log(f"    {organism:15s} Tier {tier}: {n:>4}")
    log("by region (primary):")
    for region, n in candidates["mapped_region"].value_counts().items():
        cells = int(candidates.loc[candidates["mapped_region"] == region, "obs_count"].sum())
        log(f"    {region:24s} {n:>4} samples, {cells:>10,} cells")
    log("by sample kind:")
    for kind, n in candidates["sample_kind"].value_counts().items():
        log(f"    {kind:32s} {n:>4}")


if __name__ == "__main__":
    main()
