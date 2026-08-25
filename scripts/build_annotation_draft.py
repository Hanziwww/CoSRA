"""Build a conservative, auditable annotation draft from one cohort evidence bundle.

The script never applies a decision.  It limits Parquet reads to catalog marker
genes, writes a review JSON plus a compact Markdown table, and leaves the
closed-vocabulary decision to the reviewer.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cosra.catalog import Catalog, load_catalog, validate_annotation_decision
from cosra.config import CosraConfig, load_config
from cosra.utils import atomic_output, write_json_atomic


@dataclass(frozen=True)
class CandidateEvidence:
    cosra_id: str
    score: float
    signature_score: float
    core_detected: tuple[str, ...]
    core_enriched: tuple[str, ...]
    auxiliary_detected: tuple[str, ...]
    auxiliary_enriched: tuple[str, ...]
    conflicts: tuple[str, ...]
    pseudobulk_positive: tuple[str, ...]


def _id_from_signature(column: str) -> str:
    return column.removesuffix("_UCell").replace("COSRA_", "COSRA:")


def _lineage_hint(cluster: str) -> str | None:
    prefix = cluster.split("_", 1)[0]
    mapping = {
        "blood": "Blood",
        "epithelial": "Epithelial",
        "glial": "Glial",
        "immune": "Immune",
        "mesenchymal": "Mesenchymal",
        "neural": "Neural",
        "vascular": "Vascular",
    }
    return mapping.get(prefix)


def _read_catalog_marker_rows(path: Path, genes: list[str]) -> pd.DataFrame:
    columns = [
        "cluster",
        "comparison",
        "gene_symbol",
        "log2fc",
        "detection_target",
        "detection_difference",
        "auc",
        "passes_marker_filter",
    ]
    if not path.exists() or not set(columns).issubset(pq.ParquetFile(path).schema_arrow.names):
        return pd.DataFrame(columns=columns)
    try:
        frame = pd.read_parquet(
            path,
            columns=columns,
            filters=[("gene_symbol", "in", genes), ("comparison", "==", "one_vs_rest")],
        )
    except (TypeError, ValueError):
        frame = pd.read_parquet(path, columns=columns)
        frame = frame.loc[
            frame["gene_symbol"].isin(genes) & frame["comparison"].eq("one_vs_rest")
        ]
    frame["cluster"] = frame["cluster"].astype(str)
    return frame


def _read_catalog_pseudobulk(path: Path, genes: list[str]) -> pd.DataFrame:
    columns = ["cluster", "gene_symbol", "log2FoldChange", "inferential_status"]
    if not path.exists() or not set(columns).issubset(pq.ParquetFile(path).schema_arrow.names):
        return pd.DataFrame(columns=columns)
    try:
        frame = pd.read_parquet(path, columns=columns, filters=[("gene_symbol", "in", genes)])
    except (TypeError, ValueError):
        frame = pd.read_parquet(path, columns=columns)
        frame = frame.loc[frame["gene_symbol"].isin(genes)]
    frame["cluster"] = frame["cluster"].astype(str)
    return frame


def _candidate_evidence(
    cosra_id: str,
    signature_score: float,
    catalog: Catalog,
    marker_rows: pd.DataFrame,
    pseudobulk_rows: pd.DataFrame,
    detection_min: float,
) -> CandidateEvidence:
    definitions = catalog.marker_evidence.loc[catalog.marker_evidence["cosra_id"].eq(cosra_id)]
    core = set(definitions.loc[definitions["marker_role"].eq("core"), "gene_symbol"])
    auxiliary = set(
        definitions.loc[
            definitions["marker_role"].isin(["supporting", "sibling"]), "gene_symbol"
        ]
    )
    exclusions = set(
        definitions.loc[
            definitions["direction"].eq("negative")
            | definitions["marker_role"].eq("exclusion"),
            "gene_symbol",
        ]
    )
    by_gene = marker_rows.drop_duplicates("gene_symbol").set_index("gene_symbol")

    def detected(genes: set[str]) -> tuple[str, ...]:
        return tuple(
            sorted(
                gene
                for gene in genes
                if gene in by_gene.index
                and float(by_gene.at[gene, "detection_target"]) >= detection_min
            )
        )

    def enriched(genes: set[str]) -> tuple[str, ...]:
        return tuple(
            sorted(
                gene
                for gene in genes
                if gene in by_gene.index
                and float(by_gene.at[gene, "detection_target"]) >= detection_min
                and float(by_gene.at[gene, "detection_difference"]) >= 0.15
                and float(by_gene.at[gene, "log2fc"]) >= 0.5
            )
        )

    core_detected = detected(core)
    core_enriched = enriched(core)
    auxiliary_detected = detected(auxiliary)
    auxiliary_enriched = enriched(auxiliary)
    conflicts = tuple(
        sorted(
            gene
            for gene in exclusions
            if gene in by_gene.index
            and float(by_gene.at[gene, "detection_target"]) >= detection_min
            and float(by_gene.at[gene, "detection_difference"]) >= 0.05
        )
    )
    positive_genes = core | auxiliary
    pseudobulk_positive = tuple(
        sorted(
            set(
                pseudobulk_rows.loc[
                    pseudobulk_rows["gene_symbol"].isin(positive_genes)
                    & (pd.to_numeric(pseudobulk_rows["log2FoldChange"], errors="coerce") > 0),
                    "gene_symbol",
                ]
            )
        )
    )
    score = (
        3.0 * len(core_enriched)
        + 1.25 * len(set(core_detected) - set(core_enriched))
        + 0.8 * len(auxiliary_enriched)
        + 0.25 * len(set(auxiliary_detected) - set(auxiliary_enriched))
        + 2.0 * signature_score
        - 2.5 * len(conflicts)
    )
    return CandidateEvidence(
        cosra_id=cosra_id,
        score=float(score),
        signature_score=float(signature_score),
        core_detected=core_detected,
        core_enriched=core_enriched,
        auxiliary_detected=auxiliary_detected,
        auxiliary_enriched=auxiliary_enriched,
        conflicts=conflicts,
        pseudobulk_positive=pseudobulk_positive,
    )


def _state_for_label(
    row: pd.Series,
    packet: dict[str, Any],
    evidence: CandidateEvidence,
) -> str:
    allowed = [value for value in str(row["allowed_states"]).split("|") if value]
    genes = set(packet.get("top_50_overall", [])) | set(packet.get("top_30_sibling_specific", []))
    if "cycling" in allowed and len(genes & {"Mki67", "Top2a", "Ube2c", "Pclaf", "Stmn1"}) >= 2:
        return "cycling"
    if "interferon" in allowed and len(genes & {"Ifit1", "Ifit3", "Isg15", "Irf7"}) >= 2:
        return "interferon"
    if "inflammatory" in allowed and len(
        genes & {"Il1b", "Tnf", "Ccl3", "Ccl4", "S100a8", "S100a9"}
    ) >= 2:
        return "inflammatory"
    if "stressed" in allowed and len(
        genes & {"Fos", "Jun", "Junb", "Atf3", "Ddit3", "Hspa1a", "Hspa1b"}
    ) >= 3:
        return "stressed"
    if evidence.cosra_id == "COSRA:0060":
        myelin = set(evidence.core_detected) | (genes & {"Mbp", "Mpz", "Plp1", "Pmp22", "Cnp"})
        return "myelinating" if len(myelin) >= 2 else "nonmyelinating"
    if evidence.cosra_id == "COSRA:0082" and "contractile" in allowed:
        return "contractile"
    if evidence.cosra_id in {"COSRA:0003", "COSRA:0030", "COSRA:0031", "COSRA:0055"}:
        return "developing"
    if "homeostatic" in allowed:
        return "homeostatic"
    if "naive" in allowed:
        return "naive"
    if "developing" in allowed:
        return "developing"
    return allowed[0]


def _age_text(observed_ages: list[str], row: pd.Series | None) -> str:
    observed = "|".join(observed_ages) if observed_ages else "not_available"
    if row is None:
        return f"observed_ages={observed}; no_label_assigned"
    window = str(row.get("developmental_window", "not_specified")) or "not_specified"
    return f"observed_ages={observed}; catalog_window={window}"


def _markdown_table(frame: pd.DataFrame) -> str:
    """Render a small dependency-free Markdown table."""
    columns = list(frame.columns)

    def clean(value: Any) -> str:
        if pd.isna(value):
            return ""
        return str(value).replace("|", "\\|").replace("\n", " ")

    rows = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    rows.extend(
        "| " + " | ".join(clean(value) for value in record) + " |"
        for record in frame.itertuples(index=False, name=None)
    )
    return "\n".join(rows)


def _build_label(
    packet: dict[str, Any],
    signature_row: pd.Series,
    catalog: Catalog,
    cell_lookup: pd.DataFrame,
    marker_rows: pd.DataFrame,
    pseudobulk_rows: pd.DataFrame,
    observed_ages: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    cluster = str(packet["cluster"])
    lineage = _lineage_hint(cluster)
    active = cell_lookup.loc[cell_lookup["status"].eq("active")]
    if lineage:
        active = active.loc[active["level_1"].eq(lineage)]
    signature_by_id = {
        _id_from_signature(column): float(signature_row[column])
        for column in signature_row.index
        if column.endswith("_UCell")
    }
    detection_min = 0.4 if int(packet["n_cells"]) < 20 else 0.25
    candidates = [
        _candidate_evidence(
            cosra_id,
            signature_by_id.get(cosra_id, 0.0),
            catalog,
            marker_rows,
            pseudobulk_rows,
            detection_min,
        )
        for cosra_id in active["cosra_id"]
    ]
    candidates.sort(
        key=lambda item: (
            item.score,
            len(item.core_enriched),
            len(item.core_detected),
            item.signature_score,
        ),
        reverse=True,
    )
    # A broad Type-I SGN signature should not mask a subtype when both the
    # subtype core marker and its sibling discriminator are detected.  The
    # promoted subtype remains Probable because these catalog entries have one
    # subtype-specific core marker rather than two independent core markers.
    subtype_promoted = False
    if lineage == "Neural" and candidates[0].cosra_id == "COSRA:0050":
        by_gene = marker_rows.drop_duplicates("gene_symbol").set_index("gene_symbol")

        def gene_detected(gene: str) -> bool:
            return bool(
                gene in by_gene.index
                and float(by_gene.at[gene, "detection_target"]) >= detection_min
            )

        subtype_pairs = {
            "COSRA:0051": ("Calb2", "Pcdh20"),
            "COSRA:0053": ("Pou4f1", "Lypd1"),
            "COSRA:0054": ("Prph", "Th"),
        }
        supported_subtypes = [
            cosra_id
            for cosra_id, pair in subtype_pairs.items()
            if all(gene_detected(gene) for gene in pair)
        ]
        if len(supported_subtypes) == 1:
            promoted = next(
                item for item in candidates if item.cosra_id == supported_subtypes[0]
            )
            candidates = [promoted] + [
                item for item in candidates if item.cosra_id != promoted.cosra_id
            ]
            subtype_promoted = True
    best = candidates[0]
    second = candidates[1] if len(candidates) > 1 else None
    candidate_ids = [item.cosra_id for item in candidates[:3]]
    rare_fail = str(packet.get("rare_type_gate", "pass")) != "pass"
    two_core_enriched = len(best.core_enriched) >= 2
    two_core_detected = len(best.core_detected) >= 2
    auxiliary_support = bool(best.auxiliary_enriched or best.auxiliary_detected)
    decisive_conflict = bool(best.conflicts)
    tied = bool(
        second
        and len(second.core_detected) >= 1
        and len(second.core_detected) == len(best.core_detected)
        and best.score - second.score < 0.75
    )

    numeric_cluster = lineage is None
    if rare_fail:
        confidence = "Unknown"
    elif two_core_enriched and auxiliary_support and not decisive_conflict and not tied:
        confidence = "Confirmed"
    elif (
        two_core_detected
        and len(best.core_enriched) >= 1
        and not decisive_conflict
        and not tied
    ):
        confidence = "Probable"
    elif (
        not numeric_cluster
        and len(best.core_detected) >= 1
        and best.signature_score >= 0.05
        and not decisive_conflict
        and not tied
    ):
        confidence = "Probable"
    elif tied or len(best.core_detected) >= 1 or decisive_conflict:
        confidence = "Ambiguous"
    else:
        confidence = "Unknown"

    # Unassigned coarse clusters require especially strong evidence for a type label.
    if numeric_cluster and confidence == "Probable" and not two_core_detected:
        confidence = "Ambiguous"
    cosra_id = best.cosra_id if confidence in {"Confirmed", "Probable"} else ""
    row = cell_lookup.loc[best.cosra_id]
    state = _state_for_label(row, packet, best) if cosra_id else "Unassigned"
    supporting = list(
        dict.fromkeys(
            list(best.core_enriched)
            + list(best.core_detected)
            + list(best.auxiliary_enriched)
            + list(best.auxiliary_detected)
        )
    )
    if not supporting:
        supporting = list(packet.get("top_50_overall", []))[:5]
    excluded = [item.cosra_id for item in candidates[1:] if item.conflicts][:3]
    source_rows = catalog.marker_evidence.loc[
        catalog.marker_evidence["cosra_id"].isin(candidate_ids), "source_url"
    ]
    sources = list(dict.fromkeys(value for value in source_rows if value))[:3]
    pb_text = (
        f"{len(best.pseudobulk_positive)} catalog markers have positive paired-pseudobulk direction"
        if best.pseudobulk_positive
        else "paired-pseudobulk support is unavailable or non-positive for catalog markers"
    )
    if rare_fail:
        reason = (
            f"Rare-type gate failed for {packet['n_cells']} cells across {packet['n_samples']} "
            "samples; no cell-type label is assigned despite ranked marker evidence."
        )
    elif confidence == "Confirmed":
        reason = (
            f"Two enriched core markers ({', '.join(best.core_enriched)}) plus auxiliary "
            f"evidence support the active catalog label; {pb_text}."
        )
    elif confidence == "Probable" and subtype_promoted:
        reason = (
            f"Subtype core and sibling-discriminating markers ({', '.join(best.core_detected + best.auxiliary_detected)}) "
            "support a more precise SGN subtype than the broad Type-I signature; confidence "
            f"remains Probable because the subtype has one catalog core marker; {pb_text}."
        )
    elif confidence == "Probable":
        reason = (
            f"The active catalog label has the strongest lineage-compatible evidence, but "
            f"only {len(best.core_enriched)} core markers pass the full enrichment filter or "
            f"auxiliary separation is limited; {pb_text}."
        )
    elif confidence == "Ambiguous":
        reason = (
            "The evidence does not uniquely resolve an active closed-vocabulary label: "
            f"top candidates are {', '.join(candidate_ids[:2])}, with "
            f"{len(best.core_detected)} detected core markers and "
            f"{len(best.conflicts)} decisive negative-marker conflicts."
        )
    else:
        reason = (
            "No active catalog label has the required coherent two-core-marker evidence; "
            "the cluster is retained as Unknown rather than inheriting a source annotation."
        )
    payload = {
        "cosra_id": cosra_id,
        "confidence": confidence,
        "state": state,
        "candidate_labels": candidate_ids,
        "supporting_markers": supporting[:12],
        "conflicting_markers": list(best.conflicts),
        "excluded_candidates": excluded,
        "age_applicability": _age_text(observed_ages, row if cosra_id else None),
        "rationale": reason,
        "sources": sources,
    }
    audit = {
        "cluster": cluster,
        "n_cells": int(packet["n_cells"]),
        "n_samples": int(packet["n_samples"]),
        "rare_gate": packet.get("rare_type_gate", ""),
        "lineage_hint": lineage or "Unassigned",
        "selected": cosra_id,
        "confidence": confidence,
        "state": state,
        "candidate_1": best.cosra_id,
        "candidate_2": second.cosra_id if second else "",
        "core_enriched": ",".join(best.core_enriched),
        "core_detected": ",".join(best.core_detected),
        "auxiliary": ",".join(best.auxiliary_enriched or best.auxiliary_detected),
        "conflicts": ",".join(best.conflicts),
        "signature_score": round(best.signature_score, 6),
        "candidate_margin": round(best.score - second.score, 6) if second else np.nan,
    }
    return payload, audit


def build_draft(
    cohort_id: str,
    config: CosraConfig,
    catalog: Catalog,
    output_path: Path,
) -> tuple[Path, Path]:
    cache = config.paths.output_dir / "cache" / cohort_id
    evidence = json.loads((cache / "annotation_evidence.json").read_text(encoding="utf-8"))
    signatures = pd.read_parquet(cache / "signature_scores.parquet")
    signatures["cluster"] = signatures["cluster"].astype(str)
    signatures = signatures.set_index("cluster")
    marker_genes = sorted(set(catalog.marker_evidence["gene_symbol"]) - {""})
    marker_frame = _read_catalog_marker_rows(cache / "markers_cell_level.parquet", marker_genes)
    pseudobulk_frame = _read_catalog_pseudobulk(cache / "markers_pseudobulk.parquet", marker_genes)
    cell_lookup = catalog.cell_types.set_index("cosra_id", drop=False)
    adata = ad.read_h5ad(cache / "clustered_final.h5ad", backed="r")
    observed_ages = sorted(
        value for value in set(adata.obs.get("age", pd.Series(dtype=str)).astype(str)) if value
    )
    adata.file.close()

    labels: dict[str, Any] = {}
    audits: list[dict[str, Any]] = []
    for packet in evidence["cluster_packets"]:
        cluster = str(packet["cluster"])
        cluster_markers = marker_frame.loc[marker_frame["cluster"].eq(cluster)]
        cluster_pb = pseudobulk_frame.loc[pseudobulk_frame["cluster"].eq(cluster)]
        payload, audit = _build_label(
            packet,
            signatures.loc[cluster],
            catalog,
            cell_lookup,
            cluster_markers,
            cluster_pb,
            observed_ages,
        )
        labels[cluster] = payload
        audits.append(audit)
    decision = {
        "schema_version": 1,
        "cohort_id": cohort_id,
        "review_stage": "annotation",
        "catalog_version": catalog.version,
        "catalog_hash": catalog.digest,
        "config_hash": config.digest,
        "reviewer": "Codex/GPT conservative evidence draft",
        "labels": labels,
    }
    validate_annotation_decision(catalog, decision)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_path, decision)
    review_path = output_path.with_suffix(".md")
    audit_frame = pd.DataFrame(audits).sort_values(
        ["confidence", "lineage_hint", "cluster"], kind="stable"
    )
    counts = audit_frame["confidence"].value_counts().to_dict()
    lines = [
        f"# Annotation draft review: {cohort_id}",
        "",
        f"- Clusters: {len(audit_frame)}",
        f"- Confidence counts: `{json.dumps(counts, sort_keys=True)}`",
        f"- Catalog: `{catalog.version}`",
        "- Source annotations were not used as truth.",
        "",
        _markdown_table(audit_frame),
        "",
    ]
    with atomic_output(review_path) as partial:
        partial.write_text("\n".join(lines), encoding="utf-8")
    return output_path, review_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--config", type=Path, default=Path("config/cosra.yaml"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    catalog = load_catalog(config.paths.catalog_dir)
    output = args.output or (
        config.paths.output_dir / "reviews" / f"{args.cohort}.annotation.draft.json"
    )
    draft, review = build_draft(args.cohort, config, catalog, output)
    print(json.dumps({"draft": str(draft.resolve()), "review": str(review.resolve())}, indent=2))


if __name__ == "__main__":
    main()
