"""A3-A5. Integration metrics by component, over-integration checks and cohort-size checks.

Answers reviewer comments R2.1a-e. All metrics use the published CoSRA metric
functions (cosra/atlas_model.py) on the same 60,000-cell sample (seed 0,
stratified by cohort x cohort-level L2 class) that produced the published
values, with 30 nearest neighbours in each embedding.

1. Reproduction: the unintegrated PCA and the selected scANVI latent are scored
   exactly as in the release (batch = cohort, biology = scANVI seed labels) and
   compared with integration_metrics_cohort_id_seed0.json.
2. Label independence: the same components for the unsupervised scVI latent,
   and the biology components with two further label sets: the cohort-level
   L2 labels assigned within each cohort before integration, and the final
   expert L2 labels.
3. Over-integration: per-covariate enrichment (life stage, genotype,
   treatment, condition) within cohort x class, scored for each embedding;
   per-type same-type neighbour purity and cross-cohort mixing (observed
   other-cohort neighbours over the share expected from that type's cohort
   composition); lineage purity.
4. Cohort size: held-out (whole-cohort masking) accuracy per cohort against
   cohort size, and same-cohort neighbour enrichment per cohort.

Outputs (outputs/cosra/revision/r1/a3_integration/):
  metric_components.csv      embedding x label set x metric
  covariate_enrichment.csv   embedding x covariate
  celltype_purity_mixing.csv displayed type x embedding
  lineage_purity.csv         L1 lineage x embedding
  cohort_size_checks.csv     one row per cohort
  a3_integration_receipt.json
"""

from __future__ import annotations

import json

import _common as C  # noqa: I001  (sets thread limits before numpy)
import numpy as np
import pandas as pd

V10 = C.ATLAS_V10_DIR
OBS = V10 / "atlas_obs.parquet"
UMAP = C.FIGURE_SOURCE / "figure_2_umap_source.parquet"
EMBEDDINGS = {
    "PCA (unintegrated)": V10 / "X_pca_unintegrated.npy",
    "scVI": V10 / "X_scvi_cohort_id_seed0.npy",
    "scANVI": V10 / "X_scanvi_cohort_id_seed0.npy",
    "scANVI (seed 1)": V10 / "X_scanvi_cohort_id_seed1.npy",
}
PUBLISHED = V10 / "integration_metrics_cohort_id_seed0.json"
CV_PREDICTIONS = V10 / "cross_validation_predictions.parquet"
NEIGHBORS = 30
COVARIATES = ("age_stage", "genotype", "treatment", "condition_role")

F = C.cosra_functions(
    "atlas_model",
    ["_stratified_indices", "_knn_indices", "_normalized_lisi", "_silhouette_scaled", "_majority_macro_f1",
     "_covariate_enrichment"],
)


def batch_components(embedding: np.ndarray, neighbors: np.ndarray, batch: np.ndarray) -> dict[str, float]:
    lisi = F["_normalized_lisi"](batch, neighbors, mixing=True)
    asw = F["_silhouette_scaled"](embedding, batch, batch=True, seed=0)
    mixing = float(np.mean(batch[neighbors] != batch[:, None]))
    return {"batch_lisi": lisi, "batch_asw": asw, "batch_neighbor_mixing": mixing,
            "batch_composite": float(np.mean([lisi, asw, mixing]))}


def biology_components(embedding: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    keep = ~pd.Series(labels).isin(["Unknown", "", "nan", "None"]).to_numpy()
    emb, lab = embedding[keep], labels[keep]
    neighbors = F["_knn_indices"](emb, min(NEIGHBORS, len(emb) - 1))
    clisi = F["_normalized_lisi"](lab, neighbors, mixing=False)
    asw = F["_silhouette_scaled"](emb, lab, batch=False, seed=0)
    purity = float(np.mean(lab[neighbors] == lab[:, None]))
    f1 = F["_majority_macro_f1"](lab, neighbors)
    return {"biology_clisi": clisi, "biology_asw": asw, "biology_neighbor_purity": purity,
            "label_vote_macro_f1": f1, "biology_composite": float(np.mean([clisi, asw, purity, f1])),
            "n_labelled_cells": int(keep.sum())}


def covariate_by_name(frame: pd.DataFrame, embedding: np.ndarray, covariate: str) -> tuple[float, int]:
    """The release's covariate-enrichment score restricted to one covariate (same groups, sampling and k)."""

    rng = np.random.default_rng(0)
    scores: list[float] = []
    # Reproduce the random stream of _covariate_enrichment: it iterates the covariates in order and draws
    # samples only for groups above 2,000 cells; consume the draws of earlier covariates first.
    for name in COVARIATES:
        values = frame[name].fillna("").astype(str)
        usable = ~values.str.lower().isin({"", "unknown", "nan", "none", "unresolved"})
        rows_all = np.flatnonzero(usable.to_numpy())
        local = frame.iloc[rows_all].copy()
        local["_row"] = rows_all
        for _, group in local.groupby(["cohort_id", "cell_type_level_2"], observed=True, sort=True):
            rows = group["_row"].to_numpy(dtype=np.int64)
            local_values = values.iloc[rows].to_numpy()
            counts = pd.Series(local_values).value_counts()
            if len(counts) < 2 or (counts < 20).any() or len(rows) < 50:
                continue
            if len(rows) > 2_000:
                rows = np.sort(rng.choice(rows, size=2_000, replace=False))
                local_values = values.iloc[rows].to_numpy()
            if name != covariate:
                continue
            neighbors = F["_knn_indices"](embedding[rows], min(15, len(rows) - 1))
            same = float(np.mean(local_values[neighbors] == local_values[:, None]))
            probabilities = pd.Series(local_values).value_counts(normalize=True).to_numpy()
            expected = float(np.square(probabilities).sum())
            scores.append(float(np.clip((same - expected) / max(1.0 - expected, 1e-6), 0.0, 1.0)))
        if name == covariate:
            break
    return (float(np.mean(scores)) if scores else float("nan")), len(scores)


def main() -> None:
    out = C.output_dir("a3_integration")
    obs = pd.read_parquet(OBS)
    final = pd.read_parquet(UMAP, columns=["cell_id", "atlas_l1", "atlas_l2", "atlas_fine_cell_type"])
    if not (obs.index.astype(str) == final["cell_id"].astype(str)).all():
        raise AssertionError("atlas obs and final-label table are not in the same cell order")
    for column in ("atlas_l1", "atlas_l2", "atlas_fine_cell_type"):
        obs[f"final_{column}"] = final[column].to_numpy()

    with C.resource_guard("a3_integration", ram_gb=8.0) as guard:
        selected = F["_stratified_indices"](obs, maximum=60_000, group_columns=["cohort_id", "cell_type_level_2"],
                                            seed=0)
        frame = obs.iloc[selected].reset_index(drop=True)
        batch = frame["cohort_id"].astype(str).to_numpy()
        label_sets = {
            "scANVI seed labels": frame["atlas_l2_seed"].fillna("Unknown").astype(str).to_numpy(),
            "cohort-level L2 (before integration)": frame["cell_type_level_2"].fillna("Unknown").astype(str).to_numpy(),
            "final expert L2": frame["final_atlas_l2"].astype(str).to_numpy(),
        }
        fine = frame["final_atlas_fine_cell_type"].astype(str).to_numpy()
        lineage = frame["final_atlas_l1"].astype(str).to_numpy()

        component_rows, covariate_rows, type_rows, lineage_rows = [], [], [], []
        neighbor_cache: dict[str, np.ndarray] = {}
        for name, path in EMBEDDINGS.items():
            embedding = np.asarray(np.load(path, mmap_mode="r")[selected], dtype=np.float32)
            neighbors = F["_knn_indices"](embedding, NEIGHBORS)
            neighbor_cache[name] = neighbors
            for metric, value in batch_components(embedding, neighbors, batch).items():
                component_rows.append({"embedding": name, "label_set": "cohort (batch)", "metric": metric,
                                       "value": value})
            for label_name, labels in label_sets.items():
                for metric, value in biology_components(embedding, labels).items():
                    component_rows.append({"embedding": name, "label_set": label_name, "metric": metric,
                                           "value": value})
            aggregate = F["_covariate_enrichment"](frame, embedding, seed=0)
            covariate_rows.append({"embedding": name, "covariate": "all (release metric)", "enrichment": aggregate,
                                   "n_groups": None})
            for covariate in COVARIATES:
                value, n_groups = covariate_by_name(frame, embedding, covariate)
                covariate_rows.append({"embedding": name, "covariate": covariate, "enrichment": value,
                                       "n_groups": n_groups})
            same_type = fine[neighbors] == fine[:, None]
            other_cohort = batch[neighbors] != batch[:, None]
            for cell_type in np.unique(fine):
                rows = fine == cell_type
                cohorts = pd.Series(batch[rows]).value_counts()
                n_type = int(rows.sum())
                expected = 1.0 - ((cohorts * (cohorts - 1)).sum() / max(n_type * (n_type - 1), 1))
                observed = float(np.mean(other_cohort[rows] & same_type[rows]) / max(np.mean(same_type[rows]), 1e-9))
                type_rows.append({
                    "embedding": name, "cell_type": cell_type, "n_cells_sample": n_type,
                    "n_cohorts_sample": int(len(cohorts)),
                    "same_type_purity": float(np.mean(same_type[rows])),
                    "other_cohort_share_within_type": observed,
                    "expected_other_cohort_share": float(expected),
                    "mixing_ratio": float(observed / expected) if expected > 0 else float("nan"),
                })
            for name_l1 in np.unique(lineage):
                rows = lineage == name_l1
                lineage_rows.append({"embedding": name, "lineage": name_l1, "n_cells_sample": int(rows.sum()),
                                     "lineage_purity": float(np.mean(lineage[neighbors[rows]] == name_l1))})
            print(f"  scored {name}", flush=True)

        components = pd.DataFrame(component_rows)
        covariates = pd.DataFrame(covariate_rows)
        baseline_cov = covariates[covariates["embedding"] == "PCA (unintegrated)"].set_index("covariate")["enrichment"]
        covariates["retention_vs_pca"] = covariates.apply(
            lambda r: r["enrichment"] / baseline_cov[r["covariate"]] if baseline_cov[r["covariate"]] else np.nan,
            axis=1)
        types = pd.DataFrame(type_rows)
        lineages = pd.DataFrame(lineage_rows)

        # Reproduction check against the published release metrics.
        published = json.loads(PUBLISHED.read_text(encoding="utf-8"))
        checks = {}
        for name, key in (("PCA (unintegrated)", "baseline"), ("scANVI", "integrated")):
            mine = components[(components["embedding"] == name)
                              & components["label_set"].isin(["cohort (batch)", "scANVI seed labels"])]
            mine = dict(zip(mine["metric"], mine["value"]))
            mine["isolated_label_macro_f1"] = mine.pop("label_vote_macro_f1")
            for metric in ("batch_lisi", "batch_asw", "batch_neighbor_mixing", "batch_composite", "biology_clisi",
                           "biology_asw", "biology_neighbor_purity", "isolated_label_macro_f1", "biology_composite"):
                checks[f"{key}.{metric}"] = abs(mine[metric] - published[key][metric])
            checks[f"{key}.biological_covariate_enrichment"] = abs(
                float(covariates[(covariates["embedding"] == name)
                                 & (covariates["covariate"] == "all (release metric)")]["enrichment"].iloc[0])
                - published[key]["biological_covariate_enrichment"])
        max_gap = max(checks.values())

        # Cohort size: held-out accuracy (whole-cohort masking) and same-cohort neighbour enrichment.
        predictions = pd.read_parquet(CV_PREDICTIONS)
        held_rows = []
        for cohort, group in predictions.groupby("cohort_id", observed=True):
            correct = group["truth"].astype(str).to_numpy() == group["prediction"].astype(str).to_numpy()
            recalls = pd.Series(correct).groupby(group["truth"].astype(str).to_numpy()).mean()
            held_rows.append({"cohort_id": cohort, "heldout_cells": int(len(group)),
                              "heldout_accuracy": float(correct.mean()),
                              "heldout_macro_recall": float(recalls.mean()), "fold": int(group["fold"].iloc[0])})
        sizes = obs.groupby("cohort_id", observed=True).size().rename("atlas_cells").reset_index()
        cohort_rows = sizes.merge(pd.DataFrame(held_rows), on="cohort_id", how="left")
        for name in ("PCA (unintegrated)", "scANVI"):
            neighbors = neighbor_cache[name]
            same_cohort = batch[neighbors] == batch[:, None]
            ratios = {}
            for cohort in np.unique(batch):
                rows = batch == cohort
                # expected same-cohort share among neighbours of the same final L2 class
                expected = []
                for l2 in np.unique(label_sets["final expert L2"][rows]):
                    in_class = label_sets["final expert L2"] == l2
                    expected.append(((batch[in_class] == cohort).sum() - 1) / max(in_class.sum() - 1, 1)
                                    * (rows & in_class).sum())
                expected_share = float(np.sum(expected) / rows.sum())
                ratios[cohort] = float(np.mean(same_cohort[rows])) / max(expected_share, 1e-9)
            column = "same_cohort_enrichment_" + ("pca" if name.startswith("PCA") else "scanvi")
            cohort_rows[column] = cohort_rows["cohort_id"].map(ratios)
        cohort_rows["study_accession"] = cohort_rows["cohort_id"].str.split("__").str[0].str.upper()
        spearman = float(cohort_rows[["atlas_cells", "heldout_accuracy"]].corr(method="spearman").iloc[0, 1])

        C.write_table(components, out / "metric_components.csv")
        C.write_table(covariates, out / "covariate_enrichment.csv")
        C.write_table(types, out / "celltype_purity_mixing.csv")
        C.write_table(lineages, out / "lineage_purity.csv")
        C.write_table(cohort_rows, out / "cohort_size_checks.csv")

    def value(embedding, label_set, metric):
        row = components[(components["embedding"] == embedding) & (components["label_set"] == label_set)
                         & (components["metric"] == metric)]
        return float(row["value"].iloc[0])

    summary = {}
    for label_set in label_sets:
        base = value("PCA (unintegrated)", label_set, "biology_composite")
        summary[label_set] = {e: value(e, label_set, "biology_composite") / base for e in ("scVI", "scANVI")}
    pivot = types.pivot_table(index="cell_type", columns="embedding", values=["same_type_purity", "mixing_ratio"])
    purity_change = (pivot["same_type_purity"]["scANVI"] - pivot["same_type_purity"]["PCA (unintegrated)"])
    results = {
        "n_metric_cells": int(len(selected)),
        "reproduction_max_abs_difference": max_gap,
        "batch_composite": {e: value(e, "cohort (batch)", "batch_composite") for e in EMBEDDINGS},
        "biology_composite_ratio_to_pca": summary,
        "covariate_retention": covariates.pivot_table(index="covariate", columns="embedding",
                                                      values="retention_vs_pca").round(4).to_dict(),
        "types_with_purity_drop_over_0.05": purity_change[purity_change < -0.05].round(3).to_dict(),
        "median_mixing_ratio": types.groupby("embedding")["mixing_ratio"].median().round(3).to_dict(),
        "heldout_accuracy_vs_cohort_size_spearman": spearman,
    }
    C.write_receipt(
        out, "a3_integration",
        inputs=[OBS, UMAP, PUBLISHED, CV_PREDICTIONS, *EMBEDDINGS.values()],
        outputs=[out / f for f in ("metric_components.csv", "covariate_enrichment.csv", "celltype_purity_mixing.csv",
                                   "lineage_purity.csv", "cohort_size_checks.csv")],
        parameters={"neighbors": NEIGHBORS, "metric_cells": 60000, "sample_strata": "cohort_id x cell_type_level_2",
                    "seed": 0},
        results=results,
        guard_state=guard,
    )
    print(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
