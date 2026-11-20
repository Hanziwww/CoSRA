"""A5. Sensitivity of the integrated space to cohort size: retraining with capped cohorts.

Answers reviewer comment R2.1e (to what extent was the size difference between studies controlled?).
scVI and scANVI were retrained with the release hyperparameters, batch key, assay covariate and seed labels,
on at most 10,000 randomly chosen cells per cohort (seed 0). All 321,152 cells were then embedded with the
capped model, and the capped and released latent spaces were compared on the release's 60,000-cell metric
sample (A3): batch and biology composites, per-type purity and cross-cohort mixing, agreement of L2
predictions, and leave-one-out neighbour-vote agreement with the final labels, separately for cells that
were and were not in the capped training set.

Training ran on CPU (the revision environment uses the CPU build of PyTorch 2.10); the count matrix was
streamed in row chunks, and only the 6,000 consensus HVGs were held in memory.

Outputs (outputs/cosra/revision/r1/a5_capped/):
  capped_cells.csv        cells used for training
  latent_capped.npy       30-dimensional capped scANVI latent of all cells
  comparison.csv          metric, released value, capped value
  per_type.csv            per displayed type: purity and mixing in both latents
  a5_capped_receipt.json
"""

from __future__ import annotations

import json

import _common as C  # noqa: I001
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

CAP = 10_000
CHUNK = 16384
MODEL_DIR = C.REVISION_ROOT / "a7_query" / "work" / "model" / "cohort_id_seed0" / "scanvi_l2"
CONFIG = {"n_hidden": 128, "n_latent": 30, "n_layers": 2, "dropout_rate": 0.1, "batch_size": 512,
          "train_size": 0.9, "scvi_max_epochs": 60, "scvi_patience": 10, "scanvi_max_epochs": 20,
          "samples_per_label": 100}

F = C.cosra_functions("atlas_model", ["_stratified_indices", "_knn_indices", "_normalized_lisi",
                                       "_silhouette_scaled", "_majority_macro_f1"])


def hvg_matrix(rows: np.ndarray, columns: np.ndarray) -> sparse.csr_matrix:
    """Raw counts of the given rows (sorted) and HVG columns, streamed from the atlas."""

    position = np.full(32285, -1, dtype=np.int64)
    position[columns] = np.arange(len(columns))
    blocks = []
    with h5py.File(C.ATLAS_V11, "r") as handle:
        x = handle["X"]
        indptr = x["indptr"]
        n_obs = int(x.attrs["shape"][0])
        for start in range(0, n_obs, CHUNK):
            end = min(start + CHUNK, n_obs)
            wanted = rows[(rows >= start) & (rows < end)] - start
            if not len(wanted):
                continue
            ptr = np.asarray(indptr[start:end + 1], dtype=np.int64)
            first, last = int(ptr[0]), int(ptr[-1])
            block = sparse.csr_matrix(
                (np.asarray(x["data"][first:last], dtype=np.float32),
                 np.asarray(x["indices"][first:last], dtype=np.int64), ptr - first), shape=(end - start, 32285))
            blocks.append(block[wanted][:, columns])
    return sparse.vstack(blocks, format="csr")


def batch_and_biology(embedding: np.ndarray, batch: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    neighbors = F["_knn_indices"](embedding, 30)
    lisi = F["_normalized_lisi"](batch, neighbors, mixing=True)
    asw = F["_silhouette_scaled"](embedding, batch, batch=True, seed=0)
    mixing = float(np.mean(batch[neighbors] != batch[:, None]))
    clisi = F["_normalized_lisi"](labels, neighbors, mixing=False)
    lasw = F["_silhouette_scaled"](embedding, labels, batch=False, seed=0)
    purity = float(np.mean(labels[neighbors] == labels[:, None]))
    f1 = F["_majority_macro_f1"](labels, neighbors)
    return {"batch_lisi": lisi, "batch_asw": asw, "batch_neighbor_mixing": mixing,
            "batch_composite": float(np.mean([lisi, asw, mixing])), "biology_clisi": clisi, "biology_asw": lasw,
            "biology_neighbor_purity": purity, "label_vote_macro_f1": f1,
            "biology_composite": float(np.mean([clisi, lasw, purity, f1]))}


def main() -> None:
    import anndata as ad
    import scvi
    import torch

    out = C.output_dir("a5_capped")
    torch.set_num_threads(C.MAX_THREADS)
    columns_obs = ["cohort_id", "assay_mode", "atlas_l2_seed", "atlas_l2_prediction", "atlas_cell_type_level_2",
                   "atlas_cell_type_display", "cell_type_level_2"]
    obs = C.h5_read_obs(C.ATLAS_V11, columns_obs)
    for column in columns_obs:
        obs[column] = obs[column].astype(str)
    var = C.h5_read_obs(C.ATLAS_V11, ["gene_symbol"], group="var")
    model_vars = torch.load(MODEL_DIR / "model.pt", map_location="cpu", weights_only=False)["var_names"]
    position = pd.Series(np.arange(len(var)), index=var.index.astype(str))
    hvg_columns = position.loc[list(model_vars)].to_numpy()

    rng = np.random.default_rng(0)
    capped = []
    for cohort, group in obs.groupby("cohort_id"):
        rows = np.flatnonzero(obs["cohort_id"].to_numpy() == cohort)
        capped.append(np.sort(rng.choice(rows, size=min(CAP, len(rows)), replace=False)))
    train_rows = np.sort(np.concatenate(capped))
    pd.DataFrame({"cell_id": obs.index[train_rows], "cohort_id": obs["cohort_id"].to_numpy()[train_rows]}).to_csv(
        out / "capped_cells.csv", index=False)

    work = out / "work"
    scvi_dir, scanvi_dir = work / "scvi_capped", work / "scanvi_capped"
    with C.resource_guard("a5_capped", ram_gb=11.0, gpu_gb=0.0) as guard:
        counts = hvg_matrix(train_rows, hvg_columns)
        train = ad.AnnData(X=sparse.csr_matrix(counts.shape, dtype=np.float32),
                           obs=obs.iloc[train_rows][["cohort_id", "assay_mode", "atlas_l2_seed"]].copy(),
                           var=pd.DataFrame(index=list(model_vars)))
        train.layers["counts"] = counts
        for column in ("cohort_id", "assay_mode", "atlas_l2_seed"):
            train.obs[column] = pd.Categorical(train.obs[column])
        scvi.settings.seed = 0
        scvi.model.SCVI.setup_anndata(train, layer="counts", batch_key="cohort_id", labels_key="atlas_l2_seed",
                                      categorical_covariate_keys=["assay_mode"])
        if (scanvi_dir / "model.pt").exists():  # resume after a failure in the evaluation stage
            scanvi = scvi.model.SCANVI.load(str(scanvi_dir), adata=train, accelerator="cpu")
            scvi_epochs = int(json.loads((work / "training.json").read_text())["scvi_epochs"])
        else:
            model = scvi.model.SCVI(train, n_hidden=CONFIG["n_hidden"], n_latent=CONFIG["n_latent"],
                                    n_layers=CONFIG["n_layers"], dropout_rate=CONFIG["dropout_rate"],
                                    dispersion="gene", gene_likelihood="nb", use_observed_lib_size=True)
            # The default in-memory logger is kept so that the training history (and early stopping) is recorded.
            model.train(max_epochs=CONFIG["scvi_max_epochs"], batch_size=CONFIG["batch_size"],
                        train_size=CONFIG["train_size"], validation_size=1 - CONFIG["train_size"],
                        early_stopping=True, early_stopping_patience=CONFIG["scvi_patience"],
                        check_val_every_n_epoch=1, accelerator="cpu", devices=1, enable_checkpointing=False)
            history = model.history or {}
            scvi_epochs = len(history["elbo_train"]) if "elbo_train" in history else -1
            model.save(str(scvi_dir), overwrite=True)
            scanvi = scvi.model.SCANVI.from_scvi_model(model, adata=train, labels_key="atlas_l2_seed",
                                                       unlabeled_category="Unknown")
            scanvi.train(max_epochs=CONFIG["scanvi_max_epochs"], n_samples_per_label=CONFIG["samples_per_label"],
                         batch_size=CONFIG["batch_size"], train_size=CONFIG["train_size"],
                         validation_size=1 - CONFIG["train_size"], accelerator="cpu", devices=1,
                         enable_checkpointing=False)
            scanvi.save(str(scanvi_dir), overwrite=True)
            C.write_json(work / "training.json", {"scvi_epochs": scvi_epochs,
                                                  "scanvi_epochs": len((scanvi.history or {}).get("elbo_train", []))})
        del counts, train

        latent = np.zeros((len(obs), CONFIG["n_latent"]), dtype=np.float32)
        predicted = np.empty(len(obs), dtype=object)
        for start in range(0, len(obs), CHUNK * 2):
            rows = np.arange(start, min(start + CHUNK * 2, len(obs)))
            chunk_counts = hvg_matrix(rows, hvg_columns)
            chunk = ad.AnnData(X=sparse.csr_matrix(chunk_counts.shape, dtype=np.float32),
                               obs=obs.iloc[rows][["cohort_id", "assay_mode"]].copy(),
                               var=pd.DataFrame(index=list(model_vars)))
            # Labels are not used for embedding or prediction; the unlabeled category avoids failures on any seed
            # label that happened to be absent from the capped training cells.
            chunk.obs["atlas_l2_seed"] = "Unknown"
            chunk.layers["counts"] = chunk_counts
            latent[rows] = scanvi.get_latent_representation(chunk)
            predicted[rows] = scanvi.predict(chunk)
            print(f"\r  embedded {rows[-1] + 1:,}/{len(obs):,} cells", end="", flush=True)
        print()
        np.save(out / "latent_capped.npy", latent)

        released = np.asarray(h5py.File(C.ATLAS_V11, "r")["obsm"]["X_scanvi"][:], dtype=np.float32)
        sample = F["_stratified_indices"](obs.rename(columns={"cell_type_level_2": "cell_type_level_2"}),
                                          maximum=60_000, group_columns=["cohort_id", "cell_type_level_2"], seed=0)
        batch = obs["cohort_id"].to_numpy()[sample]
        final_l2 = obs["atlas_cell_type_level_2"].to_numpy()[sample]
        fine = obs["atlas_cell_type_display"].to_numpy()[sample]
        trained = np.isin(sample, train_rows)
        rows_out = []
        per_type = []
        for name, embedding in (("released", released[sample]), ("capped", latent[sample])):
            metrics = batch_and_biology(embedding, batch, final_l2)
            neighbors = F["_knn_indices"](embedding, 15)
            vote = np.array([pd.Series(fine[n]).mode().iloc[0] for n in neighbors])
            metrics["fine_label_vote_agreement"] = float(np.mean(vote == fine))
            metrics["fine_label_vote_agreement_training_cells"] = float(np.mean((vote == fine)[trained]))
            metrics["fine_label_vote_agreement_left_out_cells"] = float(np.mean((vote == fine)[~trained]))
            for metric, value in metrics.items():
                rows_out.append({"metric": metric, "latent": name, "value": value})
            nn30 = F["_knn_indices"](embedding, 30)
            same = fine[nn30] == fine[:, None]
            other = batch[nn30] != batch[:, None]
            for cell_type in np.unique(fine):
                mask = fine == cell_type
                cohorts = pd.Series(batch[mask]).value_counts()
                n_t = int(mask.sum())
                expected = 1.0 - (cohorts * (cohorts - 1)).sum() / max(n_t * (n_t - 1), 1)
                observed = float(np.mean(other[mask] & same[mask]) / max(np.mean(same[mask]), 1e-9))
                per_type.append({"latent": name, "cell_type": cell_type, "n_cells_sample": n_t,
                                 "same_type_purity": float(np.mean(same[mask])),
                                 "mixing_ratio": observed / expected if expected > 0 else np.nan})
        agreement = float(np.mean(predicted == obs["atlas_l2_prediction"].to_numpy()))
        left_out = np.setdiff1d(np.arange(len(obs)), train_rows)
        agreement_left_out = float(np.mean(predicted[left_out] == obs["atlas_l2_prediction"].to_numpy()[left_out]))
        rows_out.append({"metric": "l2_prediction_agreement_all_cells", "latent": "capped vs released",
                         "value": agreement})
        rows_out.append({"metric": "l2_prediction_agreement_left_out_cells", "latent": "capped vs released",
                         "value": agreement_left_out})
        comparison = pd.DataFrame(rows_out).pivot_table(index="metric", columns="latent", values="value")
        C.write_table(comparison.reset_index(), out / "comparison.csv")
        C.write_table(pd.DataFrame(per_type), out / "per_type.csv")

    sizes = obs.groupby("cohort_id").size()
    results = {
        "cap_per_cohort": CAP,
        "training_cells": int(len(train_rows)),
        "cohorts_capped": int((sizes > CAP).sum()),
        "scvi_epochs": int(scvi_epochs),
        "l2_prediction_agreement_all_cells": agreement,
        "l2_prediction_agreement_left_out_cells": agreement_left_out,
        "comparison": comparison.round(4).to_dict(),
    }
    C.write_receipt(out, "a5_capped", inputs=[C.ATLAS_V11, MODEL_DIR / "model.pt"],
                    outputs=[out / "comparison.csv", out / "per_type.csv", out / "latent_capped.npy"],
                    parameters={**CONFIG, "cap": CAP, "accelerator": "cpu", "seed": 0}, results=results,
                    guard_state=guard)
    print(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
