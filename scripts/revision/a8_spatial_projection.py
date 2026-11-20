"""A8. Projection of CoSRA cell types onto public spatial transcriptomics (GeoMx, GSE312646).

Answers reviewer comment R2.5. GSE312646 (Yu et al., JCI Insight 2026) profiled
51 GeoMx segments in the spiral ganglion of 16-week-old CBA/CaJ mice:
neuronal segments ("neurons") and the surrounding non-neuronal segments
("supporting cells"), from control and noise-exposed animals. The marker
signal of the segments places both inside the ganglion (neuronal segments:
Nefh, Snap25; supporting-cell segments: Mpz, Pmp22, Plp1, Sox10). The study is
not part of CoSRA.

Reference profiles: mean counts per 10,000 for every displayed CoSRA type
with at least 50 postnatal (P8 or older) L3-labelled cells, computed from the
atlas count matrix in one streaming pass. Marker genes: for each type, up to
20 genes on the GeoMx panel that are highest in that type relative to the
next-highest type (at least 1 count per 10,000 in the type) and detected in
the GeoMx data (above twice the negative-probe level in at least a quarter of
segments).

Primary readout, marker score: per segment and type, the mean log2 ratio of
the type's marker signal to the segment's negative-probe level, minus the
segment's mean log2 ratio over all detected panel genes (neuronal segments
carry more RNA signal overall). Segment types are compared within controls
with a two-sided Mann-Whitney U test (Benjamini-Hochberg across types).

Secondary readout, deconvolution: per segment, background-subtracted values
(clipped at zero) on the detected marker genes are fitted by non-negative
least squares against the reference profiles, each gene scaled by its maximum
reference value; weights are normalised to shares.

Run from the repository root with ``python -I`` (the GEO download is treated
as untrusted input).

Outputs (outputs/cosra/revision/r1/a8_spatial/):
  reference_profiles.parquet  type x panel gene mean counts per 10,000
  marker_genes.csv            marker genes per type, with GeoMx detection
  marker_scores.csv           segment x type marker score
  aoi_shares.csv              segment x type deconvolved share
  region_contrast.csv         per type: marker score and share by segment and condition, tests
  a8_spatial_receipt.json
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common as C  # noqa: E402,I001  (sets thread limits before numpy)
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.optimize import nnls  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

GEOMX = C.ROOT / "data" / "external" / "revision" / "GSE312646" / "GSE312646_GeoMX_table.csv.gz"
DESIGN_46 = C.TABLES / "sample_design_review_46.csv"
CHUNK = 8192
MIN_CELLS = 50
MARKERS_PER_TYPE = 20
POSTNATAL = {"P8-P21", "P22+"}


def load_geomx() -> tuple[pd.DataFrame, pd.DataFrame]:
    table = pd.read_csv(GEOMX)
    first = table.columns[0]
    columns = [c for c in table.columns[1:] if not str(c).startswith("Unnamed")]
    altname = table.loc[0, columns].astype(str)
    names = table[first].astype(str)
    start = int(names[~names.isin(["AltName", "File Name", "nan"])].index[0])
    values = table.loc[start:, columns].apply(pd.to_numeric, errors="coerce")
    values.index = names.iloc[start:].to_numpy()
    meta = pd.DataFrame({"aoi": columns, "altname": altname.to_numpy()})
    meta["region"] = np.where(meta["aoi"].str.startswith("Neu"), "Neuronal segment", "Supporting-cell segment")
    meta["condition"] = np.where(meta["aoi"].str.contains("Nos"), "Noise", "Control")
    return values, meta


def main() -> None:
    out = C.output_dir("a8_spatial")
    geomx, meta = load_geomx()
    if "NegProbe-WTX" not in geomx.index:
        raise AssertionError("GeoMx table lacks the NegProbe-WTX background row")
    background = geomx.loc["NegProbe-WTX"]
    signal = geomx.drop(index="NegProbe-WTX")
    corrected = signal.sub(background, axis=1).clip(lower=0)
    ratio_to_background = signal.div(background, axis=1)
    detected = (ratio_to_background >= 2.0).mean(axis=1) >= 0.25

    design = pd.read_csv(DESIGN_46, keep_default_na=False).set_index("sample_id")["curated_age_stage"]
    with C.resource_guard("a8_spatial", ram_gb=6.0) as guard, h5py.File(C.ATLAS_V11, "r") as handle:
        obs = handle["obs"]
        sample = C.h5_read_node(obs["sample_id"]).astype(str)
        display = C.h5_read_node(obs["atlas_cell_type_display"]).astype(str)
        level = C.h5_read_node(obs["atlas_annotation_level"]).astype(str)
        libraries = C.h5_read_node(obs["total_counts_unique"]).astype(np.float64)
        stage = pd.Series(sample).map(design).to_numpy()
        var = handle["var"]
        gene_ids = C.h5_read_node(var[var.attrs.get("_index", "_index")]).astype(str)
        symbols = C.h5_read_node(var["gene_symbol"] if "gene_symbol" in var else var["gene_symbols"]).astype(str)

        symbol_table = pd.DataFrame({"gene_id": gene_ids, "symbol": symbols, "column": np.arange(len(gene_ids))})
        unique_symbols = symbol_table.groupby("symbol").filter(lambda g: len(g) == 1)
        shared = unique_symbols[unique_symbols["symbol"].isin(corrected.index)].sort_values("column")
        columns = shared["column"].to_numpy()

        postnatal = np.isin(stage, list(POSTNATAL)) & (level == "L3")
        counts = pd.Series(display[postnatal]).value_counts()
        types = sorted(counts[counts >= MIN_CELLS].index)
        type_index = {t: i for i, t in enumerate(types)}
        codes = np.array([type_index.get(t, -1) if keep else -1 for t, keep in zip(display, postnatal)])
        sums = np.zeros((len(types), len(columns)))
        n_cells = np.zeros(len(types))

        x = handle["X"]
        indptr = x["indptr"]
        n_obs, n_vars = (int(v) for v in x.attrs["shape"])
        for start in range(0, n_obs, CHUNK):
            end = min(start + CHUNK, n_obs)
            chunk_codes = codes[start:end]
            keep = chunk_codes >= 0
            if not keep.any():
                continue
            ptr = np.asarray(indptr[start:end + 1], dtype=np.int64)
            first, last = int(ptr[0]), int(ptr[-1])
            matrix = sparse.csr_matrix(
                (np.asarray(x["data"][first:last], dtype=np.float64),
                 np.asarray(x["indices"][first:last], dtype=np.int32), ptr - first),
                shape=(end - start, n_vars),
            )
            scale = np.divide(1e4, libraries[start:end], out=np.zeros(end - start), where=libraries[start:end] > 0)
            matrix = sparse.diags(scale) @ matrix
            selected = matrix[keep][:, columns]
            indicator = sparse.csr_matrix(
                (np.ones(int(keep.sum())), (chunk_codes[keep], np.arange(int(keep.sum())))),
                shape=(len(types), int(keep.sum())),
            )
            sums += np.asarray((indicator @ selected).todense())
            n_cells += np.bincount(chunk_codes[keep], minlength=len(types))
            print(f"\r  streamed {end:,}/{n_obs:,} cells", end="", flush=True)
        print()

    profiles = pd.DataFrame(sums / n_cells[:, None], index=types, columns=shared["symbol"].to_numpy())
    # Marker genes: highest in the type relative to the next-highest type.
    marker_rows = []
    values = profiles.to_numpy()
    panel_detected = detected.reindex(profiles.columns).fillna(False).to_numpy()
    for i, cell_type in enumerate(types):
        own = values[i]
        others = np.delete(values, i, axis=0)
        second = others.max(axis=0)
        eligible = (own >= 1.0) & (own >= values.max(axis=0)) & panel_detected
        ratio = np.log2((own + 0.1) / (second + 0.1))
        order = np.argsort(-np.where(eligible, ratio, -np.inf))[:MARKERS_PER_TYPE]
        for rank, j in enumerate(order, start=1):
            if eligible[j]:
                marker_rows.append({"cell_type": cell_type, "gene_symbol": profiles.columns[j], "rank": rank,
                                    "cp10k_type": own[j], "log2_ratio_to_next_type": ratio[j],
                                    "detected_in_geomx": True})
    markers = pd.DataFrame(marker_rows)
    marker_counts = markers.groupby("cell_type").size()
    scored_types = [t for t in types if marker_counts.get(t, 0) >= 3]
    genes = list(dict.fromkeys(markers["gene_symbol"]))

    score_rows = []
    log_ratio = np.log2(ratio_to_background.clip(lower=1e-3))
    # Segments differ in overall RNA signal above background (neuronal segments carry more), so each
    # type's marker score is expressed relative to the segment's mean over all detected panel genes.
    segment_level = log_ratio.loc[detected[detected].index].mean(axis=0)
    for cell_type in scored_types:
        own_genes = markers.loc[markers["cell_type"] == cell_type, "gene_symbol"].tolist()
        raw = log_ratio.loc[own_genes].mean(axis=0)
        for aoi, score in raw.items():
            score_rows.append({"aoi": aoi, "cell_type": cell_type, "raw_marker_score": float(score),
                               "marker_score": float(score - segment_level[aoi]), "n_markers": len(own_genes)})
    marker_scores = pd.DataFrame(score_rows).merge(meta, on="aoi")
    reference = profiles[genes]
    scale = reference.max(axis=0).replace(0, np.nan)
    design_matrix = (reference / scale).T.fillna(0).to_numpy()
    observed = corrected.loc[genes].div(scale, axis=0).fillna(0)

    share_rows = []
    for aoi in meta["aoi"]:
        weights, residual = nnls(design_matrix, observed[aoi].to_numpy())
        total = weights.sum()
        shares = weights / total if total > 0 else weights
        fitted = design_matrix @ weights
        y = observed[aoi].to_numpy()
        r2 = 1 - ((y - fitted) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
        record = meta.set_index("aoi").loc[aoi].to_dict()
        for cell_type, share in zip(types, shares):
            share_rows.append({"aoi": aoi, **record, "cell_type": cell_type, "share": float(share),
                               "fit_r2": float(r2)})
    shares = pd.DataFrame(share_rows)

    def bh(pvalues: np.ndarray) -> np.ndarray:
        order = np.argsort(pvalues)
        adjusted = np.empty(len(pvalues))
        running = 1.0
        for position, index in reversed(list(enumerate(order))):
            running = min(running, pvalues[index] * len(pvalues) / (position + 1))
            adjusted[index] = running
        return adjusted

    contrast_rows = []
    for cell_type in types:
        row = {"cell_type": cell_type, "n_markers": int(marker_counts.get(cell_type, 0))}
        share = shares[shares["cell_type"] == cell_type]
        score = marker_scores[marker_scores["cell_type"] == cell_type]
        for (region, condition), sub in share.groupby(["region", "condition"]):
            row[f"mean_share | {region} | {condition}"] = float(sub["share"].mean())
        for (region, condition), sub in score.groupby(["region", "condition"]):
            row[f"median_score | {region} | {condition}"] = float(sub["marker_score"].median())
        for label, frame, column in (("score", score, "marker_score"), ("share", share, "share")):
            ctrl = frame[frame["condition"] == "Control"]
            a = ctrl[ctrl["region"] == "Neuronal segment"][column]
            b = ctrl[ctrl["region"] == "Supporting-cell segment"][column]
            if len(a) and len(b) and (a.nunique() > 1 or b.nunique() > 1):
                row[f"control_{label}_neuronal_minus_supporting"] = float(a.median() - b.median()
                                                                          if label == "score" else a.mean() - b.mean())
                row[f"control_{label}_p"] = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
            else:
                row[f"control_{label}_neuronal_minus_supporting"] = np.nan
                row[f"control_{label}_p"] = np.nan
        contrast_rows.append(row)
    contrast = pd.DataFrame(contrast_rows)
    for label in ("score", "share"):
        p = contrast[f"control_{label}_p"]
        q = np.full(len(p), np.nan)
        valid = p.notna().to_numpy()
        q[valid] = bh(p[valid].to_numpy())
        contrast[f"control_{label}_bh_q"] = q
    contrast = contrast.sort_values("control_score_neuronal_minus_supporting", ascending=False)

    C.write_table(profiles.reset_index().rename(columns={"index": "cell_type"}), out / "reference_profiles.parquet")
    C.write_table(markers, out / "marker_genes.csv")
    C.write_table(marker_scores, out / "marker_scores.csv")
    C.write_table(shares, out / "aoi_shares.csv")
    C.write_table(contrast, out / "region_contrast.csv")

    keep_cols = ["cell_type", "n_markers", "control_score_neuronal_minus_supporting", "control_score_bh_q",
                 "control_share_neuronal_minus_supporting", "control_share_bh_q"]
    scored = contrast.dropna(subset=["control_score_neuronal_minus_supporting"])
    results = {
        "n_segments": int(len(meta)),
        "segments_by_group": meta.groupby(["region", "condition"]).size().rename("n").reset_index().to_dict("records"),
        "n_reference_types": len(types),
        "n_types_scored_3_markers": len(scored_types),
        "n_marker_genes": len(genes),
        "n_panel_genes_detected": int(detected.sum()),
        "n_shared_genes": int(len(columns)),
        "median_fit_r2": float(shares.drop_duplicates("aoi")["fit_r2"].median()),
        "highest_in_neuronal_segments": scored.head(4)[keep_cols].round(4).to_dict("records"),
        "highest_in_supporting_segments": scored.tail(4)[keep_cols].round(4).to_dict("records"),
    }
    C.write_receipt(
        out, "a8_spatial",
        inputs=[GEOMX, DESIGN_46, C.ATLAS_V11],
        outputs=[out / f for f in ("reference_profiles.parquet", "marker_genes.csv", "marker_scores.csv",
                                   "aoi_shares.csv", "region_contrast.csv")],
        parameters={"reference_stages": sorted(POSTNATAL), "min_cells_per_type": MIN_CELLS,
                    "markers_per_type": MARKERS_PER_TYPE, "background": "NegProbe-WTX subtracted, clipped at 0",
                    "method": "non-negative least squares, genes scaled by maximum reference value",
                    "source": "GEO GSE312646 (Yu et al., JCI Insight 11, e203285, 2026, doi:10.1172/jci.insight.203285)"},
        results=results,
        guard_state=guard,
    )
    import json

    print(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
