"""Read-only metadata reconnaissance for the human developmental ear audit."""
from pathlib import Path
import json
import re
import sys
import hashlib
import base64
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if "--verify-remote" in sys.argv:
    from concurrent.futures import ThreadPoolExecutor
    from urllib.parse import quote
    from urllib.request import urlopen
    manifest = json.loads((ROOT / "data/raw/gcs_manifest.json").read_text(encoding="utf-8"))
    objects = [obj for obj in manifest["objects"] if obj["organism"] == "Homo_sapiens"]
    def verify(obj):
        url = "https://storage.googleapis.com/storage/v1/b/arc-institute-virtual-cell-atlas/o/" + quote(obj["object"], safe="")
        with urlopen(url + "?fields=name,size,md5Hash,generation,updated", timeout=20) as response:
            live = json.load(response)
        content = (ROOT / obj["local_path"]).read_bytes()
        local_md5 = base64.b64encode(hashlib.md5(content).digest()).decode("ascii")
        return {"feature": obj["feature_type"], "matches_snapshot": live["md5Hash"] == obj["md5"] == local_md5 and live["generation"] == obj["generation"], "local_sha256": hashlib.sha256(content).hexdigest(), "live": live}
    with ThreadPoolExecutor(max_workers=5) as pool:
        checks = list(pool.map(verify, objects))
    print(json.dumps(checks))
    sys.exit(0 if all(check["matches_snapshot"] for check in checks) else 1)

PATTERN = re.compile(
    r"cochle|inner[ -]ear|otic placod|otic vesicl|otic capsule|otocyst|"
    r"organ of corti|spiral gangli|stria vasc|utricl|saccul|vestibul|"
    r"UBERON:0001844|UBERON:0001862", re.I
)

def emit(label, value):
    records.append({"label": label, "value": value})
    print(json.dumps({"label": label, "value": value}, ensure_ascii=True))

records = []
master = pd.read_csv(ROOT / "data/processed/sample_master/inner_ear_sample_master.csv", keep_default_na=False)
universe = pd.read_parquet(ROOT / "data/interim/samples_universe.parquet")
human = universe.loc[universe.organism.eq("Homo sapiens")].copy()
text_columns = ["tissue", "tissue_ontology_term_id", "disease", "perturbation", "cell_line", "czi_collection_name", "single_disease_confidence_reasoning"]
hit = human[text_columns].fillna("").astype(str).agg(" | ".join, axis=1).str.contains(PATTERN)
hits = human.loc[hit].copy()
extra = hits.loc[~hits.srx_accession.isin(master.srx_accession)]
emit("universe_counts", {"all": len(universe), "human": len(human), "human_unique": human.srx_accession.nunique(), "broad_human_ear_hits": len(hits), "master_human": int(master.organism.eq("Homo sapiens").sum()), "extra_hits": len(extra)})
emit("extra_hits", extra[["srx_accession", "tissue", "disease", "perturbation", "cell_line", "czi_collection_name"]].to_dict("records"))
extra_pattern = re.compile(r"\bear\b|\botic\b|\bCorti\b|hair cell|haircell|endolymph|perilymph|Reissner|spiral limbus", re.I)
extra_mask = human[text_columns].fillna("").astype(str).agg(" | ".join, axis=1).str.contains(extra_pattern)
extra_sensitivity = human.loc[extra_mask & ~human.srx_accession.isin(master.srx_accession) & ~hit]
emit("additional_sensitivity_hits", extra_sensitivity[["srx_accession", "tissue", "disease", "perturbation", "cell_line"]].to_dict("records"))
emit("master_not_caught_by_broad_text", master.loc[master.organism.eq("Homo sapiens") & ~master.srx_accession.isin(hits.srx_accession), ["srx_accession", "tissue", "study_title", "sample_kind"]].to_dict("records"))
emit("feature_sets", [])
feature_ids = {}
for path in sorted((ROOT / "data/raw/metadata").glob("*/Homo_sapiens/sample_metadata.parquet")):
    frame = pd.read_parquet(path)
    ids = set(frame.srx_accession)
    feature_ids[path.parent.parent.name] = ids
    emit("feature_type", {"feature": path.parent.parent.name, "rows": len(frame), "unique": len(ids), "human_master_missing": sorted(set(master.loc[master.organism.eq("Homo sapiens"), "srx_accession"]) - ids)})
    raw_hits = frame[text_columns].fillna("").astype(str).agg(" | ".join, axis=1).str.contains(PATTERN)
    emit("feature_extra_candidates", {"feature": path.parent.parent.name, "beyond_universe_hits": sorted(set(frame.loc[raw_hits, "srx_accession"]) - set(hits.srx_accession))})
emit("feature_union", len(set.union(*feature_ids.values())))
emit("feature_intersection", len(set.intersection(*feature_ids.values())))
sx = pd.read_parquet(ROOT / "data/interim/sra_srx_level.parquet")
emit("sra_crosscheck_extra_human", sx.loc[sx.organism.eq("Homo sapiens") & ~sx.srx_accession.isin(master.srx_accession), ["srx_accession", "study_accession", "study_title", "experiment_title", "sample_name", "text_match_tier"]].to_dict("records"))
selected = master.loc[master.organism.eq("Homo sapiens")]
emit("human_by_study", selected.groupby(["study_accession", "gse_accession", "study_title"], sort=True).agg(srx=("srx_accession", "nunique"), biosamples=("biosample", "nunique"), obs=("obs_count", "sum"), sra_runs=("n_runs", "sum")).reset_index().to_dict("records"))
emit("fetal_master", selected.loc[selected.study_accession.eq("SRP398271"), ["srx_accession", "gsm_accession", "biosample", "sra_run_accessions", "geo_sample_title", "attr_tissue", "local_h5ad_relative_path", "local_h5ad_n_obs", "local_h5ad_cell_type_nonmissing_cells", "local_h5ad_cell_type_top_values", "h5ad_primary_https_url"]].to_dict("records"))

if "--save-evidence" in sys.argv:
    import h5py
    from datetime import datetime
    fetal = selected.loc[selected.study_accession.eq("SRP398271")]
    adult = selected.loc[selected.study_accession.eq("SRP385689")]
    model = selected.loc[~selected.study_accession.isin(["SRP398271", "SRP385689"])]
    assert set(fetal.srx_accession) == {"SRX17642193", "SRX17642194"}
    assert len(selected) == selected.srx_accession.nunique() == len(fetal) + len(adult) + len(model)
    assert set(human.srx_accession) == set.union(*feature_ids.values())
    h5ad_checks = []
    for row in fetal.to_dict("records"):
        with h5py.File(ROOT / row["local_h5ad_relative_path"], "r") as handle:
            obs = handle["obs"]
            n_obs = len(obs[obs.attrs["_index"]])
            srx_categories = obs["SRX_accession"]["categories"].asstr()[:].tolist()
            srx_codes = obs["SRX_accession"]["codes"][:]
            assert srx_categories == [row["srx_accession"]]
            assert (srx_codes == 0).all() and len(srx_codes) == n_obs
            assert n_obs == row["obs_count"] == row["local_h5ad_n_obs"]
            h5ad_checks.append({"srx_accession": row["srx_accession"], "n_obs": n_obs, "all_obs_srx_match": True, "expression_matrix_or_layers_read": False})
    emit("fetal_h5ad_checks", h5ad_checks)
    source_hashes = {}
    for relative in ["data/processed/sample_master/inner_ear_sample_master.csv", "data/interim/samples_universe.parquet", "data/raw/gcs_manifest.json"]:
        source_hashes[relative] = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
    classification = []
    for row in selected.to_dict("records"):
        category = "fetal_whole_inner_ear" if row["study_accession"] == "SRP398271" else "adult_utricle" if row["study_accession"] == "SRP385689" else "in_vitro_otic_differentiation_series"
        classification.append({key: row[key] for key in ["srx_accession", "gsm_accession", "gse_accession", "biosample", "sra_run_accessions", "geo_sample_title", "geo_source_name", "attr_tissue", "attr_cell_line", "sample_kind", "obs_count"]} | {"audit_category": category, "included_strict_isolated_developmental_cochlea": False, "included_fetal_whole_inner_ear": category == "fetal_whole_inner_ear", "primary_tissue_misclassification": row["sample_kind"] == "primary_tissue" and category == "in_vitro_otic_differentiation_series"})
    summary = {"human_universe_srx": len(human), "human_curated_srx": len(selected), "strict_isolated_developmental_cochlea_confirmed_srx": 0, "fetal_whole_inner_ear_srx": len(fetal), "fetal_whole_inner_ear_biosamples": fetal.biosample.nunique(), "fetal_whole_inner_ear_gsm": fetal.gsm_accession.nunique(), "fetal_whole_inner_ear_runs": len(set(";".join(fetal.sra_run_accessions).split(";"))), "fetal_nuclei": int(fetal.obs_count.sum()), "adult_utricle_srx": len(adult), "in_vitro_series_srx": len(model), "in_vitro_series_obs": int(model.obs_count.sum()), "primary_tissue_misclassified_srx": sum(row["primary_tissue_misclassification"] for row in classification)}
    emit("audit_summary", summary)
    evidence = {"audited_at": datetime.now().astimezone().isoformat(), "release": "2026-01-12", "scope": "scBaseCount human metadata across all five feature types, curated master, source GEO records, fetal H5AD obs only", "summary": summary, "source_sha256": source_hashes, "classifications": classification, "observations": records}
    # pandas nulls inside nested reconnaissance records are serialized as JSON null.
    def clean(value):
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, float) and pd.isna(value):
            return None
        return value
    destination = ROOT / "docs/reports/human_developmental_cochlea_audit_2026-08-27.evidence.json"
    destination.write_text(json.dumps(clean(evidence), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    reloaded = json.loads(destination.read_text(encoding="utf-8"))
    assert reloaded["summary"] == summary and len(reloaded["classifications"]) == len(selected)
    print(json.dumps({"evidence_written": str(destination), "verified": True}))
