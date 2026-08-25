"""Download scBaseCount sample-level metadata (all organisms, all feature types).

The Arc bucket is nominally Requester Pays but the JSON API serves these
objects anonymously, so no gcloud SDK or billing project is needed.

Outputs
  data/raw/metadata/<feature_type>/<organism>/sample_metadata.parquet
  data/raw/gcs_manifest.json          object sizes/md5/generation + fetch time
  data/interim/samples_all.parquet    every SRX x feature_type row, all organisms
  data/interim/samples_universe.parquet  one row per SRX (feature types collapsed)
"""

from __future__ import annotations

import time

import pandas as pd

from common import (
    DATA_INTERIM,
    DATA_RAW,
    FEATURE_TYPES,
    GCS_ROOT,
    PRIMARY_FEATURE_TYPE,
    ensure_dirs,
    gcs_download,
    gcs_list,
    log,
    make_session,
    write_json,
)

LIST_COLS = ["tissue", "tissue_ontology_term_id", "disease", "disease_ontology_term_id", "perturbation"]


def normalise_cell(value: object) -> object:
    """scBaseCount stores several fields as arrays; flatten them to '; ' strings."""
    if isinstance(value, (list, tuple)):
        parts = [str(v).strip() for v in value if v is not None and str(v).strip() not in ("", "None", "nan")]
        return "; ".join(dict.fromkeys(parts))
    return value


def main() -> None:
    ensure_dirs()
    session = make_session()

    log(f"Listing gs://.../{GCS_ROOT}/metadata/ ...")
    objects, _ = gcs_list(session, f"{GCS_ROOT}/metadata/")
    sample_objs = [o for o in objects if o["name"].endswith("sample_metadata.parquet")]
    log(f"Found {len(sample_objs)} sample_metadata.parquet objects")

    manifest = []
    frames = []
    for i, obj in enumerate(sample_objs, 1):
        name = obj["name"]
        parts = name.split("/")
        feature_type, organism = parts[-3], parts[-2]
        dest = DATA_RAW / "metadata" / feature_type / organism / "sample_metadata.parquet"

        if dest.exists() and dest.stat().st_size == int(obj["size"]):
            action = "cached"
        else:
            gcs_download(session, name, dest)
            action = "downloaded"
        log(f"  [{i}/{len(sample_objs)}] {action} {feature_type}/{organism} ({int(obj['size']) / 1e6:.2f} MB)")

        manifest.append(
            {
                "object": name,
                "feature_type": feature_type,
                "organism": organism,
                "size_bytes": int(obj["size"]),
                "md5": obj.get("md5Hash"),
                "generation": obj.get("generation"),
                "gcs_updated": obj.get("updated"),
                "local_path": str(dest.relative_to(DATA_RAW.parent.parent)),
                "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
        )

        df = pd.read_parquet(dest)
        df.insert(0, "feature_type", feature_type)
        if "organism" not in df.columns:
            df["organism"] = organism.replace("_", " ")
        df["organism_dir"] = organism
        frames.append(df)

    write_json(DATA_RAW / "gcs_manifest.json", {"bucket_root": GCS_ROOT, "objects": manifest})

    samples_all = pd.concat(frames, ignore_index=True)
    for col in samples_all.columns:
        if samples_all[col].dtype == object:
            samples_all[col] = samples_all[col].map(normalise_cell)
    samples_all.to_parquet(DATA_INTERIM / "samples_all.parquet", index=False)
    log(f"samples_all: {samples_all.shape[0]:,} rows x {samples_all.shape[1]} cols")

    # Collapse feature types: one row per SRX, remembering where each sample exists.
    ranked = samples_all.copy()
    ranked["_pref"] = (ranked["feature_type"] != PRIMARY_FEATURE_TYPE).astype(int)
    ranked["_ft_rank"] = ranked["feature_type"].map({ft: i for i, ft in enumerate(FEATURE_TYPES)}).fillna(99)
    ranked = ranked.sort_values(["srx_accession", "_pref", "_ft_rank"])

    availability = (
        samples_all.groupby("srx_accession")["feature_type"]
        .agg(lambda s: "; ".join(sorted(set(s))))
        .rename("feature_types_available")
    )
    universe = ranked.drop_duplicates("srx_accession", keep="first").drop(columns=["_pref", "_ft_rank"])
    universe = universe.merge(availability, on="srx_accession", how="left")
    universe.to_parquet(DATA_INTERIM / "samples_universe.parquet", index=False)

    log(f"samples_universe: {universe.shape[0]:,} unique SRX across {universe['organism'].nunique()} organisms")
    log("Top organisms by sample count:")
    for organism, n in universe["organism"].value_counts().head(10).items():
        log(f"    {organism:32s} {n:>8,}")
    log(f"Columns: {list(universe.columns)}")


if __name__ == "__main__":
    main()
