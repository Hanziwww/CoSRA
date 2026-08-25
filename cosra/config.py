"""Validated configuration loading and deterministic configuration hashes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


ROOT = Path(__file__).resolve().parents[1]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathConfig(StrictModel):
    sample_master: Path
    source_decisions: Path
    obs_profile: Path
    h5ad_dir: Path
    catalog_dir: Path
    output_dir: Path
    queue_db: Path


class SourceScope(StrictModel):
    included_species: str
    included_regions: tuple[str, ...]
    included_material: str
    queue_fields: tuple[str, ...]


class QCConfig(StrictModel):
    min_genes: int = Field(ge=0)
    min_unique_umi: int = Field(ge=0)
    mad_multiplier_low: float = Field(gt=0)
    mad_multiplier_high: float = Field(gt=0)
    min_sample_cells: int = Field(ge=1)
    min_sample_retention: float = Field(gt=0, le=1)
    doublet_rate_per_1000: float = Field(gt=0)
    doublet_rate_min: float = Field(gt=0, lt=1)
    doublet_rate_max: float = Field(gt=0, lt=1)
    chunk_cells: int = Field(ge=128)


class PreprocessConfig(StrictModel):
    target_sum: float = Field(gt=0)
    hvg_count: int = Field(ge=100)
    lineage_hvg_count: int = Field(ge=100)
    n_pcs: int = Field(ge=2)
    graph_pcs: int = Field(ge=2)

    @model_validator(mode="after")
    def validate_pcs(self) -> "PreprocessConfig":
        if self.graph_pcs > self.n_pcs:
            raise ValueError("graph_pcs must not exceed n_pcs")
        return self


class IntegrationConfig(StrictModel):
    scvi_latent: int
    scvi_hidden: int
    scvi_layers: int
    scvi_batch_size: int
    scvi_train_fraction: float
    batch_composite_min_gain: float
    biology_retention_min: float
    lineage_drop_max: float
    second_seed_cluster_ari_min: float


class ClusteringConfig(StrictModel):
    coarse_resolutions: tuple[float, ...]
    lineage_resolutions: tuple[float, ...]
    seeds: tuple[int, ...]
    median_seed_ari_min: float
    cluster_jaccard_min: float
    umap_min_dist: float
    umap_spread: float


class MarkerConfig(StrictModel):
    log2fc_min: float
    detection_min: float
    detection_difference_min: float
    auc_min: float
    rare_detection_min: float
    pseudobulk_min_samples: int
    pseudobulk_min_cells_per_side: int


class RepairConfig(StrictModel):
    """Lightweight cohort-level Leiden and marker-export settings."""

    pilot_cohorts: tuple[str, ...]
    leiden_resolution: float = Field(gt=0)
    leiden_random_state: int
    leiden_n_iterations: int = Field(ge=1)
    marker_method: str
    marker_n_genes: int = Field(ge=10)
    target_sum: float = Field(gt=0)
    min_cluster_cells: int = Field(ge=1)
    max_ram_gb: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_repair_thresholds(self) -> "RepairConfig":
        if not self.pilot_cohorts:
            raise ValueError("repair pilot_cohorts must not be empty")
        if self.marker_method != "t-test":
            raise ValueError("CoSRA lightweight repair fixes marker_method to t-test")
        return self


class AtlasConfig(StrictModel):
    """Global mouse cochlea atlas integration and annotation settings."""

    version: str
    hvg_count: int = Field(ge=1000)
    mandatory_hvgs_per_cohort: int = Field(ge=1)
    target_sum: float = Field(gt=0)
    pca_components: int = Field(ge=2)
    pca_fit_cells: int = Field(ge=1000)
    latent_dimensions: int = Field(ge=2)
    hidden_units: int = Field(ge=16)
    hidden_layers: int = Field(ge=1)
    dropout_rate: float = Field(ge=0, lt=1)
    batch_size: int = Field(ge=32)
    fallback_batch_size: int = Field(ge=32)
    train_fraction: float = Field(gt=0, lt=1)
    scvi_max_epochs: int = Field(ge=1)
    scvi_early_stopping_patience: int = Field(ge=1)
    scanvi_max_epochs: int = Field(ge=1)
    samples_per_label: int = Field(ge=1)
    validation_folds: int = Field(ge=2)
    neighbors: int = Field(ge=5)
    leiden_resolutions: tuple[float, ...]
    leiden_seeds: tuple[int, ...]
    leiden_ari_min: float = Field(ge=0, le=1)
    seed_prediction_agreement_min: float = Field(ge=0, le=1)
    neighbor_jaccard_min: float = Field(ge=0, le=1)
    batch_composite_min_gain: float
    biology_retention_min: float = Field(gt=0, le=1)
    biological_covariate_retention_min: float = Field(gt=0, le=1)
    lineage_drop_max: float = Field(ge=0, le=1)
    cv_macro_f1_min: float = Field(ge=0, le=1)
    cv_balanced_accuracy_min: float = Field(ge=0, le=1)
    cv_class_recall_min: float = Field(ge=0, le=1)
    cv_recall_min_cells: int = Field(ge=1)
    cv_ece_max: float = Field(ge=0, le=1)
    prediction_probability_min: float = Field(ge=0, le=1)
    prediction_margin_min: float = Field(ge=0, le=1)
    conflict_current_purity_min: float = Field(ge=0, le=1)
    conflict_prediction_fraction_min: float = Field(ge=0, le=1)
    marker_cells_per_cluster: int = Field(ge=100)
    marker_n_genes: int = Field(ge=10)
    marker_method: str
    umap_min_dist: float = Field(gt=0)
    umap_spread: float = Field(gt=0)
    seeds: tuple[int, ...]

    @model_validator(mode="after")
    def validate_atlas(self) -> "AtlasConfig":
        if self.fallback_batch_size > self.batch_size:
            raise ValueError("atlas fallback_batch_size must not exceed batch_size")
        if len(self.seeds) != 2 or len(set(self.seeds)) != 2:
            raise ValueError("atlas requires exactly two distinct final seeds")
        if not self.leiden_resolutions or not self.leiden_seeds:
            raise ValueError("atlas Leiden resolutions and seeds must not be empty")
        if self.marker_method != "t-test":
            raise ValueError("atlas marker_method is fixed to t-test")
        return self


class ResourceConfig(StrictModel):
    max_cpu_threads: int
    max_ram_gb: float
    max_gpu_gb: float
    persistent_warning_gb: float
    persistent_hard_stop_gb: float
    minimum_free_disk_gb: float
    max_retries: int

    @model_validator(mode="after")
    def validate_storage_limits(self) -> "ResourceConfig":
        if self.persistent_warning_gb >= self.persistent_hard_stop_gb:
            raise ValueError("persistent_warning_gb must be below hard stop")
        return self


class OutputConfig(StrictModel):
    compression: str
    compression_level: int
    figure_dpi: int
    png_compress_level: int
    figure_min_width_in: float
    figure_max_width_in: float


class CosraConfig(StrictModel):
    schema_version: int
    project_name: str
    random_seed: int
    paths: PathConfig
    source_scope: SourceScope
    qc: QCConfig
    preprocessing: PreprocessConfig
    integration: IntegrationConfig
    clustering: ClusteringConfig
    markers: MarkerConfig
    repair: RepairConfig
    atlas: AtlasConfig
    resources: ResourceConfig
    output: OutputConfig

    def canonical_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @property
    def digest(self) -> str:
        payload = json.dumps(
            self.canonical_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def _resolve_path(value: str | Path, root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path).resolve()


def load_config(path: Path | str = ROOT / "config" / "cosra.yaml") -> CosraConfig:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"configuration must be a mapping: {path}")
    project_root = path.parent.parent if path.parent.name == "config" else ROOT
    raw_paths = raw.get("paths", {})
    raw["paths"] = {
        key: _resolve_path(value, project_root) for key, value in raw_paths.items()
    }
    return CosraConfig.model_validate(raw)
