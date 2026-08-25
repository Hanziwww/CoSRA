"""Environment smoke tests that stop analysis before incompatible packages touch real data."""

from __future__ import annotations

import importlib
import importlib.metadata
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import CosraConfig
from .utils import utc_now, write_json_atomic


PACKAGES = [
    "anndata",
    "scanpy",
    "scvi-tools",
    "torch",
    "pydeseq2",
    "scib-metrics",
    "harmonypy",
    "scrublet",
    "pyucell",
    "igraph",
    "leidenalg",
    "matplotlib",
]


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_environment_smoke(config: CosraConfig) -> dict[str, Any]:
    tests: dict[str, dict[str, Any]] = {}

    def run(name: str, function: Callable[[], dict[str, Any] | None]) -> None:
        try:
            details = function() or {}
            tests[name] = {"status": "passed", **details}
        except Exception as exc:
            tests[name] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    def h5ad_roundtrip() -> dict[str, Any]:
        import anndata as ad
        from scipy import sparse

        matrix = sparse.csr_matrix(np.asarray([[1, 0, 2], [0, 3, 0]], dtype=np.int32))
        adata = ad.AnnData(X=matrix)
        with tempfile.TemporaryDirectory(dir=config.paths.output_dir) as directory:
            path = Path(directory) / "smoke.h5ad"
            adata.write_h5ad(path, compression="gzip", compression_opts=4)
            reopened = ad.read_h5ad(path, backed="r")
            try:
                if reopened.shape != (2, 3):
                    raise AssertionError("round-trip shape mismatch")
            finally:
                reopened.file.close()
        return {"shape": [2, 3]}

    def leiden_smoke() -> dict[str, Any]:
        import anndata as ad
        import scanpy as sc

        rng = np.random.default_rng(0)
        adata = ad.AnnData(X=rng.normal(size=(120, 10)).astype(np.float32))
        sc.pp.neighbors(adata, n_neighbors=10, random_state=0)
        sc.tl.leiden(
            adata,
            resolution=0.5,
            random_state=0,
            key_added="cluster",
            flavor="igraph",
            n_iterations=2,
            directed=False,
        )
        return {"n_clusters": int(adata.obs["cluster"].nunique())}

    def torch_gpu_smoke() -> dict[str, Any]:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        torch.set_float32_matmul_precision("high")
        device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)
        fraction = min(1.0, config.resources.max_gpu_gb * 1_000_000_000 / props.total_memory)
        torch.cuda.set_per_process_memory_fraction(fraction, device=device)
        left = torch.ones((256, 256), device="cuda")
        right = left @ left
        if float(right[0, 0].item()) != 256.0:
            raise AssertionError("CUDA matrix multiplication failed")
        return {
            "device": props.name,
            "capability": list(torch.cuda.get_device_capability(device)),
            "torch_cuda": torch.version.cuda,
            "memory_fraction": fraction,
        }

    def scvi_smoke() -> dict[str, Any]:
        import anndata as ad
        import pandas as pd
        import scvi
        import torch
        from scipy import sparse

        rng = np.random.default_rng(0)
        counts = rng.poisson(1.0, size=(160, 80)).astype(np.int32)
        obs = pd.DataFrame({"sample_id": ["a"] * 80 + ["b"] * 80})
        adata = ad.AnnData(X=sparse.csr_matrix(counts), obs=obs)
        torch.set_float32_matmul_precision("high")
        scvi.settings.seed = 0
        scvi.model.SCVI.setup_anndata(adata, batch_key="sample_id")
        model = scvi.model.SCVI(adata, n_latent=4, n_hidden=16, n_layers=1)
        model.train(max_epochs=2, train_size=0.8, batch_size=64, accelerator="gpu", devices=1, enable_progress_bar=False)
        latent = model.get_latent_representation()
        if latent.shape != (160, 4):
            raise AssertionError(f"unexpected scVI latent shape: {latent.shape}")
        return {"latent_shape": list(latent.shape)}

    def pydeseq2_smoke() -> dict[str, Any]:
        import pandas as pd
        from pydeseq2.dds import DeseqDataSet
        from pydeseq2.ds import DeseqStats

        rng = np.random.default_rng(0)
        counts = pd.DataFrame(
            rng.poisson(30, size=(8, 30)),
            index=[f"s{i // 2}|{'target' if i % 2 == 0 else 'comparator'}" for i in range(8)],
            columns=[f"g{i}" for i in range(30)],
        )
        metadata = pd.DataFrame(
            {"sample_id": [f"s{i // 2}" for i in range(8)], "group": ["target" if i % 2 == 0 else "comparator" for i in range(8)]},
            index=counts.index,
        )
        try:
            dds = DeseqDataSet(counts=counts, metadata=metadata, design="~ sample_id + group", refit_cooks=True, n_cpus=1)
        except TypeError:
            dds = DeseqDataSet(counts=counts, metadata=metadata, design_factors=["sample_id", "group"], refit_cooks=True, n_cpus=1)
        dds.deseq2()
        model = DeseqStats(dds, contrast=["group", "target", "comparator"], n_cpus=1)
        model.summary()
        return {"n_genes": int(len(model.results_df))}

    config.paths.output_dir.mkdir(parents=True, exist_ok=True)
    run("h5ad_roundtrip", h5ad_roundtrip)
    run("leiden", leiden_smoke)
    run("torch_gpu", torch_gpu_smoke)
    run("scvi_gpu", scvi_smoke)
    run("pydeseq2", pydeseq2_smoke)
    report = {
        "schema_version": 1,
        "created_at": utc_now(),
        "config_hash": config.digest,
        "packages": {package: _version(package) for package in PACKAGES},
        "tests": tests,
        "passed": all(result["status"] == "passed" for result in tests.values()),
    }
    write_json_atomic(config.paths.output_dir / "environment_smoke.json", report)
    return report
