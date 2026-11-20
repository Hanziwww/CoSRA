# CoSRA

CoSRA is a reproducible workflow and data contract for the integrated mouse
cochlear single-cell atlas described in:

> *An integrated single-cell and single-nucleus transcriptomic atlas of the
> mouse cochlea across life stages*

Version 1.2.0 combines 321,152 cochlear cells and nuclei from 46 SRA experiments in
15 studies. The count atlas retains the same 32,285 Ensembl genes and sparse
integer counts as v1.1.0. The new viewer-ready H5AD carries log-normalized
expression, the published UMAP coordinates and the final labels.

| Resource | Location |
| --- | --- |
| Dataset v1.2.0 | [Zenodo data record](https://doi.org/10.5281/zenodo.24386191) |
| Software v1.2.0 | [Zenodo software archive](https://doi.org/10.5281/zenodo.24386193) and [tagged source](https://github.com/Hanziwww/CoSRA/releases/tag/v1.2.0) |
| Previous dataset v1.1.0 | [Zenodo data record](https://doi.org/10.5281/zenodo.22109269) |

The data record includes both H5ADs, the per-cell table, sample selection and
quality-control tables, the annotation review, marker statistics, validation
tables, figure source data and a scANVI mapping model. Its file inventory
lists sizes, SHA-256 checksums, formats and licences. The source repository
holds the pipeline, configuration, environment lock, tests, examples, revision
analysis scripts and figure-generation code.

## Count provenance

The atlas uses filtered STARsolo `GeneFull_Ex50pAS` matrices from the
scBaseCount 2026-01-12 release. Source matrices were generated with STAR
2.7.11 against the 10x Genomics `refdata-gex-mm10-2020-A` mouse reference
(GRCm38, GENCODE vM23, Ensembl 98). The version-pinned reproduction
specification uses SRA Toolkit 3.4.1 and STAR 2.7.11b.

## Installation

The analysis environment uses Python 3.12. Keep the environment outside the
checkout so its packages and caches can be maintained independently. Run these
commands from the repository root to set up a new Windows installation.

```powershell
$cosraEnv = Join-Path $env:LOCALAPPDATA 'CoSRA/venvs/v1.2.0'
$python = Join-Path $cosraEnv 'Scripts/python.exe'
uv venv $cosraEnv --python 3.12
uv pip install --python $python --no-deps -r config/environment/requirements-torch-cu128.txt
uv pip install --python $python -r config/environment/requirements-cosra.lock -r requirements.txt
& $python -m cosra.cli --help
```

For an existing installation, set the same two PowerShell variables and use
`& $python` for the commands below. The environment lock and its compilation
input are in `config/environment/`. Metadata retrieval dependencies are in
`requirements.txt`.

The workflow limits heavy jobs to one at a time, at most eight CPU threads,
20 GB RAM, and 20 GB GPU memory. Source H5AD files are opened read-only;
publication-stage operations use backed or chunked access and atomic output
replacement.

## Main interfaces

```powershell
# Restore the original source matrices from the acquisition manifest
& $python scripts/07_download_h5ad.py --aria2 -w 8

# Source and input audits
& $python -m cosra.cli audit sources
& $python -m cosra.cli audit inputs --scope all

# Cohort processing and review
& $python -m cosra.cli queue build
& $python -m cosra.cli queue run --cohort <cohort_id>
& $python -m cosra.cli review export --cohort <cohort_id> --stage annotation

# Integrated atlas
& $python -m cosra.cli atlas prepare
& $python -m cosra.cli atlas run
& $python -m cosra.cli atlas validate

# Original v1.1.0 atlas and publication workflow
& $python -m cosra.cli publication build --reviewer-name "Chunjie Tian"
& $python -m cosra.cli publication validate
```

The v1.2.0 validation analyses and release assembly are in `scripts/revision/`.
Run `python -m cosra.figures --help` for figure-generation options. The build
scripts use project-relative paths to the study inputs and atlas products.

Codex proposed candidate subtype labels from the controlled vocabulary. The
authors reviewed those proposals against markers, sample composition and
biological context. The annotation table records the human decisions. The final
hierarchy has 7 lineages, 15 classes and 32 cell types, with 9 class-level
fallbacks represented among the 41 display labels.

## Low-memory access

```python
import anndata as ad

adata = ad.read_h5ad("cosra_mouse_cochlea_atlas_v1.1.0.h5ad", backed="r")
subset = adata[adata.obs["atlas_cell_type_display"] == "Inner hair cell", :100]
small = subset.to_memory()
adata.file.close()
```

Filter cells and genes before calling `to_memory()`. Do not materialize the
complete expression matrix. For descriptive composition summaries, first
subset cells with `atlas_abundance_eligible == True`.

## Tests

```powershell
& $python -m pytest -q
```

## License

Code is distributed under the BSD 3-Clause License. Newly compiled metadata,
annotations, figure source data, and documentation are released separately
under CC BY 4.0. Upstream SRA data retain their original provenance and terms.

## Citation

Use `CITATION.cff` for the [software archive](https://doi.org/10.5281/zenodo.24386193).
Cite the [versioned data record](https://doi.org/10.5281/zenodo.24386191) when using the atlas.
