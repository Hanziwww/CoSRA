# CoSRA

CoSRA is a reproducible workflow and data contract for the integrated mouse
cochlear single-cell atlas described in:

> *An integrated single-cell transcriptomic atlas of the mouse cochlea across
> studies and life stages*

The v1.1 release contains 321,152 QC-passing cells or nuclei from 46 SRA
experiments in 15 cohorts, represented in a common space of 32,285 Ensembl
genes. The public code repository contains source code, configuration, tests,
the closed cell-type vocabulary, and a low-memory usage example. Atlas H5AD
files, source matrices, trained models, caches, and internal QA plots are not
stored in Git.

## Data record

The accompanying data record provides:

- `cosra_mouse_cochlea_atlas_v1.1.0.h5ad`, with sparse int32 raw counts;
- metadata for 47 selected SRA experiments and 46 atlas samples;
- 15 cohort records and a 68-subcluster expert annotation audit;
- compact marker rankings and figure source data;
- a final scANVI mapping model and checksum manifests.

The data DOI will be added after deposition. The source SRA accessions and
primary-study citations remain part of the data record.

## Count provenance

The atlas uses filtered STARsolo `GeneFull_Ex50pAS` matrices from the
scBaseCount 2026-01-12 release. Source matrices were generated with STAR
2.7.11 against the 10x Genomics `refdata-gex-mm10-2020-A` mouse reference
(GRCm38, GENCODE vM23, Ensembl 98). The version-pinned reproduction
specification uses SRA Toolkit 3.4.1 and STAR 2.7.11b.

## Installation

Python 3.12 is required. The fully pinned environment is recorded in
`requirements-cosra.lock`.

```powershell
uv venv .venv-cosra --python 3.12
uv pip install --python .venv-cosra\Scripts\python.exe -r requirements-cosra.lock
.venv-cosra\Scripts\python.exe -m cosra.cli env smoke
```

The workflow limits heavy jobs to one at a time, at most eight CPU threads,
20 GB RAM, and 20 GB GPU memory. Source H5AD files are opened read-only;
publication-stage operations use backed or chunked access and atomic output
replacement.

## Main interfaces

```powershell
# Source and input audits
.venv-cosra\Scripts\python.exe -m cosra.cli audit sources
.venv-cosra\Scripts\python.exe -m cosra.cli audit inputs --scope all

# Cohort processing and review
.venv-cosra\Scripts\python.exe -m cosra.cli queue build
.venv-cosra\Scripts\python.exe -m cosra.cli queue run --cohort <cohort_id>
.venv-cosra\Scripts\python.exe -m cosra.cli review export --cohort <cohort_id> --stage annotation

# Integrated atlas
.venv-cosra\Scripts\python.exe -m cosra.cli atlas prepare
.venv-cosra\Scripts\python.exe -m cosra.cli atlas run
.venv-cosra\Scripts\python.exe -m cosra.cli atlas validate

# Scientific Data release
.venv-cosra\Scripts\python.exe -m cosra.cli publication build --reviewer-name "Chunjie Tian"
.venv-cosra\Scripts\python.exe -m cosra.cli publication validate
```

Annotation is hierarchical. GPT-generated cluster proposals are restricted to
the active entries in `catalog/cell_types.csv`; the final fine labels are
expert reviewed and retain a separate decision record. Source labels, model
predictions, coarse labels, and final labels remain distinct.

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
.venv-cosra\Scripts\python.exe -m pytest -q
```

## License

Code is distributed under the BSD 3-Clause License. Newly compiled metadata,
annotations, figure source data, and documentation are released separately
under CC BY 4.0. Upstream SRA data retain their original provenance and terms.

## Citation

Use `CITATION.cff` for software citation. Cite the final Data Descriptor and
dataset DOI when they become available.
