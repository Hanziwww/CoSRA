# Scripts

Use `python -m cosra.cli --help` for the current pipeline. Run numbered scripts from the repository root to rebuild the source inventory.

| Task | Entry point |
| --- | --- |
| Rebuild source metadata and the search | `01_fetch_scbasecount_metadata.py`, `02_build_term_set.py`, `03_filter_inner_ear.py`, `04_sra_crosscheck.py`, `05_enrich_study.py`, `06_build_report.py`, in order |
| Restore the original matrices | `07_download_h5ad.py --aria2 -w 8`; defaults to the 141 primary matrices in `data/h5ad/`. The built-in downloader accepts `-w 8` without aria2. |
| Rebuild the sample master | `08_enrich_sample_attributes.py`, `09_profile_h5ad_obs.py`, `10_build_sample_master.py`, in order |
| Review atlas annotations | `annotate_atlas_clusters_once.py` for coarse labels. Use `build_atlas_fine_subclusters.py`, `rank_atlas_fine_subcluster_markers.py` and `apply_atlas_fine_annotation.py` for the fine-label workflow. `rank_atlas_sibling_markers.py` supplies sibling-cluster evidence. |
| Prepare review decisions | `build_integration_draft.py`, `build_clustering_draft.py`, `build_annotation_draft.py` |
| Verify results | `validate_cohort_output.py` and `validate_release.py` |
| Rebuild figures | `refresh_qc_figures.py` for QC panels. `compose_publication_figures.py` assembles the four manuscript figures from saved PNGs. |
| Inspect supporting local work | `audit_human_developmental_ear.py` for the fetal-tissue source audit. `build_catalog_workbook.mjs` uses the JavaScript `@oai/artifact-tool` package to export the catalog into `outputs/workbooks/`. |

`common.py` and `matching.py` contain shared metadata and matching functions. The optional metadata dependencies are listed in `requirements.txt`. Report generators write to `docs/reports/`.
