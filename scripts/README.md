# Script map

日常使用优先调用 `.venv-cosra\Scripts\cosra.exe` 或 `python -m cosra.cli`。本目录保留的是可复现的一次性入口，按职责分为三组。

## 来源和元数据重建

- `01_fetch_scbasecount_metadata.py` 至 `10_build_sample_master.py`：从 scBaseCount 元数据到 141 行样本主表和 obs 审计。
- `common.py`、`matching.py`：上述脚本共享函数。
- 这些脚本不是读取正式 atlas 的前置步骤；只有重新审计来源时才运行。

## Atlas 注释与审阅

- `annotate_atlas_clusters_once.py`：atlas 粗簇一次性注释。
- `build_atlas_fine_subclusters.py`、`rank_atlas_fine_subcluster_markers.py`、`apply_atlas_fine_annotation.py`：细类型分层注释链。
- `rank_atlas_sibling_markers.py`：粗簇 sibling marker 补充证据。
- `build_integration_draft.py`、`build_clustering_draft.py`、`build_annotation_draft.py`：审阅 decision 草稿生成器。

## 验证与图形维护

- `validate_cohort_output.py`、`validate_release.py`：队列和发布验证。
- `refresh_qc_figures.py`：仅重建 QC 图。
- `compose_publication_figures.py`：只读取已保存的 PNG panel，以 600 dpi 拼成四张投稿大图；近方形图使用紧凑网格，超宽 UMAP/marker 图使用自适应整行或加宽布局，不打开 H5AD。

已删除不再被任何流程引用的 `_probe*.py` 探索脚本；相应结论已经固化在正式审计结果中。
