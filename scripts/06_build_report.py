"""Assemble the final pre-download deliverables.

Only samples that survived the manual review are included; the rejected Tier B
rows live on solely as verdicts in config/review_decisions.csv.

Outputs
  data/processed/inner_ear_samples.csv     the confirmed sample sheet
  data/processed/inner_ear_samples.xlsx    samples + rollups + term set + provenance
  data/processed/download_manifest.csv     one row per h5ad object to fetch
  reports/summary.md                       the written round-up
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from common import (
    BUCKET,
    CONFIG_DIR,
    DATA_INTERIM,
    DATA_PROCESSED,
    DATA_RAW,
    FEATURE_TYPES,
    PRIMARY_FEATURE_TYPE,
    RELEASE,
    REPORTS_DIR,
    REVIEW_DECISIONS,
    ensure_dirs,
    log,
    read_json,
    require,
)
from matching import PLACEHOLDER

SAMPLE_COLUMNS = [
    "srx_accession", "organism", "evidence_tier", "review_decision", "mapped_region", "all_regions",
    "sample_kind", "tissue", "tissue_ontology_term_id", "disease", "disease_ontology_term_id",
    "single_disease_confidence", "perturbation", "cell_line", "obs_count", "tech_10x", "cell_prep",
    "antibody_derived_tag", "feature_types_available", "czi_collection_name",
    "study_accession", "study_title", "gse_accession", "gse_title", "bioproject", "biosample", "gsm_accession",
    "release_date", "n_runs", "spots", "instrument",
    "h5ad_primary_gs_uri", "h5ad_primary_https_url", "h5ad_primary_mb", "h5ad_all_feature_types_mb",
    "entrez_id", "match_fields", "match_rules", "match_evidence", "review_reason", "review_note",
    "context_veto", "source",
]

REGION_LABELS_ZH = {
    "cochlea": "耳蜗（整体/管/基底膜等）",
    "organ_of_Corti": "Corti 器 / 螺旋器",
    "spiral_ganglion": "螺旋神经节",
    "stria_vascularis": "血管纹 / 侧壁",
    "vestibular": "前庭（椭圆囊/球囊/半规管/壶腹嵴）",
    "inner_ear_unspecified": "内耳（未细分，含内耳类器官）",
    "otic_development": "耳发育（otic placode/vesicle）",
    "inner_ear_cell_line": "内耳细胞系",
    "hearing_disease": "听力疾病线索",
    "ambiguous": "歧义待审",
}


def https_url(gs_uri: str) -> str:
    obj = gs_uri.replace(f"gs://{BUCKET}/", "")
    return f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o/{obj.replace('/', '%2F')}?alt=media"


def informative_values(series: pd.Series) -> pd.Series:
    """Drop SRAgent's placeholder values so a distribution says something."""
    values = series.fillna("").astype(str).str.strip()
    return values[(values != "") & ~values.str.match(PLACEHOLDER)]


def build_samples() -> pd.DataFrame:
    candidates = pd.read_parquet(require(DATA_INTERIM / "candidates.parquet", "scripts/03_filter_inner_ear.py"))
    candidates["source"] = "scbasecount_label_match"

    recovered_path = DATA_INTERIM / "recovered_from_sra.csv"
    if recovered_path.exists():
        raw = pd.read_csv(recovered_path, low_memory=False)
        if not raw.empty:
            # The recovery table carries both the SRA view and the scBaseCount view
            # of each sample; keep the scBaseCount side so the columns line up.
            recovered = pd.DataFrame(
                {
                    "srx_accession": raw["srx_accession"],
                    "organism": raw["scbasecount_organism"],
                    "tissue": raw["scbasecount_tissue"],
                    "tissue_ontology_term_id": raw.get("tissue_ontology_term_id"),
                    "disease": raw.get("disease"),
                    "perturbation": raw.get("perturbation"),
                    "cell_line": raw.get("cell_line"),
                    "obs_count": raw.get("obs_count"),
                    "feature_types_available": raw.get("feature_types_available"),
                    "match_tier": "B",
                    "review_decision": raw.get("review_decision"),
                    "review_reason": raw.get("review_reason"),
                    "review_note": raw.get("review_note"),
                    "mapped_region": raw.get("text_mapped_region", ""),
                    "all_regions": raw.get("text_mapped_region", ""),
                    "sample_kind": "explant_culture",
                    "match_fields": "sra_experiment_and_study_title",
                    "match_rules": "sra_text_search",
                    "match_evidence": raw.get("text_match_evidence", ""),
                    "context_veto": "",
                    "source": "sra_crosscheck_recovery",
                }
            )
            candidates = pd.concat([candidates, recovered], ignore_index=True)

    # Recovered rows arrive with only the fields the cross-check carried, so top
    # up everything else from the atlas snapshot.
    universe = pd.read_parquet(require(DATA_INTERIM / "samples_universe.parquet",
                                       "scripts/01_fetch_scbasecount_metadata.py"))
    backfill = ["tech_10x", "cell_prep", "lib_prep", "entrez_id", "antibody_derived_tag", "czi_collection_name",
                "czi_collection_id", "single_disease_confidence", "disease_ontology_term_id", "organism_dir",
                "feature_types_available", "file_path"]
    reference = universe.set_index("srx_accession")
    for col in backfill:
        if col not in reference.columns:
            continue
        fill = candidates["srx_accession"].map(reference[col])
        candidates[col] = candidates[col].fillna(fill) if col in candidates.columns else fill

    enrichment = pd.read_parquet(require(DATA_INTERIM / "study_enrichment.parquet", "scripts/05_enrich_study.py"))
    enrich_cols = ["srx_accession", "study_accession", "study_title", "gse_accession", "gse_title", "bioproject",
                   "biosample", "gsm_accession", "release_date", "n_runs", "spots", "instrument"]
    samples = candidates.merge(
        enrichment[[c for c in enrich_cols if c in enrichment.columns]].drop_duplicates("srx_accession"),
        on="srx_accession",
        how="left",
        suffixes=("", "_enriched"),
    )

    objects = pd.read_parquet(require(DATA_INTERIM / "h5ad_objects.parquet", "scripts/05_enrich_study.py"))
    primary = objects[objects["feature_type"] == PRIMARY_FEATURE_TYPE][["srx_accession", "gs_uri", "size_bytes"]]
    primary = primary.rename(columns={"gs_uri": "h5ad_primary_gs_uri", "size_bytes": "h5ad_primary_bytes"})
    totals = objects.groupby("srx_accession")["size_bytes"].sum().rename("h5ad_all_bytes").reset_index()
    samples = samples.merge(primary, on="srx_accession", how="left").merge(totals, on="srx_accession", how="left")
    samples["h5ad_primary_https_url"] = samples["h5ad_primary_gs_uri"].map(
        lambda u: https_url(u) if isinstance(u, str) else None
    )
    samples["h5ad_primary_mb"] = (samples["h5ad_primary_bytes"] / 1e6).round(1)
    samples["h5ad_all_feature_types_mb"] = (samples["h5ad_all_bytes"] / 1e6).round(1)

    samples = samples.rename(columns={"match_tier": "evidence_tier"})
    for col in SAMPLE_COLUMNS:
        if col not in samples.columns:
            samples[col] = None
    samples["_t"] = samples["evidence_tier"].map({"A": 0, "B": 1}).fillna(9)
    samples = samples.sort_values(["_t", "mapped_region", "obs_count"], ascending=[True, True, False])
    return samples[SAMPLE_COLUMNS].reset_index(drop=True)


def build_rollups(samples: pd.DataFrame) -> dict[str, pd.DataFrame]:
    with_cells = samples.assign(cells=samples["obs_count"].fillna(0))

    by_region = (
        with_cells.groupby(["mapped_region", "organism"], dropna=False)
        .agg(n_samples=("srx_accession", "nunique"), cells=("cells", "sum"))
        .reset_index()
        .sort_values("n_samples", ascending=False)
    )
    by_region["region_zh"] = by_region["mapped_region"].map(REGION_LABELS_ZH).fillna(by_region["mapped_region"])

    by_study = (
        with_cells.groupby(["study_accession", "gse_accession", "study_title"], dropna=False)
        .agg(
            organism=("organism", lambda s: "; ".join(sorted(set(s.dropna())))),
            n_samples=("srx_accession", "nunique"),
            cells=("cells", "sum"),
            regions=("mapped_region", lambda s: "; ".join(sorted(set(s.dropna())))),
            sample_kinds=("sample_kind", lambda s: "; ".join(sorted(set(s.dropna())))),
            tech=("tech_10x", lambda s: "; ".join(sorted(set(s.dropna())))),
            cell_prep=("cell_prep", lambda s: "; ".join(sorted(set(s.dropna())))),
            release_date=("release_date", "min"),
            h5ad_primary_mb=("h5ad_primary_mb", "sum"),
        )
        .reset_index()
        .sort_values(["n_samples", "cells"], ascending=False)
    )

    by_tech = (
        with_cells.groupby(["organism", "tech_10x", "cell_prep"], dropna=False)
        .agg(n_samples=("srx_accession", "nunique"), cells=("cells", "sum"))
        .reset_index()
        .sort_values("n_samples", ascending=False)
    )

    by_kind = (
        with_cells.groupby(["sample_kind", "organism"], dropna=False)
        .agg(n_samples=("srx_accession", "nunique"), cells=("cells", "sum"))
        .reset_index()
        .sort_values("n_samples", ascending=False)
    )

    return {"by_region": by_region, "by_study": by_study, "by_tech": by_tech, "by_kind": by_kind}


def build_download_manifest(samples: pd.DataFrame, objects: pd.DataFrame) -> pd.DataFrame:
    """One row per h5ad object, ready to hand to a downloader."""
    keep = ["srx_accession", "organism", "mapped_region", "sample_kind", "tissue", "obs_count",
            "study_accession", "gse_accession"]
    manifest = objects.merge(samples[keep], on="srx_accession", how="inner")
    manifest["https_url"] = manifest["object"].map(
        lambda o: f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o/{o.replace('/', '%2F')}?alt=media"
    )
    manifest["size_mb"] = (manifest["size_bytes"] / 1e6).round(1)
    manifest["local_path"] = manifest.apply(
        lambda r: f"h5ad/{r['feature_type']}/{r['organism_dir']}/{r['srx_accession']}.h5ad", axis=1
    )
    cols = ["srx_accession", "organism", "feature_type", "mapped_region", "sample_kind", "tissue", "obs_count",
            "study_accession", "gse_accession", "size_mb", "size_bytes", "gs_uri", "https_url", "local_path", "md5"]
    return manifest[[c for c in cols if c in manifest.columns]].sort_values(
        ["feature_type", "srx_accession"]
    ).reset_index(drop=True)


def build_term_sheet() -> pd.DataFrame:
    with open(CONFIG_DIR / "inner_ear_terms.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    rows = []
    for tier, key in (("A", "tier_a"), ("B", "tier_b")):
        for rule in cfg[key]:
            rows.append({"kind": f"tier_{tier}", "name": rule["name"], "region": rule.get("region"),
                         "pattern_or_ids": rule["regex"]})
    for rule in cfg["exclusions"]:
        rows.append({"kind": f"exclusion_{rule.get('mode', 'span')}", "name": rule["name"], "region": "",
                     "pattern_or_ids": rule["regex"]})
    for oid, why in (cfg.get("ontology_blocklist") or {}).items():
        rows.append({"kind": "ontology_blocklist", "name": oid, "region": "", "pattern_or_ids": why})
    for oid, why in (cfg.get("ontology_veto_ids") or {}).items():
        rows.append({"kind": "ontology_counter_signal", "name": oid, "region": "", "pattern_or_ids": why})

    onto = read_json(CONFIG_DIR / "uberon_inner_ear_terms.json")
    for term in onto["terms"]:
        rows.append({"kind": "ontology_term", "name": term["obo_id"], "region": "",
                     "pattern_or_ids": term.get("label")})
    return pd.DataFrame(rows)


def autosize(writer: pd.ExcelWriter, sheet: str, frame: pd.DataFrame) -> None:
    worksheet = writer.sheets[sheet]
    for i, column in enumerate(frame.columns, 1):
        values = frame[column].astype(str)
        width = min(max(len(str(column)), values.str.len().max() if len(values) else 0) + 2, 60)
        worksheet.column_dimensions[worksheet.cell(row=1, column=i).column_letter].width = width
    worksheet.freeze_panes = "A2"


def write_excel(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            safe = frame.copy()
            for col in safe.columns:
                if safe[col].dtype == object:
                    safe[col] = safe[col].map(
                        lambda v: v if not isinstance(v, str) else v.replace("\x00", "")[:32000]
                    )
            safe.to_excel(writer, sheet_name=name[:31], index=False)
            autosize(writer, name[:31], safe)


def fmt_int(value) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "0"


def build_markdown(samples: pd.DataFrame, rollups: dict[str, pd.DataFrame], objects: pd.DataFrame,
                   universe: pd.DataFrame, manifest: dict, stats: dict, decisions: pd.DataFrame,
                   download: pd.DataFrame) -> str:
    by_study = rollups["by_study"]
    total_cells = int(samples["obs_count"].fillna(0).sum())
    tier_a = samples[samples["evidence_tier"] == "A"]
    tier_b = samples[samples["evidence_tier"] == "B"]
    primary = objects[objects["feature_type"] == PRIMARY_FEATURE_TYPE]
    primary_gb = primary["size_bytes"].sum() / 1e9
    all_gb = objects["size_bytes"].sum() / 1e9
    recovered = samples[samples["source"] == "sra_crosscheck_recovery"]
    n_rejected = int((decisions["decision"] == "reject").sum()) if not decisions.empty else 0

    lines: list[str] = []
    add = lines.append

    add("# 内耳（耳蜗为核心）单细胞数据最终清单报告")
    add("")
    add("> 状态：**评审已定稿，可以开始下载**。清单只含通过确认的样本，人工评审中被剔除的样本不再出现在任何表格里，"
        "其判定记录保留在 `config/review_decisions.csv`。")
    add("")
    add(f"- 数据源：scBaseCount `{RELEASE}` 版，桶 `gs://{BUCKET}`（匿名 HTTPS 访问，无需 GCP 账单项目）")
    add(f"- 元信息快照时间：{manifest['objects'][0]['fetched_at'] if manifest.get('objects') else '见 data/raw/gcs_manifest.json'}")
    add("- 范围：`Homo sapiens` + `Mus musculus`，内耳整体（耳蜗 + Corti 器 + 螺旋神经节 + 血管纹 + 前庭），"
        "不含中枢听觉通路；**只统计 scBaseCount 库内样本**")
    add("")

    add("## 一句话结论")
    add("")
    add(f"最终纳入 **{len(samples)} 个样本 / {fmt_int(total_cells)} 个细胞**，来自 {len(by_study)} 项研究。"
        f"其中 {len(tier_a)} 个由 `tissue` 字段的解剖学证据自动确认，{len(tier_b)} 个是弱证据经人工确认后纳入；"
        f"人工评审剔除了 {n_rejected} 个。")
    add(f"下载全部 {len(samples)} 个样本的 `{PRIMARY_FEATURE_TYPE}` 矩阵需 **{primary_gb:.1f} GB**"
        f"（{len(primary)} 个文件），逐文件清单见 `data/processed/download_manifest.csv`。")
    add("")

    add("## 1. 筛选漏斗")
    add("")
    add("| 阶段 | 样本数 | 说明 |")
    add("| --- | --- | --- |")
    add(f"| scBaseCount 全库 | {fmt_int(stats.get('universe_total', len(universe)))} | 27 个物种，全部为 10x 文库 |")
    add(f"| 人 + 小鼠 | {fmt_int(stats.get('universe_human_mouse', 0))} | 本轮范围 |")
    add(f"| 词表命中 | {fmt_int(stats.get('lexicon_matched', 0))} | 已扣除 "
        f"{fmt_int(stats.get('span_vetoed_hits', 0))} 处形近词命中和 "
        f"{fmt_int(stats.get('context_vetoed_samples', 0))} 个上下文否决样本 |")
    add(f"| 人工评审剔除 | -{fmt_int(n_rejected)} | 全部为弱证据样本，判定见 `config/review_decisions.csv` |")
    add(f"| SRA 回捞并确认 | +{len(recovered)} | 库内被漏标、经确认为内耳的样本 |")
    add(f"| **最终纳入** | **{fmt_int(len(samples))}** | Tier A {len(tier_a)} + 人工确认 {len(tier_b)} |")
    add("")

    add("## 2. 按解剖部位")
    add("")
    add("| 解剖部位 | 物种 | 样本数 | 细胞数 |")
    add("| --- | --- | --- | --- |")
    for _, row in rollups["by_region"].iterrows():
        add(f"| {row['region_zh']} | {row['organism']} | {int(row['n_samples'])} | {fmt_int(row['cells'])} |")
    add("")
    add("说明：`inner_ear_unspecified` 这一类里绝大多数是内耳类器官——原文只写 “inner ear organoid”，"
        "没有进一步区分耳蜗还是前庭谱系。")
    add("")

    add("## 3. 按材料类型")
    add("")
    add("| 材料类型 | 物种 | 样本数 | 细胞数 |")
    add("| --- | --- | --- | --- |")
    for _, row in rollups["by_kind"].iterrows():
        add(f"| {row['sample_kind']} | {row['organism']} | {int(row['n_samples'])} | {fmt_int(row['cells'])} |")
    add("")
    add("原始组织、类器官和离体培养的比例很不均衡，做跨样本整合时这一列应当作为批次/协变量处理。")
    add("")

    add("## 4. 按建库技术")
    add("")
    add("| 物种 | 10x 化学 | 单细胞/单核 | 样本数 | 细胞数 |")
    add("| --- | --- | --- | --- | --- |")
    for _, row in rollups["by_tech"].iterrows():
        add(f"| {row['organism']} | {row['tech_10x']} | {row['cell_prep']} | {int(row['n_samples'])} | "
            f"{fmt_int(row['cells'])} |")
    add("")

    add("## 5. 全部研究来源")
    add("")
    add(f"共 {len(by_study)} 项研究，按样本数排列（完整表见 xlsx 的 `by_study`）：")
    add("")
    add("| 研究 | GEO | 物种 | 样本 | 细胞数 | 部位 | 标题 |")
    add("| --- | --- | --- | --- | --- | --- | --- |")
    for _, row in by_study.head(20).iterrows():
        title = str(row["study_title"] or "")[:65]
        gse = row["gse_accession"] if isinstance(row["gse_accession"], str) else "-"
        add(f"| {row['study_accession']} | {gse} | {row['organism']} | {int(row['n_samples'])} | "
            f"{fmt_int(row['cells'])} | {row['regions']} | {title} |")
    add("")

    add("## 6. 疾病与扰动")
    add("")
    disease = informative_values(samples["disease"])
    add(f"{len(samples)} 个样本里 {len(disease)} 个带实质性疾病标注（其余是 unsure / none / not specified 之类的占位值）：")
    add("")
    for value, n in disease.value_counts().head(14).items():
        add(f"- {str(value)[:110]} — {n} 个样本")
    add("")
    pert = informative_values(samples["perturbation"])
    add(f"带实质性扰动标注的 {len(pert)} 个，前 12 类：")
    add("")
    for value, n in pert.value_counts().head(12).items():
        add(f"- {str(value)[:110]} — {n} 个样本")
    add("")

    add("## 7. 下载计划")
    add("")
    add("| 范围 | 文件数 | 体积 |")
    add("| --- | --- | --- |")
    for feature_type in FEATURE_TYPES:
        group = objects[objects["feature_type"] == feature_type]
        mark = "（推荐）" if feature_type == PRIMARY_FEATURE_TYPE else ""
        add(f"| `{feature_type}`{mark} | {len(group)} | {group['size_bytes'].sum() / 1e9:.2f} GB |")
    add(f"| 全部 5 种 | {len(objects)} | {all_gb:.2f} GB |")
    add("")
    add(f"`data/processed/download_manifest.csv` 每行一个 h5ad 对象，共 {len(download)} 行，"
        "带 `gs_uri`、`https_url`、`size_bytes`、`md5`、`local_path`，以及 `mapped_region` / `sample_kind` 便于筛选。")
    add("")
    add("用 `scripts/07_download_h5ad.py` 下载（并行 + 断点续传 + MD5 校验，匿名 HTTPS，无需凭证）：")
    add("")
    add("```bash")
    add("# 先看有哪些可选值和各自体量")
    add("python scripts/07_download_h5ad.py --list-options")
    add("")
    add(f"# 推荐：aria2c 引擎下 {PRIMARY_FEATURE_TYPE} 全套（{len(primary)} 个文件，{primary_gb:.1f} GB）")
    add("python scripts/07_download_h5ad.py --aria2 -w 8")
    add("")
    add("# 没有 aria2c 就用内置下载器")
    add("python scripts/07_download_h5ad.py -w 8")
    add("")
    add("# 只要耳蜗听觉部分的原始组织")
    add("python scripts/07_download_h5ad.py --aria2 --region cochlea organ_of_Corti stria_vascularis \\")
    add("       --kind primary_tissue")
    add("```")
    add("")
    add("中断后重跑同一条命令即可续传，已完整的文件会跳过。按 `mapped_region` / `sample_kind` 先过滤能省不少流量："
        "只做听觉方向可排除 `vestibular`，只用原始组织可排除 `organoid` 和 `explant_culture`。")
    add("")

    add("## 8. 评审决定")
    add("")
    add(f"弱证据样本共 {fmt_int(stats.get('tier_b_matched', 0))} 个，最终只接受 {len(tier_b)} 个，其余 {n_rejected} 个剔除。"
        "接受的三个是：")
    add("")
    add("| SRX | 物种 | scBaseCount 的 tissue | 接受理由 |")
    add("| --- | --- | --- | --- |")
    for _, row in tier_b.iterrows():
        add(f"| {row['srx_accession']} | {row['organism']} | {row['tissue']} | "
            f"{str(row['review_note'] or '')[:110]} |")
    add("")
    if not decisions.empty:
        add(f"被剔除的 {n_rejected} 个按 tissue 归类：")
        add("")
        rejected = decisions[decisions["decision"] == "reject"]
        for tissue, n in rejected["tissue"].fillna("(空)").value_counts().head(15).items():
            add(f"- `{str(tissue)[:70]}` × {n}")
        add("")
    add("剔除的主要三种情形：测的是别的器官而内耳字样来自疾病史或本体误标（血、肝、肺、淋巴结、视网膜、PBMC）；"
        "中枢听觉或脑区标签（听皮层、Allen 脑区代码、脑干外侧橄榄耳蜗神经元）；"
        "小鼠 “ear” 实为耳廓皮肤的免疫与皮肤学样本。另外两类边界样本也剔除了："
        "组织本身就是前庭神经鞘瘤的样本（第 VIII 对颅神经鞘瘤，不是内耳感觉上皮），"
        "以及 tissue 只写 `cristae` 的样本（这个词也指线粒体 cristae，证据不足）。")
    add("")
    vs_kept = samples[samples["disease"].fillna("").str.contains("schwannoma", case=False)]
    if not vs_kept.empty:
        add(f"注意区分：清单里仍有 {len(vs_kept)} 个样本的 `disease` 写着前庭神经鞘瘤，但它们的组织是人椭圆囊"
            "（取自神经鞘瘤手术患者），属于真正的内耳感觉上皮，因此保留。被剔除的是组织本身即肿瘤的那些。")
        add("")

    add("## 9. scBaseCount 元信息质量问题（本轮实测）")
    add("")
    add("这三类问题直接影响任何基于 `tissue` 字段的检索，也是本流程为什么要做证据分级：")
    add("")
    add("1. **`tissue_ontology_term_id` 与自身 `tissue` 文本矛盾**。外周血 PBMC 被标为 `UBERON:0002233`（耳蜗盖膜）、"
        "K562 细胞被标为 `UBERON:0001863`（前庭阶）、气管吸出物被标为 `UBERON:0002819`（耳蜗顶）。"
        "因此本体 ID 只作弱证据，绝不单独据此纳入样本。")
    add("2. **`disease` / `perturbation` 混入患者合并症与操作史**。血样标注 “high-frequency sensorineural hearing "
        "loss”、皮肤活检标注 “cochlear implantation”、淋巴结标注 “chronic tinnitus”——测的都不是内耳组织。")
    add("3. **自由文本形近词陷阱**：`cortical`/`cortex` 撞 `Corti`，`atherosclerotic`/`amniotic` 撞 `otic`，"
        "胎盘 `labyrinth` 撞内耳迷路，视网膜 `macula` 撞椭圆囊 `macula`，小鼠 “ear” 通常指耳廓皮肤。"
        f"短语级否决 + 上下文级降级两层规则共拦下 {fmt_int(stats.get('span_vetoed_hits', 0))} 处形近命中、"
        f"整条丢弃 {fmt_int(stats.get('context_vetoed_samples', 0))} 个样本。")
    add("")
    add("反过来，SRA 文本检索只回捞出 2 个库内漏标样本（其中 1 个经确认为脑干组织而剔除），"
        "说明 scBaseCount 对内耳样本的漏标率不高，问题集中在误标而非漏标。")
    add("")

    add("## 10. 复现方式")
    add("")
    add("```powershell")
    add("uv venv .venv-metadata --python 3.12")
    add("uv pip install --python .venv-metadata\\Scripts\\python.exe -r requirements.txt")
    add(".venv-metadata\\Scripts\\python.exe scripts\\01_fetch_scbasecount_metadata.py")
    add(".venv-metadata\\Scripts\\python.exe scripts\\02_build_term_set.py")
    add(".venv-metadata\\Scripts\\python.exe scripts\\03_filter_inner_ear.py")
    add(".venv-metadata\\Scripts\\python.exe scripts\\04_sra_crosscheck.py")
    add(".venv-metadata\\Scripts\\python.exe scripts\\05_enrich_study.py")
    add(".venv-metadata\\Scripts\\python.exe scripts\\06_build_report.py")
    add(".venv-metadata\\Scripts\\python.exe scripts\\07_download_h5ad.py   # 可选：按清单下载 h5ad")
    add("```")
    add("")
    add("词表在 `config/inner_ear_terms.yaml`，评审判定在 `config/review_decisions.csv`，两者都可直接编辑，"
        "改完从 `03` 起重跑即可（NCBI 响应与 h5ad 体积都有本地缓存）。"
        "若改词表后出现新的弱证据样本，`03` 会提示它们尚未评审。"
        "设置环境变量 `NCBI_API_KEY` 可把 E-utilities 限速从 3 req/s 提到 10 req/s。")
    add("")
    return "\n".join(lines)


def main() -> None:
    ensure_dirs()
    samples = build_samples()
    rollups = build_rollups(samples)
    all_objects = pd.read_parquet(DATA_INTERIM / "h5ad_objects.parquet")
    objects = all_objects[all_objects["srx_accession"].isin(samples["srx_accession"])]
    universe = pd.read_parquet(DATA_INTERIM / "samples_universe.parquet")
    manifest = read_json(DATA_RAW / "gcs_manifest.json")
    stats_path = DATA_INTERIM / "filter_stats.json"
    stats = read_json(stats_path) if stats_path.exists() else {}
    decisions = (
        pd.read_csv(REVIEW_DECISIONS, encoding="utf-8-sig")
        if REVIEW_DECISIONS.exists()
        else pd.DataFrame(columns=["srx_accession", "decision", "tissue"])
    )

    csv_path = DATA_PROCESSED / "inner_ear_samples.csv"
    samples.to_csv(csv_path, index=False, encoding="utf-8-sig")
    log(f"wrote {csv_path.name} ({len(samples)} rows)")

    download = build_download_manifest(samples, objects)
    download_path = DATA_PROCESSED / "download_manifest.csv"
    download.to_csv(download_path, index=False, encoding="utf-8-sig")
    log(f"wrote {download_path.name} ({len(download)} objects, "
        f"{download['size_mb'].sum() / 1000:.1f} GB across all feature types)")

    primary = objects[objects["feature_type"] == PRIMARY_FEATURE_TYPE]
    sheets = {
        "samples": samples,
        "by_study": rollups["by_study"],
        "by_region": rollups["by_region"],
        "by_kind": rollups["by_kind"],
        "by_tech": rollups["by_tech"],
        "download_manifest": download,
        "term_set": build_term_sheet(),
        "provenance": pd.DataFrame(
            [
                {"key": "report_status", "value": "final - review closed, ready to download"},
                {"key": "scbasecount_release", "value": RELEASE},
                {"key": "gcs_bucket", "value": f"gs://{BUCKET}"},
                {"key": "metadata_fetched_at",
                 "value": manifest["objects"][0]["fetched_at"] if manifest.get("objects") else ""},
                {"key": "scbasecount_samples_total", "value": len(universe)},
                {"key": "scbasecount_samples_human_mouse", "value": stats.get("universe_human_mouse")},
                {"key": "lexicon_matched", "value": stats.get("lexicon_matched")},
                {"key": "rejected_in_review", "value": int((decisions["decision"] == "reject").sum())},
                {"key": "samples_final", "value": len(samples)},
                {"key": "cells_final", "value": int(samples["obs_count"].fillna(0).sum())},
                {"key": "tier_a_auto_accepted", "value": int((samples["evidence_tier"] == "A").sum())},
                {"key": "tier_b_manually_confirmed", "value": int((samples["evidence_tier"] == "B").sum())},
                {"key": "recovered_via_sra",
                 "value": int((samples["source"] == "sra_crosscheck_recovery").sum())},
                {"key": "studies", "value": len(rollups["by_study"])},
                {"key": "h5ad_primary_feature_type", "value": PRIMARY_FEATURE_TYPE},
                {"key": "h5ad_primary_gb", "value": round(primary["size_bytes"].sum() / 1e9, 2)},
                {"key": "h5ad_all_feature_types_gb", "value": round(objects["size_bytes"].sum() / 1e9, 2)},
                {"key": "scope_note", "value": "out-of-atlas data is intentionally not tracked"},
            ]
        ),
    }
    xlsx_path = DATA_PROCESSED / "inner_ear_samples.xlsx"
    write_excel(xlsx_path, sheets)
    log(f"wrote {xlsx_path.name} with sheets: {', '.join(sheets)}")

    markdown = build_markdown(samples, rollups, objects, universe, manifest, stats, decisions, download)
    report_path = REPORTS_DIR / "summary.md"
    report_path.write_text(markdown, encoding="utf-8")
    log(f"wrote {report_path.name} ({len(markdown.splitlines())} lines)")

    log("")
    log(f"final: {len(samples)} samples, {int(samples['obs_count'].fillna(0).sum()):,} cells, "
        f"{len(rollups['by_study'])} studies")
    log(f"  Tier A auto-accepted {int((samples['evidence_tier'] == 'A').sum())}, "
        f"Tier B manually confirmed {int((samples['evidence_tier'] == 'B').sum())}")
    log(f"  {PRIMARY_FEATURE_TYPE} download: {len(primary)} files, {primary['size_bytes'].sum() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
