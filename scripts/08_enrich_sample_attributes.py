"""Build the sample-level master table of inner-ear processing metadata.

`inner_ear_samples.csv` records what each of the 141 samples *is*; it says very
little about how the material was obtained and handled. This step pulls the four
public sources that do carry that information and joins them onto the confirmed
sample set without touching it:

  SRA experiment XML  library construction protocol, design description,
                      platform/instrument, run-level read structure, study abstract
  BioSample XML       submitter attribute key/value pairs (age, sex, strain,
                      genotype, treatment, ...), already partly harmonised by NCBI
  GEO GSM SOFT        characteristics plus the full growth / treatment / extract /
                      data-processing protocol text
  GEO GSE SOFT        overall design, series summary, PubMed link
  PubMed esummary     citation for the studies that have one

Attribute key names are submitter-chosen and inconsistent, so every pair is kept
verbatim in a long table and additionally mapped to a canonical key. Nothing is
imputed: an attribute the submitter never supplied stays empty.

Outputs
  data/processed/inner_ear_samples_full.csv    141 rows, original 43 columns + new
  data/processed/inner_ear_samples_full.xlsx   5 sheets incl. column dictionary
  docs/reports/sample_attributes.md                 coverage report
  data/raw/ncbi/sra_xml/<SRX>.xml              cached E-utilities responses
  data/raw/ncbi/biosample_xml/<SAMN>.xml
  data/raw/ncbi/pubmed/<PMID>.xml
  data/raw/geo/<GSM|GSE>.txt                   cached GEO SOFT text
  data/interim/sample_attributes_long.parquet  srx x attribute long table
  data/interim/sra_runs_long.parquet           run-level view
  data/interim/studies_enriched.parquet        study-level view
"""

from __future__ import annotations

import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from common import (
    workbook_theme,
    DATA_INTERIM,
    DATA_PROCESSED,
    DATA_RAW,
    REPORTS_DIR,
    NCBIClient,
    chunked,
    ensure_dirs,
    log,
    make_session,
    require,
)

NCBI_CACHE = DATA_RAW / "ncbi"
SRA_XML_DIR = NCBI_CACHE / "sra_xml"
BIOSAMPLE_XML_DIR = NCBI_CACHE / "biosample_xml"
PUBMED_DIR = NCBI_CACHE / "pubmed"
GEO_CACHE = DATA_RAW / "geo"

SRA_BATCH = 40
BIOSAMPLE_BATCH = 100
PUBMED_BATCH = 100

GEO_URL = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"
# GEO's acc.cgi is not an E-utilities endpoint and has no published rate limit;
# stay well under one request every 0.4 s as NCBI asks for scripted web access.
GEO_MIN_INTERVAL = 0.45

# Values submitters use to mean "I am not telling you". Kept verbatim in the long
# table, treated as empty in the curated columns and in every fill-rate figure.
PLACEHOLDER_VALUES = {
    "", "-", "--", "n/a", "na", "nan", "none", "null", "missing", "unknown",
    "not applicable", "not_applicable", "notapplicable", "not collected",
    "not_collected", "not provided", "not_provided", "not specified",
    "not_specified", "unspecified", "not determined", "not_determined",
    "not available", "not_available", "restricted access", "?",
}


def clean(value: Any) -> str:
    """Collapse whitespace; map submitter placeholders to the empty string."""
    if value is None:
        return ""
    text = re.sub(r"\s+", " ", str(value)).strip()
    if text.lower() in PLACEHOLDER_VALUES:
        return ""
    return text


def is_filled(value: Any) -> bool:
    return bool(clean(value))


def join_unique(values: Iterable[str], sep: str = " | ", limit: int | None = None) -> str:
    """Order-preserving de-duplicated join, used wherever a cell holds a list."""
    seen: list[str] = []
    for value in values:
        text = clean(value)
        if text and text not in seen:
            seen.append(text)
    if limit is not None and len(seen) > limit:
        return sep.join(seen[:limit] + [f"...(+{len(seen) - limit} more)"])
    return sep.join(seen)


# --------------------------------------------------------------------------
# Attribute key normalisation
# --------------------------------------------------------------------------

# Submitter key -> canonical key. Only unambiguous synonyms are merged; anything
# not listed here keeps its own slugified name so no distinct meaning is lost.
KEY_SYNONYMS = {
    # age
    "age": "age", "age_at_collection": "age", "animal_age": "age", "age_of_animal": "age",
    "sample_age": "age", "age_years": "age", "age_weeks": "age", "age_days": "age",
    "mouse_age": "age", "donor_age": "age", "patient_age": "age", "age_group": "age",
    "postnatal_day": "age", "postnatal_age": "age", "embryonic_day": "age",
    # developmental stage
    "dev_stage": "dev_stage", "developmental_stage": "dev_stage", "development_stage": "dev_stage",
    "developmentalstage": "dev_stage", "stage": "dev_stage", "embryonic_stage": "dev_stage",
    "gestational_age": "dev_stage", "carnegie_stage": "dev_stage", "life_stage": "dev_stage",
    # sex
    "sex": "sex", "gender": "sex", "donor_sex": "sex", "animal_sex": "sex",
    # strain / background
    "strain": "strain", "mouse_strain": "strain", "strain_background": "strain",
    "genetic_background": "strain", "background": "strain", "background_strain": "strain",
    "breed": "strain", "substrain": "strain",
    # genotype
    "genotype": "genotype", "genotype_variation": "genotype", "genotypevariation": "genotype",
    "genotype/variation": "genotype", "gene_modification": "genotype", "mutation": "genotype",
    "transgene": "genotype", "allele": "genotype",
    # anatomy / material
    "tissue": "tissue", "tissue_type": "tissue", "organ": "tissue", "source_tissue": "tissue",
    "organism_part": "tissue", "anatomical_site": "tissue", "body_site": "tissue",
    "tissue_region": "region", "region": "region", "subregion": "region",
    "cell_type": "cell_type", "celltype": "cell_type", "cell_types": "cell_type",
    "sorted_cell_type": "cell_type", "cell_population": "cell_type",
    "cell_line": "cell_line", "cell_line_name": "cell_line",
    "source_name": "source_name", "sample_source": "source_name",
    # perturbation
    "treatment": "treatment", "treatment_protocol": "treatment", "treated_with": "treatment",
    "drug": "treatment", "drug_treatment": "treatment", "agent": "treatment",
    "compound": "treatment", "exposure": "treatment", "stimulus": "treatment",
    "injection": "treatment", "dose": "dose", "dosage": "dose", "concentration": "dose",
    "condition": "condition", "group": "condition", "experimental_group": "condition",
    "experimental_condition": "condition", "sample_group": "condition",
    "time_point": "time_point", "timepoint": "time_point", "time": "time_point",
    "time_after_treatment": "time_point", "collection_time": "time_point",
    "duration": "time_point",
    # phenotype / disease
    "disease": "disease", "disease_state": "disease", "diseasestate": "disease",
    "diagnosis": "disease", "health_state": "disease", "phenotype": "phenotype",
    "hearing_status": "phenotype", "hearing_loss": "phenotype",
    # provenance
    "isolate": "isolate", "individual": "individual", "subject_id": "individual",
    "animal_id": "individual", "donor_id": "individual", "patient": "individual",
    "replicate": "replicate", "biological_replicate": "replicate",
    "collection_date": "collection_date", "collected_by": "collected_by",
    "biomaterial_provider": "biomaterial_provider", "geo_loc_name": "geo_loc_name",
    "lab_host": "lab_host", "birth_date": "birth_date", "store_cond": "storage_condition",
    "storage_conditions": "storage_condition",
    # culture
    "culture_medium": "culture_medium", "medium": "culture_medium",
    "growth_protocol": "culture_protocol", "culture_conditions": "culture_protocol",
    "culture_protocol": "culture_protocol", "passage": "passage", "passage_number": "passage",
    # library
    "library_type": "library_type", "library_preparation": "library_type",
    "chemistry": "library_chemistry", "kit": "library_chemistry",
    "molecule": "molecule", "instrument_model": "instrument_model",
    # cell isolation. Kept distinct from `treatment`: a sorting gate is not a
    # perturbation, and merging the two would corrupt both.
    "facs_isolation_strategy": "facs_isolation_strategy",
    "sorting_strategy": "facs_isolation_strategy",
    "facs_marker": "facs_isolation_strategy",
    # culture clocks. `days of differentiation`, `induction day` and `days in
    # vitro` count from different zero points, so they are never merged into one
    # another nor into `time_point`.
    "days_of_differentiation": "days_of_differentiation",
    "induction_day": "induction_day",
    "days_in_vitro_div": "days_in_vitro",
    "days_in_vitro": "days_in_vitro",
}

# Canonical keys promoted to curated `attr_*` columns, in report order. The
# prefix is deliberately not `sample_`, which the base table already uses.
HEADLINE_KEYS = [
    "age", "dev_stage", "sex", "strain", "genotype", "tissue", "region", "compartment",
    "cell_type", "cell_line", "source_name", "treatment", "dose", "condition",
    "facs_isolation_strategy", "time_point", "days_of_differentiation", "induction_day",
    "days_in_vitro", "culture_medium", "disease", "phenotype", "individual", "isolate",
    "replicate", "collection_date", "biomaterial_provider",
]

# Two keys that answer the same downstream question - "how old was the material" -
# from different vocabularies, coalesced into one column for convenience.
AGE_LIKE_KEYS = ["age", "dev_stage"]

# Where a curated value may come from, best first. BioSample is the archival
# record and GEO characteristics feed into it, so they usually agree.
ATTR_SOURCE_PRIORITY = ["biosample", "geo_characteristics", "sra_sample_attribute"]


def slug_key(raw: str) -> str:
    """`Developmental Stage (dpc)` -> `developmental_stage_dpc`."""
    text = str(raw or "").strip().lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def canonical_key(raw_key: str, harmonized: str = "") -> str:
    """Canonical name for a submitter key.

    NCBI's own `harmonized_name` wins when BioSample supplies one; otherwise the
    slugified submitter key is looked up in the synonym table and kept as-is when
    it is not a known synonym.
    """
    for candidate in (harmonized, raw_key):
        slug = slug_key(candidate)
        if not slug:
            continue
        if slug in KEY_SYNONYMS:
            return KEY_SYNONYMS[slug]
    return slug_key(harmonized) or slug_key(raw_key)


# --------------------------------------------------------------------------
# Free-text keyword extraction
#
# These columns are literal regex hits on submitter prose, not interpretations:
# every one is paired with an `*_evidence` column holding the matched substrings
# so a reader can check the call. Absence of a hit means the text does not use
# the vocabulary, which is not the same as the technique not being used.
# --------------------------------------------------------------------------

DISSOCIATION_AGENTS = {
    "papain": r"papain",
    "trypsin": r"trypsin(?!e)",
    "TrypLE": r"tryple",
    "collagenase": r"collagenase",
    "dispase": r"dispase",
    "thermolysin": r"thermolysin",
    "Liberase": r"liberase",
    "Accutase": r"accutase",
    "DNase": r"dnase|deoxyribonuclease",
    "elastase": r"elastase",
    "pronase": r"pronase",
    "hyaluronidase": r"hyaluronidase",
    "protease_generic": r"\bproteases?\b|protease (?:XXIII|xxiii)",
    "EDTA": r"\bedta\b",
    "actinomycin_D": r"actinomycin",
}

NUCLEI_PATTERN = re.compile(
    r"single[\s-]*nucle(?:us|i|ar)|\bsn(?:RNA|ATAC)[\s-]*seq\b|nucle(?:i|us) (?:were |was )?"
    r"(?:isolat|extract|prepar|purif)|nuclei suspension|nuclei isolation|"
    r"Chromium Single Cell Multiome",
    re.I,
)
SORTING_PATTERN = re.compile(
    r"\bFACS\b|fluorescence[\s-]*activated cell sorting|flow[\s-]*sort|"
    r"MoFlo|FACSAria|\bsorted\b|magnetic[\s-]*activated cell sorting|\bMACS\b",
    re.I,
)
MULTIPLEX_PATTERN = re.compile(
    r"cell[\s-]*hashing|hashtag|\bHTO\b|CMO\b|CellPlex|MULTI[\s-]*seq|"
    r"demultiplex(?:ed|ing) (?:by|using) (?:genotype|SNP)|\bdemuxlet\b|\bsouporcell\b",
    re.I,
)
FIXATION_PATTERN = re.compile(r"methanol[\s-]*fix|paraformaldehyde|\bPFA\b|Fixed RNA|FFPE", re.I)
# `v3.1`-style chemistry tokens only count when 10x vocabulary is nearby.
TENX_CHEMISTRY_PATTERNS = [
    re.compile(r"(?:chromium|10\s*x|10\s*x\s*genomics|next\s*gem|single\s*cell)[^.;]{0,140}?"
               r"\bv(?:ersion\s*)?([1-4])(?:\.(\d))?\b", re.I),
    re.compile(r"\b(?:3['\u2019]|5['\u2019])\s*(?:end\s*)?(?:kit\s*)?v(?:ersion\s*)?([1-4])(?:\.(\d))?\b", re.I),
    re.compile(r"\bv([1-4])\.(\d)\s*(?:chemistry|kit|reagent)", re.I),
]
TENX_KIT_PATTERN = re.compile(
    r"Chromium(?:\s+Next\s+GEM)?(?:\s+Single\s+Cell)?[^.;,]{0,80}|"
    r"Single Cell 3['\u2019][^.;,]{0,60}|Single Cell 5['\u2019][^.;,]{0,60}|"
    r"\bPN[\s-]?\d{6,7}\b|Chip\s+[A-Z]\b",
    re.I,
)
ALIGNER_PATTERNS = {
    "CellRanger": r"cell\s*ranger",
    "STARsolo": r"starsolo",
    "STAR": r"\bSTAR\b(?!solo)",
    "kallisto": r"kallisto",
    "bustools": r"bustools|kb[\s-]python",
    "alevin": r"alevin",
    "salmon": r"\bsalmon\b",
    "zUMIs": r"zumis",
    "dropEst": r"dropest",
    "UMI-tools": r"umi[\s_-]tools",
    "HISAT2": r"hisat2?",
    "TopHat": r"tophat",
    "Bowtie": r"bowtie2?",
    "Salmon_Alevin_fry": r"alevin[\s-]fry",
    "CellBender": r"cellbender",
    "velocyto": r"velocyto",
}
DOWNSTREAM_PATTERNS = {
    "Seurat": r"seurat",
    "Scanpy": r"scanpy",
    "Monocle": r"monocle",
    "Harmony": r"\bharmony\b",
    "scVI": r"\bscvi\b",
    "SoupX": r"soupx",
    "DoubletFinder": r"doubletfinder",
    "Scrublet": r"scrublet",
    "scDblFinder": r"scdblfinder",
    "CellChat": r"cellchat",
    "Loupe": r"loupe",
}
REFERENCE_PATTERN = re.compile(
    r"\b(?:mm9|mm10|mm39|GRCm38|GRCm39|hg19|hg38|GRCh37|GRCh38|"
    r"refdata-(?:gex-)?[A-Za-z0-9._-]+|Ensembl(?:\s+release)?\s*\d+|"
    r"GENCODE\s*(?:v)?\w*\d+)\b",
    re.I,
)
# A bare integer after a tool name is not a version: "Cell Ranger (10x Genomics)"
# would otherwise read as version 10. An integer only counts when an explicit
# v/version marker introduces it, and never when "x" follows (10x, 3x).
VERSION_AFTER_TOOL = [
    r"[\s(,]{0,3}(?:version|ver\.?|v)\s*(\d+(?:\.\d+){0,3})\b(?!\s*x)",
    r"[\s(,]{0,3}(\d+\.\d+(?:\.\d+){0,2})\b",
]


def keyword_hits(text: str, patterns: dict[str, str]) -> tuple[str, str]:
    """Return (matched labels, matched literal substrings) for a pattern table."""
    if not text:
        return "", ""
    labels, evidence = [], []
    for label, pattern in patterns.items():
        match = re.search(pattern, text, re.I)
        if match:
            labels.append(label)
            evidence.append(match.group(0).strip())
    return "; ".join(labels), join_unique(evidence)


def pattern_hits(text: str, pattern: re.Pattern, limit: int = 3, window: int = 70) -> tuple[str, str]:
    """Return ("yes"/"" , snippets) for a single compiled pattern."""
    if not text:
        return "", ""
    snippets = []
    for match in pattern.finditer(text):
        start = max(0, match.start() - 10)
        snippets.append(text[start : match.end() + window // 2].strip())
        if len(snippets) >= limit:
            break
    return ("yes" if snippets else ""), join_unique(snippets)


def tenx_chemistry(text: str) -> tuple[str, str]:
    """Chemistry version tokens explicitly written in 10x context."""
    if not text:
        return "", ""
    versions, evidence = [], []
    for pattern in TENX_CHEMISTRY_PATTERNS:
        for match in pattern.finditer(text):
            major, minor = match.group(1), match.group(2)
            versions.append(f"v{major}.{minor}" if minor else f"v{major}")
            evidence.append(match.group(0).strip()[:120])
    return join_unique(versions, sep="; "), join_unique(evidence, limit=3)


def tool_versions(text: str, patterns: dict[str, str]) -> str:
    """`CellRanger v6.1.2` -> `CellRanger 6.1.2`, only when a version follows."""
    if not text:
        return ""
    found = []
    for label, pattern in patterns.items():
        for suffix in VERSION_AFTER_TOOL:
            for match in re.finditer(pattern + suffix, text, re.I):
                found.append(f"{label} {match.group(1)}")
    return join_unique(found, sep="; ")


# --------------------------------------------------------------------------
# SRA experiment XML
# --------------------------------------------------------------------------


def fetch_sra_xml(client: NCBIClient, accessions: list[str]) -> None:
    """Cache one EXPERIMENT_PACKAGE file per SRX."""
    SRA_XML_DIR.mkdir(parents=True, exist_ok=True)
    todo = [acc for acc in accessions if not (SRA_XML_DIR / f"{acc}.xml").exists()]
    log(f"  SRA XML: {len(accessions) - len(todo)} cached, {len(todo)} to fetch")
    for n, batch in enumerate(chunked(todo, SRA_BATCH), 1):
        resp = client.post("efetch", {"db": "sra", "id": ",".join(batch), "retmode": "xml"})
        try:
            root = ET.fromstring(resp.text)
        except ET.ParseError as exc:
            log(f"  SRA XML: batch {n} unparseable ({exc}); skipped")
            continue
        written = 0
        for package in root.findall("EXPERIMENT_PACKAGE"):
            primary = package.findtext("EXPERIMENT/IDENTIFIERS/PRIMARY_ID", "").strip()
            if not primary:
                continue
            (SRA_XML_DIR / f"{primary}.xml").write_text(
                ET.tostring(package, encoding="unicode"), encoding="utf-8"
            )
            written += 1
        log(f"  SRA XML: batch {n} -> {written} packages")


def parse_sra_package(path: Path) -> tuple[dict, list[dict], list[dict]]:
    """One cached EXPERIMENT_PACKAGE -> (srx fields, attribute rows, run rows)."""
    package = ET.fromstring(path.read_text(encoding="utf-8"))
    srx = package.findtext("EXPERIMENT/IDENTIFIERS/PRIMARY_ID", "").strip()
    experiment = package.find("EXPERIMENT")
    design = package.find("EXPERIMENT/DESIGN")
    library = package.find("EXPERIMENT/DESIGN/LIBRARY_DESCRIPTOR")
    sample = package.find("SAMPLE")
    study = package.find("STUDY")

    platform_name = instrument = ""
    platform = package.find("EXPERIMENT/PLATFORM")
    if platform is not None and len(platform):
        platform_name = platform[0].tag
        instrument = platform[0].findtext("INSTRUMENT_MODEL", "").strip()

    layout = layout_nominal = ""
    if library is not None:
        layout_node = library.find("LIBRARY_LAYOUT")
        if layout_node is not None and len(layout_node):
            layout = layout_node[0].tag
            layout_nominal = layout_node[0].get("NOMINAL_LENGTH", "")

    # SPOT_DESCRIPTOR spells out the barcode/UMI/cDNA read layout when present.
    spot_reads = []
    for read_spec in package.findall("EXPERIMENT/DESIGN/SPOT_DESCRIPTOR//READ_SPEC"):
        parts = [
            read_spec.findtext("READ_INDEX", ""),
            read_spec.findtext("READ_CLASS", ""),
            read_spec.findtext("READ_TYPE", ""),
            read_spec.findtext("BASE_COORD", ""),
        ]
        spot_reads.append(":".join(p.strip() for p in parts if p and p.strip()))

    pubmed_ids = []
    if study is not None:
        for link in study.findall(".//XREF_LINK"):
            if (link.findtext("DB", "") or "").strip().lower() == "pubmed":
                pubmed_ids.append((link.findtext("ID", "") or "").strip())

    fields = {
        "srx_accession": srx,
        "sra_experiment_title": clean(experiment.findtext("TITLE", "") if experiment is not None else ""),
        "sra_experiment_alias": clean(experiment.get("alias", "") if experiment is not None else ""),
        "sra_design_description": clean(design.findtext("DESIGN_DESCRIPTION", "") if design is not None else ""),
        "sra_library_name": clean(library.findtext("LIBRARY_NAME", "") if library is not None else ""),
        "sra_library_strategy": clean(library.findtext("LIBRARY_STRATEGY", "") if library is not None else ""),
        "sra_library_source": clean(library.findtext("LIBRARY_SOURCE", "") if library is not None else ""),
        "sra_library_selection": clean(library.findtext("LIBRARY_SELECTION", "") if library is not None else ""),
        "sra_library_layout": clean(layout),
        "sra_library_layout_nominal_length": clean(layout_nominal),
        "sra_library_construction_protocol": clean(
            library.findtext("LIBRARY_CONSTRUCTION_PROTOCOL", "") if library is not None else ""
        ),
        "sra_platform": clean(platform_name),
        "sra_instrument_model": clean(instrument),
        "sra_spot_descriptor_reads": join_unique(spot_reads, sep="; "),
        "sra_sample_title": clean(sample.findtext("TITLE", "") if sample is not None else ""),
        "sra_sample_accession": clean(sample.findtext("IDENTIFIERS/PRIMARY_ID", "") if sample is not None else ""),
        "sra_sample_taxon_id": clean(sample.findtext("SAMPLE_NAME/TAXON_ID", "") if sample is not None else ""),
        "sra_sample_scientific_name": clean(
            sample.findtext("SAMPLE_NAME/SCIENTIFIC_NAME", "") if sample is not None else ""
        ),
        "sra_study_accession": clean(study.findtext("IDENTIFIERS/PRIMARY_ID", "") if study is not None else ""),
        "sra_study_title": clean(study.findtext("DESCRIPTOR/STUDY_TITLE", "") if study is not None else ""),
        "sra_study_abstract": clean(study.findtext("DESCRIPTOR/STUDY_ABSTRACT", "") if study is not None else ""),
        "sra_study_type": clean(
            (study.find("DESCRIPTOR/STUDY_TYPE").get("existing_study_type", "")
             if study is not None and study.find("DESCRIPTOR/STUDY_TYPE") is not None else "")
        ),
        "sra_center_project_name": clean(
            study.findtext("DESCRIPTOR/CENTER_PROJECT_NAME", "") if study is not None else ""
        ),
        "sra_study_pubmed_ids": join_unique(pubmed_ids, sep="; "),
        "sra_submission_accession": clean(package.findtext("SUBMISSION/IDENTIFIERS/PRIMARY_ID", "")),
        "sra_center_name": clean(package.findtext("Organization/Name", "")),
        "sra_contact_email": clean(
            package.find("Organization/Contact").get("email", "")
            if package.find("Organization/Contact") is not None else ""
        ),
        "sra_contact_name": clean(
            " ".join(
                filter(None, [
                    package.findtext("Organization/Contact/Name/First", ""),
                    package.findtext("Organization/Contact/Name/Last", ""),
                ])
            )
        ),
        "sra_center_country": clean(package.findtext("Organization/Contact/Address/Country", "")),
        "sra_center_city": clean(package.findtext("Organization/Contact/Address/City", "")),
    }

    for namespace, column in (("BioSample", "sra_biosample"), ("GEO", "sra_geo_sample_id")):
        value = ""
        if sample is not None:
            for ext in sample.findall("IDENTIFIERS/EXTERNAL_ID"):
                if ext.get("namespace") == namespace:
                    value = clean(ext.text)
                    break
        fields[column] = value
    for namespace, column in (("BioProject", "sra_bioproject"), ("GEO", "sra_geo_series_id")):
        value = ""
        if study is not None:
            for ext in study.findall("IDENTIFIERS/EXTERNAL_ID"):
                if ext.get("namespace") == namespace:
                    value = clean(ext.text)
                    break
        fields[column] = value

    attributes: list[dict] = []
    for scope, xpath in (
        ("sra_sample_attribute", "SAMPLE/SAMPLE_ATTRIBUTES/SAMPLE_ATTRIBUTE"),
        ("sra_experiment_attribute", "EXPERIMENT/EXPERIMENT_ATTRIBUTES/EXPERIMENT_ATTRIBUTE"),
        ("sra_study_attribute", "STUDY/STUDY_ATTRIBUTES/STUDY_ATTRIBUTE"),
    ):
        for node in package.findall(xpath):
            raw_key = clean(node.findtext("TAG", ""))
            raw_value = clean(node.findtext("VALUE", ""))
            if not raw_key:
                continue
            attributes.append({
                "srx_accession": srx,
                "source": scope,
                "raw_key": raw_key,
                "harmonized_name": "",
                "canonical_key": canonical_key(raw_key),
                "value": raw_value,
            })

    runs: list[dict] = []
    for run in package.findall("RUN_SET/RUN"):
        stats = run.find("Statistics")
        reads = []
        if stats is not None:
            for read in stats.findall("Read"):
                reads.append(f"{read.get('index', '')}:{read.get('average', '')}")
        original_files = [
            f.get("filename", "")
            for f in run.findall("SRAFiles/SRAFile")
            if f.get("supertype") == "Original"
        ]
        runs.append({
            "srx_accession": srx,
            "run_accession": run.get("accession", ""),
            "run_alias": run.get("alias", ""),
            "total_spots": pd.to_numeric(run.get("total_spots", ""), errors="coerce"),
            "total_bases": pd.to_numeric(run.get("total_bases", ""), errors="coerce"),
            "size_bytes": pd.to_numeric(run.get("size", ""), errors="coerce"),
            "published": run.get("published", ""),
            "n_reads_per_spot": stats.get("nreads", "") if stats is not None else "",
            "read_avg_lengths": "; ".join(reads),
            "original_filenames": join_unique(original_files, sep="; ", limit=4),
        })
    return fields, attributes, runs


# --------------------------------------------------------------------------
# BioSample XML
# --------------------------------------------------------------------------


def fetch_biosample_xml(client: NCBIClient, accessions: list[str]) -> None:
    BIOSAMPLE_XML_DIR.mkdir(parents=True, exist_ok=True)
    todo = [acc for acc in accessions if not (BIOSAMPLE_XML_DIR / f"{acc}.xml").exists()]
    log(f"  BioSample XML: {len(accessions) - len(todo)} cached, {len(todo)} to fetch")
    for n, batch in enumerate(chunked(todo, BIOSAMPLE_BATCH), 1):
        resp = client.post("efetch", {"db": "biosample", "id": ",".join(batch), "retmode": "xml"})
        try:
            root = ET.fromstring(resp.text)
        except ET.ParseError as exc:
            log(f"  BioSample XML: batch {n} unparseable ({exc}); skipped")
            continue
        written = 0
        for node in root.findall("BioSample"):
            accession = node.get("accession", "").strip()
            if not accession:
                continue
            (BIOSAMPLE_XML_DIR / f"{accession}.xml").write_text(
                ET.tostring(node, encoding="unicode"), encoding="utf-8"
            )
            written += 1
        log(f"  BioSample XML: batch {n} -> {written} records")


def parse_biosample(path: Path) -> tuple[dict, list[dict]]:
    node = ET.fromstring(path.read_text(encoding="utf-8"))
    accession = node.get("accession", "").strip()
    ids = {i.get("db", ""): clean(i.text) for i in node.findall("Ids/Id")}
    fields = {
        "biosample": accession,
        "biosample_title": clean(node.findtext("Description/Title", "")),
        "biosample_description": clean(
            " ".join(t for t in node.find("Description").itertext()) if node.find("Description") is not None else ""
        ),
        "biosample_organism": clean(node.findtext("Description/Organism/OrganismName", "")),
        "biosample_taxonomy_id": clean(
            node.find("Description/Organism").get("taxonomy_id", "")
            if node.find("Description/Organism") is not None else ""
        ),
        "biosample_owner": clean(node.findtext("Owner/Name", "")),
        "biosample_package": clean(node.findtext("Package", "")),
        "biosample_model": join_unique([m.text or "" for m in node.findall("Models/Model")], sep="; "),
        "biosample_publication_date": clean(node.get("publication_date", "")),
        "biosample_submission_date": clean(node.get("submission_date", "")),
        "biosample_last_update": clean(node.get("last_update", "")),
        "biosample_sra_sample": ids.get("SRA", ""),
        "biosample_geo_sample": ids.get("GEO", ""),
        "biosample_n_attributes": len(node.findall("Attributes/Attribute")),
    }
    attributes = []
    for attr in node.findall("Attributes/Attribute"):
        raw_key = clean(attr.get("attribute_name", ""))
        harmonized = clean(attr.get("harmonized_name", ""))
        if not raw_key and not harmonized:
            continue
        attributes.append({
            "biosample": accession,
            "source": "biosample",
            "raw_key": raw_key,
            "harmonized_name": harmonized,
            "display_name": clean(attr.get("display_name", "")),
            "canonical_key": canonical_key(raw_key, harmonized),
            "value": clean(attr.text),
        })
    return fields, attributes


# --------------------------------------------------------------------------
# GEO SOFT text
# --------------------------------------------------------------------------


class GeoClient:
    """Self-throttled reader for GEO's acc.cgi text view, with a disk cache.

    acc.cgi is not an E-utilities endpoint, so NCBIClient's history-based helpers
    do not apply and the rate limit has to be enforced here.
    """

    def __init__(self) -> None:
        self.session = make_session()
        self._last_call = 0.0
        GEO_CACHE.mkdir(parents=True, exist_ok=True)

    def soft(self, accession: str) -> str:
        cache = GEO_CACHE / f"{accession}.txt"
        if cache.exists():
            return cache.read_text(encoding="utf-8")
        wait = GEO_MIN_INTERVAL - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()
        resp = self.session.get(
            GEO_URL,
            params={"acc": accession, "targ": "self", "form": "text", "view": "quick"},
            timeout=120,
        )
        # acc.cgi declares Content-Type "geo/text" with no charset, so requests
        # falls back to latin-1 and mangles the primes and micro signs.
        resp.encoding = "utf-8"
        text = resp.text
        if resp.status_code != 200 or not re.search(r"^\^(SAMPLE|SERIES|PLATFORM)", text, re.M):
            log(f"  GEO {accession}: unexpected response (status {resp.status_code}), not cached")
            return ""
        cache.write_text(text, encoding="utf-8")
        return text


def parse_soft(text: str) -> dict[str, list[str]]:
    """SOFT text -> {key: [values]}; GEO repeats a key for multi-valued fields."""
    fields: dict[str, list[str]] = defaultdict(list)
    for line in text.splitlines():
        if not line.startswith("!") or "=" not in line:
            continue
        key, _, value = line[1:].partition("=")
        key, value = key.strip(), value.strip()
        if value:
            fields[key].append(value)
    return fields


def split_characteristics(values: list[str]) -> list[tuple[str, str]]:
    """`cell type: Sensory epithelium` -> ("cell type", "Sensory epithelium").

    Lines without a colon carry no key; they are kept under an empty key so the
    text is not silently dropped.
    """
    pairs = []
    for value in values:
        key, sep, val = value.partition(":")
        if sep and key.strip() and len(key.strip()) <= 60:
            pairs.append((key.strip(), val.strip()))
        else:
            pairs.append(("", value.strip()))
    return pairs


GSM_TEXT_FIELDS = {
    "geo_sample_title": "Sample_title",
    "geo_sample_status": "Sample_status",
    "geo_submission_date": "Sample_submission_date",
    "geo_last_update_date": "Sample_last_update_date",
    "geo_sample_type": "Sample_type",
    "geo_source_name": "Sample_source_name_ch1",
    "geo_organism": "Sample_organism_ch1",
    "geo_taxid": "Sample_taxid_ch1",
    "geo_molecule": "Sample_molecule_ch1",
    "geo_treatment_protocol": "Sample_treatment_protocol_ch1",
    "geo_growth_protocol": "Sample_growth_protocol_ch1",
    "geo_extract_protocol": "Sample_extract_protocol_ch1",
    "geo_library_construction_protocol": "Sample_library_construction_protocol_ch1",
    "geo_data_processing": "Sample_data_processing",
    "geo_description": "Sample_description",
    "geo_library_strategy": "Sample_library_strategy",
    "geo_library_selection": "Sample_library_selection",
    "geo_library_source": "Sample_library_source",
    "geo_instrument_model": "Sample_instrument_model",
    "geo_platform_id": "Sample_platform_id",
    "geo_series_id": "Sample_series_id",
    "geo_contact_institute": "Sample_contact_institute",
    "geo_contact_laboratory": "Sample_contact_laboratory",
    "geo_contact_name": "Sample_contact_name",
    "geo_contact_country": "Sample_contact_country",
    "geo_supplementary_files": "Sample_supplementary_file",
}

GSE_TEXT_FIELDS = {
    "gse_soft_title": "Series_title",
    "gse_status": "Series_status",
    "gse_submission_date": "Series_submission_date",
    "gse_last_update_date": "Series_last_update_date",
    "gse_summary": "Series_summary",
    "gse_overall_design": "Series_overall_design",
    "gse_type": "Series_type",
    "gse_pubmed_id": "Series_pubmed_id",
    "gse_contributors": "Series_contributor",
    "gse_platform_id": "Series_platform_id",
    "gse_platform_organism": "Series_platform_organism",
    "gse_contact_institute": "Series_contact_institute",
    "gse_contact_name": "Series_contact_name",
    "gse_contact_country": "Series_contact_country",
    "gse_relations": "Series_relation",
    "gse_n_samples": "Series_sample_id",
}


def parse_gsm(gsm: str, text: str) -> tuple[dict, list[dict]]:
    fields = parse_soft(text)
    record: dict[str, Any] = {"gsm_accession": gsm}
    for column, key in GSM_TEXT_FIELDS.items():
        if key == "Sample_supplementary_file":
            # GEO numbers these keys (`_file_1`, `_file_2`, ...) rather than
            # repeating one key, so an exact lookup finds nothing.
            values = [
                v
                for name, vals in fields.items()
                if name.startswith("Sample_supplementary_file")
                for v in vals
                if v.lower() != "none supplied"
            ]
            record[column] = join_unique(values, sep="; ", limit=6)
            record["geo_n_supplementary_files"] = len(values)
            continue
        record[column] = join_unique(fields.get(key, []), sep=" || ")
    record["geo_n_characteristics"] = len(fields.get("Sample_characteristics_ch1", []))

    attributes = []
    for raw_key, value in split_characteristics(fields.get("Sample_characteristics_ch1", [])):
        if not clean(value) and not raw_key:
            continue
        attributes.append({
            "gsm_accession": gsm,
            "source": "geo_characteristics",
            "raw_key": raw_key,
            "harmonized_name": "",
            "canonical_key": canonical_key(raw_key) if raw_key else "unkeyed_characteristic",
            "value": clean(value),
        })
    return record, attributes


def parse_gse(gse: str, text: str) -> dict:
    fields = parse_soft(text)
    record: dict[str, Any] = {"gse_accession": gse}
    for column, key in GSE_TEXT_FIELDS.items():
        values = fields.get(key, [])
        if column == "gse_n_samples":
            record[column] = len(values)
        elif column in ("gse_contributors", "gse_relations", "gse_pubmed_id"):
            record[column] = join_unique([v.replace(",,", " ").replace(",", " ") if column == "gse_contributors"
                                          else v for v in values], sep="; ")
        else:
            record[column] = join_unique(values, sep=" || ")
    return record


# --------------------------------------------------------------------------
# PubMed
# --------------------------------------------------------------------------


def fetch_pubmed(client: NCBIClient, pmids: list[str]) -> pd.DataFrame:
    PUBMED_DIR.mkdir(parents=True, exist_ok=True)
    todo = [p for p in pmids if not (PUBMED_DIR / f"{p}.xml").exists()]
    log(f"  PubMed: {len(pmids) - len(todo)} cached, {len(todo)} to fetch")
    for batch in chunked(todo, PUBMED_BATCH):
        resp = client.post("esummary", {"db": "pubmed", "id": ",".join(batch), "retmode": "xml"})
        try:
            root = ET.fromstring(resp.text)
        except ET.ParseError as exc:
            log(f"  PubMed: unparseable response ({exc}); skipped")
            continue
        for docsum in root.iter("DocSum"):
            pmid = docsum.findtext("Id", "").strip()
            if pmid:
                (PUBMED_DIR / f"{pmid}.xml").write_text(
                    ET.tostring(docsum, encoding="unicode"), encoding="utf-8"
                )

    rows = []
    for pmid in pmids:
        path = PUBMED_DIR / f"{pmid}.xml"
        if not path.exists():
            rows.append({"pubmed_id": pmid})
            continue
        docsum = ET.fromstring(path.read_text(encoding="utf-8"))
        items = {i.get("Name"): i for i in docsum.findall("Item")}

        def text_of(name: str) -> str:
            node = items.get(name)
            return clean(node.text) if node is not None else ""

        authors = []
        author_list = items.get("AuthorList")
        if author_list is not None:
            authors = [clean(a.text) for a in author_list.findall("Item")]
        doi = ""
        article_ids = items.get("ArticleIds")
        if article_ids is not None:
            for sub in article_ids.findall("Item"):
                if sub.get("Name") == "doi":
                    doi = clean(sub.text)
        rows.append({
            "pubmed_id": pmid,
            "pubmed_title": text_of("Title"),
            "pubmed_journal": text_of("Source"),
            "pubmed_pubdate": text_of("PubDate"),
            "pubmed_year": (text_of("PubDate") or "")[:4],
            "pubmed_volume": text_of("Volume"),
            "pubmed_pages": text_of("Pages"),
            "pubmed_doi": doi,
            "pubmed_first_author": authors[0] if authors else "",
            "pubmed_last_author": authors[-1] if len(authors) > 1 else "",
            "pubmed_n_authors": len(authors),
            "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


def widen_attributes(long: pd.DataFrame, source: str, prefix: str, index: str) -> pd.DataFrame:
    """Long attribute rows -> one column per canonical key for a single source."""
    subset = long[(long["source"] == source) & (long["canonical_key"] != "")]
    if subset.empty:
        return pd.DataFrame(columns=[index])
    grouped = (
        subset.groupby([index, "canonical_key"])["value"]
        .apply(lambda s: join_unique(s))
        .unstack("canonical_key")
    )
    grouped.columns = [f"{prefix}{col}" for col in grouped.columns]
    return grouped.reset_index()


def curate_headline(long: pd.DataFrame, srx_order: list[str]) -> pd.DataFrame:
    """Coalesce each headline dimension across sources, recording which one won."""
    by_srx: dict[str, dict[str, list[tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for row in long.itertuples(index=False):
        value = clean(row.value)
        if value and row.canonical_key:
            by_srx[row.srx_accession][row.canonical_key].append((row.source, value))

    records = []
    for srx in srx_order:
        record: dict[str, Any] = {"srx_accession": srx}
        provenance = []
        for key in HEADLINE_KEYS:
            candidates = by_srx.get(srx, {}).get(key, [])
            chosen = ""
            chosen_source = ""
            for source in ATTR_SOURCE_PRIORITY:
                values = [v for s, v in candidates if s == source]
                if values:
                    chosen, chosen_source = join_unique(values), source
                    break
            if not chosen and candidates:
                chosen, chosen_source = join_unique(v for _, v in candidates), candidates[0][0]
            record[f"attr_{key}"] = chosen
            if chosen:
                provenance.append(f"{key}={chosen_source}")
        record["attr_age_or_dev_stage"] = join_unique(
            record[f"attr_{key}"] for key in AGE_LIKE_KEYS
        )
        record["attr_age_or_dev_stage_key"] = "; ".join(
            key for key in AGE_LIKE_KEYS if record[f"attr_{key}"]
        )
        record["attr_sources"] = "; ".join(provenance)
        record["attr_n_headline_filled"] = sum(1 for key in HEADLINE_KEYS if record[f"attr_{key}"])
        records.append(record)
    return pd.DataFrame(records)


def derive_protocol_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Keyword-level readouts of the dissociation / chemistry / pipeline prose."""
    prep_text_cols = [
        "geo_extract_protocol", "geo_growth_protocol", "geo_treatment_protocol",
        "sra_library_construction_protocol", "sra_design_description",
        "geo_library_construction_protocol",
    ]
    processing_cols = ["geo_data_processing"]

    def concat(columns: list[str]) -> pd.Series:
        present = [c for c in columns if c in frame.columns]
        if not present:
            return pd.Series([""] * len(frame), index=frame.index)
        # Skip empty fields rather than padding with separators, so the character
        # counts below are the real amount of prose a reader would get.
        return frame[present].fillna("").apply(
            lambda row: " ".join(clean(v) for v in row if clean(v)), axis=1
        )

    prep_text = concat(prep_text_cols)
    proc_text = concat(processing_cols)
    # Aligner names sometimes only appear in the library protocol, so search both.
    all_text = (prep_text + " " + proc_text).str.strip()

    out = pd.DataFrame(index=frame.index)
    out["protocol_text_chars"] = prep_text.str.len()
    out["processing_text_chars"] = proc_text.str.len()

    agents = prep_text.map(lambda t: keyword_hits(t, DISSOCIATION_AGENTS))
    out["prep_dissociation_agents"] = [a[0] for a in agents]
    out["prep_dissociation_agents_evidence"] = [a[1] for a in agents]

    for label, pattern in (
        ("prep_nuclei", NUCLEI_PATTERN),
        ("prep_cell_sorting", SORTING_PATTERN),
        ("prep_multiplexing", MULTIPLEX_PATTERN),
        ("prep_fixation", FIXATION_PATTERN),
    ):
        hits = prep_text.map(lambda t, p=pattern: pattern_hits(t, p))
        out[f"{label}_keyword_hit"] = [h[0] for h in hits]
        out[f"{label}_evidence"] = [h[1] for h in hits]

    chem = prep_text.map(tenx_chemistry)
    out["tenx_chemistry_version_text"] = [c[0] for c in chem]
    out["tenx_chemistry_evidence"] = [c[1] for c in chem]
    out["tenx_kit_mentions"] = prep_text.map(
        lambda t: join_unique((m.group(0) for m in TENX_KIT_PATTERN.finditer(t)), sep="; ", limit=4)
    )

    aligners = all_text.map(lambda t: keyword_hits(t, ALIGNER_PATTERNS))
    out["pipeline_aligners"] = [a[0] for a in aligners]
    out["pipeline_aligner_versions"] = all_text.map(lambda t: tool_versions(t, ALIGNER_PATTERNS))
    downstream = all_text.map(lambda t: keyword_hits(t, DOWNSTREAM_PATTERNS))
    out["pipeline_downstream_tools"] = [d[0] for d in downstream]
    out["pipeline_downstream_versions"] = all_text.map(lambda t: tool_versions(t, DOWNSTREAM_PATTERNS))
    out["pipeline_reference_genome_mentions"] = all_text.map(
        lambda t: join_unique((m.group(0) for m in REFERENCE_PATTERN.finditer(t)), sep="; ", limit=5)
    )
    return out


def build_column_dictionary(frame: pd.DataFrame, sources: dict[str, str],
                            descriptions: dict[str, str]) -> pd.DataFrame:
    rows = []
    total = len(frame)
    for position, column in enumerate(frame.columns, 1):
        series = frame[column]
        filled = int(series.map(is_filled).sum())
        values = series.map(clean)
        non_empty = values[values != ""]
        rows.append({
            "position": position,
            "column": column,
            "source": sources.get(column, "unclassified"),
            "description": descriptions.get(column, ""),
            "dtype": str(series.dtype),
            "n_filled": filled,
            "n_missing": total - filled,
            "fill_rate": round(filled / total, 4) if total else 0.0,
            "n_unique": int(non_empty.nunique()),
            "example_value": (non_empty.iloc[0][:300] if len(non_empty) else ""),
        })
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
        writer.book.loaded_theme = workbook_theme()
        for name, frame in sheets.items():
            safe = frame.copy()
            for col in safe.columns:
                if safe[col].dtype == object:
                    safe[col] = safe[col].map(
                        lambda v: v if not isinstance(v, str) else v.replace("\x00", "")[:32000]
                    )
            safe.to_excel(writer, sheet_name=name[:31], index=False)
            autosize(writer, name[:31], safe)


def main() -> None:
    ensure_dirs()
    for directory in (SRA_XML_DIR, BIOSAMPLE_XML_DIR, PUBMED_DIR, GEO_CACHE):
        directory.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(
        require(DATA_PROCESSED / "inner_ear_samples.csv", "scripts/06_build_report.py"),
        encoding="utf-8-sig",
        low_memory=False,
    )
    base_columns = list(base.columns)
    srx_order = base["srx_accession"].tolist()
    log(f"base table: {len(base)} samples, {len(base_columns)} columns, "
        f"{base['study_accession'].nunique()} studies")

    client = NCBIClient()
    log(f"NCBI throttle: {1 / client.min_interval:.1f} req/s "
        f"({'with' if client.api_key else 'no'} NCBI_API_KEY)")

    # ---- SRA -------------------------------------------------------------
    log("SRA experiment XML")
    fetch_sra_xml(client, srx_order)
    sra_fields, sra_attrs, sra_runs = [], [], []
    for srx in srx_order:
        path = SRA_XML_DIR / f"{srx}.xml"
        if not path.exists():
            log(f"  SRA XML missing for {srx}")
            continue
        fields, attributes, runs = parse_sra_package(path)
        sra_fields.append(fields)
        sra_attrs.extend(attributes)
        sra_runs.extend(runs)
    sra = pd.DataFrame(sra_fields)
    runs_long = pd.DataFrame(sra_runs)
    log(f"  parsed {len(sra)} experiments, {len(runs_long)} runs, {len(sra_attrs)} attribute pairs")

    run_agg = (
        runs_long.groupby("srx_accession")
        .agg(
            sra_n_runs=("run_accession", "nunique"),
            sra_run_accessions=("run_accession", lambda s: join_unique(s, sep="; ", limit=8)),
            sra_total_spots=("total_spots", "sum"),
            sra_total_bases=("total_bases", "sum"),
            sra_total_size_bytes=("size_bytes", "sum"),
            sra_first_published=("published", "min"),
            sra_reads_per_spot=("n_reads_per_spot", lambda s: join_unique(s, sep="; ")),
            sra_read_avg_lengths=("read_avg_lengths", lambda s: join_unique(s, sep=" || ", limit=3)),
            sra_original_fastq_names=("original_filenames", lambda s: join_unique(s, sep="; ", limit=4)),
        )
        .reset_index()
    ) if not runs_long.empty else pd.DataFrame(columns=["srx_accession"])

    # ---- BioSample -------------------------------------------------------
    log("BioSample XML")
    samn_list = [s for s in base["biosample"].map(clean).tolist() if s]
    fetch_biosample_xml(client, sorted(set(samn_list)))
    bs_fields, bs_attrs = [], []
    for samn in sorted(set(samn_list)):
        path = BIOSAMPLE_XML_DIR / f"{samn}.xml"
        if not path.exists():
            log(f"  BioSample XML missing for {samn}")
            continue
        fields, attributes = parse_biosample(path)
        bs_fields.append(fields)
        bs_attrs.extend(attributes)
    biosample = pd.DataFrame(bs_fields)
    log(f"  parsed {len(biosample)} BioSamples, {len(bs_attrs)} attribute pairs")

    # ---- GEO -------------------------------------------------------------
    log("GEO SOFT")
    geo = GeoClient()
    gsm_list = [g for g in base["gsm_accession"].map(clean).tolist() if g]
    log(f"  GSM to fetch/read: {len(set(gsm_list))} (of {len(base)} samples)")
    gsm_fields, gsm_attrs = [], []
    for n, gsm in enumerate(sorted(set(gsm_list)), 1):
        text = geo.soft(gsm)
        if not text:
            continue
        record, attributes = parse_gsm(gsm, text)
        gsm_fields.append(record)
        gsm_attrs.extend(attributes)
        if n % 25 == 0 or n == len(set(gsm_list)):
            log(f"  GSM: {n}/{len(set(gsm_list))}")
    geo_samples = pd.DataFrame(gsm_fields)
    log(f"  parsed {len(geo_samples)} GSM records, {len(gsm_attrs)} characteristics")

    gse_list = sorted({g for g in base["gse_accession"].map(clean).tolist() if g})
    log(f"  GSE to fetch/read: {len(gse_list)}")
    gse_records = []
    for n, gse in enumerate(gse_list, 1):
        text = geo.soft(gse)
        if text:
            gse_records.append(parse_gse(gse, text))
        if n % 10 == 0 or n == len(gse_list):
            log(f"  GSE: {n}/{len(gse_list)}")
    gse_frame = pd.DataFrame(gse_records)
    log(f"  parsed {len(gse_frame)} GSE records")

    # ---- Attribute long table -------------------------------------------
    # One BioSample can back several experiments (a submitter who sequenced the
    # same biological sample more than once), so these are one-to-many.
    samn_to_srx: dict[str, list[str]] = defaultdict(list)
    for samn, srx in zip(base["biosample"].map(clean), base["srx_accession"]):
        if samn:
            samn_to_srx[samn].append(srx)
    gsm_to_srx: dict[str, list[str]] = defaultdict(list)
    for gsm, srx in zip(base["gsm_accession"].map(clean), base["srx_accession"]):
        if gsm:
            gsm_to_srx[gsm].append(srx)
    shared = {k: v for k, v in samn_to_srx.items() if len(v) > 1}
    if shared:
        log(f"  {len(shared)} BioSample(s) back more than one experiment: "
            + "; ".join(f"{k}->{len(v)}" for k, v in shared.items()))

    long_rows = []
    for row in bs_attrs:
        for srx in samn_to_srx.get(row["biosample"], []):
            long_rows.append({**row, "srx_accession": srx})
    for row in gsm_attrs:
        for srx in gsm_to_srx.get(row["gsm_accession"], []):
            long_rows.append({**row, "srx_accession": srx})
    long_rows.extend(sra_attrs)
    long = pd.DataFrame(long_rows)
    for column in ("srx_accession", "source", "raw_key", "harmonized_name", "display_name",
                   "canonical_key", "value", "biosample", "gsm_accession"):
        if column not in long.columns:
            long[column] = ""
    long = long[["srx_accession", "biosample", "gsm_accession", "source", "raw_key",
                 "harmonized_name", "display_name", "canonical_key", "value"]].fillna("")
    long["value_is_placeholder"] = long["value"].map(lambda v: not is_filled(v))
    long = long.sort_values(["srx_accession", "source", "canonical_key"]).reset_index(drop=True)
    log(f"attribute long table: {len(long)} rows, "
        f"{long['raw_key'].nunique()} distinct submitter keys -> "
        f"{long['canonical_key'].nunique()} canonical keys")

    # ---- Wide blocks -----------------------------------------------------
    bs_wide = widen_attributes(long, "biosample", "biosample_attr_", "srx_accession")
    geo_wide = widen_attributes(long, "geo_characteristics", "geo_char_", "srx_accession")
    curated = curate_headline(long, srx_order)
    log(f"  biosample attribute columns: {max(len(bs_wide.columns) - 1, 0)}")
    log(f"  GEO characteristic columns : {max(len(geo_wide.columns) - 1, 0)}")

    # ---- Study level -----------------------------------------------------
    study_pmids = {}
    for row in sra.itertuples(index=False):
        for pmid in str(row.sra_study_pubmed_ids or "").split("; "):
            if pmid.strip().isdigit():
                study_pmids.setdefault(row.sra_study_accession, set()).add(pmid.strip())
    gse_pmid_map = {}
    for row in gse_frame.itertuples(index=False) if not gse_frame.empty else []:
        pmids = {p.strip() for p in str(row.gse_pubmed_id or "").split("; ") if p.strip().isdigit()}
        gse_pmid_map[row.gse_accession] = pmids

    log("PubMed")
    all_pmids = sorted({p for s in study_pmids.values() for p in s} |
                       {p for s in gse_pmid_map.values() for p in s})
    pubmed = fetch_pubmed(client, all_pmids) if all_pmids else pd.DataFrame(columns=["pubmed_id"])
    log(f"  {len(pubmed)} citations for {len(all_pmids)} PubMed IDs")

    studies = (
        base.groupby("study_accession", as_index=False)
        .agg(
            n_samples=("srx_accession", "nunique"),
            organisms=("organism", lambda s: join_unique(s, sep="; ")),
            # One GSE per study in this set; the `all_gse` column would reveal a
            # study that ever mapped to more than one series.
            gse_accession=("gse_accession", lambda s: (join_unique(s, sep="; ").split("; ") or [""])[0]),
            all_gse_accessions=("gse_accession", lambda s: join_unique(s, sep="; ")),
            gse_title=("gse_title", "first"),
            study_title=("study_title", "first"),
            bioproject=("bioproject", lambda s: join_unique(s, sep="; ")),
            mapped_regions=("mapped_region", lambda s: join_unique(s, sep="; ")),
            sample_kinds=("sample_kind", lambda s: join_unique(s, sep="; ")),
            total_cells=("obs_count", "sum"),
        )
    )
    sra_study_cols = ["sra_study_accession", "sra_study_abstract", "sra_study_type",
                      "sra_center_name", "sra_center_country", "sra_contact_name"]
    sra_studies = (
        sra[sra_study_cols].drop_duplicates("sra_study_accession")
        .rename(columns={"sra_study_accession": "study_accession"})
    )
    studies = studies.merge(sra_studies, on="study_accession", how="left")
    if not gse_frame.empty:
        studies = studies.merge(gse_frame, on="gse_accession", how="left")
    studies["pubmed_id"] = studies.apply(
        lambda r: join_unique(
            sorted(study_pmids.get(r["study_accession"], set()) |
                   gse_pmid_map.get(r["gse_accession"], set())),
            sep="; ",
        ),
        axis=1,
    )
    if not pubmed.empty:
        first_pmid = studies["pubmed_id"].map(lambda v: v.split("; ")[0] if v else "")
        studies = studies.assign(_pmid=first_pmid).merge(
            pubmed.rename(columns={"pubmed_id": "_pmid"}), on="_pmid", how="left"
        ).drop(columns=["_pmid"])
    studies = studies.sort_values("n_samples", ascending=False).reset_index(drop=True)
    log(f"studies: {len(studies)} rows, {int(studies['pubmed_id'].map(is_filled).sum())} with a PubMed ID")

    # ---- Assemble the wide table ----------------------------------------
    full = base.copy()
    merges = [
        (sra.drop(columns=["sra_study_pubmed_ids"], errors="ignore"), "srx_accession"),
        (run_agg, "srx_accession"),
        (bs_wide, "srx_accession"),
        (geo_wide, "srx_accession"),
        (curated, "srx_accession"),
    ]
    for frame, key in merges:
        if frame is not None and not frame.empty:
            full = full.merge(frame, on=key, how="left")

    if not biosample.empty:
        full["_samn"] = full["biosample"].map(clean)
        full = full.merge(
            biosample.rename(columns={"biosample": "_samn"}), on="_samn", how="left"
        ).drop(columns=["_samn"])
    if not geo_samples.empty:
        full["_gsm"] = full["gsm_accession"].map(clean)
        full = full.merge(
            geo_samples.rename(columns={"gsm_accession": "_gsm"}), on="_gsm", how="left"
        ).drop(columns=["_gsm"])

    # Study-level context repeated onto every sample of the study.
    study_context = studies[[
        "study_accession", "sra_study_abstract", "gse_overall_design", "gse_summary",
        "pubmed_id", "pubmed_title", "pubmed_journal", "pubmed_year", "pubmed_doi",
        "pubmed_first_author", "pubmed_last_author", "pubmed_url", "gse_n_samples",
    ]].copy()
    study_context = study_context.rename(columns={
        "gse_overall_design": "study_gse_overall_design",
        "gse_summary": "study_gse_summary",
        "sra_study_abstract": "study_sra_abstract",
        "pubmed_id": "study_pubmed_id",
        "pubmed_title": "study_pubmed_title",
        "pubmed_journal": "study_pubmed_journal",
        "pubmed_year": "study_pubmed_year",
        "pubmed_doi": "study_pubmed_doi",
        "pubmed_first_author": "study_pubmed_first_author",
        "pubmed_last_author": "study_pubmed_last_author",
        "pubmed_url": "study_pubmed_url",
        "gse_n_samples": "study_gse_n_samples",
    })
    full = full.drop(columns=["sra_study_abstract"], errors="ignore").merge(
        study_context, on="study_accession", how="left"
    )

    full = pd.concat([full, derive_protocol_features(full)], axis=1)
    for column in full.columns:
        if full[column].dtype == object:
            full[column] = full[column].fillna("")

    # Original 43 columns keep their order and content; new columns follow.
    new_columns = [c for c in full.columns if c not in base_columns]
    full = full[base_columns + new_columns]
    log(f"full table: {len(full)} rows, {len(full.columns)} columns "
        f"({len(base_columns)} original + {len(new_columns)} new)")

    # ---- Validation ------------------------------------------------------
    problems = []
    if len(full) != len(base):
        problems.append(f"row count changed: {len(base)} -> {len(full)}")
    if full["srx_accession"].duplicated().any():
        problems.append("duplicate srx_accession in the full table")
    if set(full["srx_accession"]) != set(base["srx_accession"]):
        problems.append("sample set differs from inner_ear_samples.csv")
    for column in base_columns:
        left = base[column].fillna("").astype(str).tolist()
        right = full[column].fillna("").astype(str).tolist()
        if left != right:
            problems.append(f"original column altered: {column}")
    if problems:
        for problem in problems:
            log(f"  VALIDATION FAILED: {problem}")
        raise SystemExit("validation failed; nothing written")
    log("validation: 141-row shape, unique key, identical sample set, original columns intact")

    # ---- Sheets ----------------------------------------------------------
    sources = {}
    for column in full.columns:
        if column in base_columns:
            sources[column] = "inner_ear_samples.csv (scBaseCount + pipeline 01-07)"
        elif column.startswith("sra_"):
            sources[column] = "NCBI SRA efetch db=sra retmode=xml"
        elif column.startswith("biosample_attr_"):
            sources[column] = "NCBI BioSample attribute (submitter key, normalised)"
        elif column.startswith("biosample_"):
            sources[column] = "NCBI BioSample efetch db=biosample retmode=xml"
        elif column.startswith("geo_char_"):
            sources[column] = "GEO GSM !Sample_characteristics_ch1 (normalised key)"
        elif column.startswith("geo_"):
            sources[column] = "GEO GSM SOFT (acc.cgi targ=self form=text)"
        elif column.startswith("gse_"):
            sources[column] = "GEO GSE SOFT (acc.cgi targ=self form=text)"
        elif column.startswith("study_pubmed"):
            sources[column] = "NCBI PubMed esummary"
        elif column.startswith("study_"):
            sources[column] = "study-level GEO/SRA text, repeated onto each sample"
        elif column.startswith("attr_"):
            sources[column] = "curated: BioSample > GEO characteristics > SRA sample attribute"
        elif column.startswith(("prep_", "tenx_", "pipeline_", "protocol_", "processing_")):
            sources[column] = "regex keyword extraction from protocol free text"
        else:
            sources[column] = "derived"

    descriptions = {
        "sra_design_description": "Submitter's free-text experiment design description",
        "sra_library_construction_protocol": "Full library construction protocol text from SRA",
        "sra_spot_descriptor_reads": "Read layout from SPOT_DESCRIPTOR (index:class:type:base_coord)",
        "sra_read_avg_lengths": "Per-run average read length by read index, from RUN Statistics",
        "sra_reads_per_spot": "Number of reads per spot declared in RUN Statistics",
        "sra_original_fastq_names": "Original submitted FASTQ filenames (first 4)",
        "geo_extract_protocol": "GEO !Sample_extract_protocol_ch1: dissociation and library prep, verbatim",
        "geo_growth_protocol": "GEO !Sample_growth_protocol_ch1: animal husbandry / culture, verbatim",
        "geo_treatment_protocol": "GEO !Sample_treatment_protocol_ch1: perturbation, verbatim",
        "geo_data_processing": "GEO !Sample_data_processing: alignment and quantification, verbatim",
        "study_gse_overall_design": "GEO !Series_overall_design for the study",
        "study_gse_summary": "GEO !Series_summary for the study",
        "study_sra_abstract": "SRA STUDY_ABSTRACT for the study",
        "attr_sources": "Which source supplied each curated attr_* value",
        "attr_n_headline_filled": f"How many of the {len(HEADLINE_KEYS)} headline dimensions are populated",
        "attr_age_or_dev_stage": "attr_age and attr_dev_stage coalesced; the two vocabularies "
                                 "are used interchangeably across studies",
        "attr_age_or_dev_stage_key": "Which of age / dev_stage supplied attr_age_or_dev_stage",
        "prep_dissociation_agents": "Dissociation reagents named in the protocol text (keyword match)",
        "prep_dissociation_agents_evidence": "Literal matched substrings behind prep_dissociation_agents",
        "prep_nuclei_keyword_hit": "'yes' when the protocol uses single-nucleus vocabulary",
        "prep_cell_sorting_keyword_hit": "'yes' when the protocol mentions FACS/MACS sorting",
        "prep_multiplexing_keyword_hit": "'yes' when the protocol mentions hashing/CellPlex/demultiplexing",
        "prep_fixation_keyword_hit": "'yes' when the protocol mentions methanol/PFA/FFPE fixation",
        "tenx_chemistry_version_text": "10x chemistry version tokens written in 10x context (e.g. v3.1)",
        "tenx_kit_mentions": "Literal 10x kit / chip / part-number mentions",
        "pipeline_aligners": "Alignment or quantification tools named (keyword match)",
        "pipeline_aligner_versions": "Aligner names with an explicit version number",
        "pipeline_downstream_tools": "Downstream analysis tools named (keyword match)",
        "pipeline_reference_genome_mentions": "Reference genome / annotation builds named",
        "protocol_text_chars": "Total characters of preparation protocol text available",
        "processing_text_chars": "Total characters of data-processing text available",
    }
    for key in HEADLINE_KEYS:
        descriptions[f"attr_{key}"] = (
            f"Curated '{key}' for the sample, coalesced across BioSample / GEO / SRA attributes"
        )

    dictionary = build_column_dictionary(full, sources, descriptions)

    protocols = full[[
        c for c in [
            "srx_accession", "study_accession", "gse_accession", "gsm_accession", "biosample",
            "organism", "mapped_region", "sample_kind",
            "geo_growth_protocol", "geo_treatment_protocol", "geo_extract_protocol",
            "geo_library_construction_protocol", "sra_library_construction_protocol",
            "sra_design_description", "geo_data_processing",
            "prep_dissociation_agents", "prep_nuclei_keyword_hit", "prep_cell_sorting_keyword_hit",
            "prep_multiplexing_keyword_hit", "prep_fixation_keyword_hit",
            "tenx_chemistry_version_text", "tenx_kit_mentions",
            "pipeline_aligners", "pipeline_aligner_versions",
            "pipeline_reference_genome_mentions", "pipeline_downstream_tools",
            "protocol_text_chars", "processing_text_chars",
        ] if c in full.columns
    ]].copy()

    # ---- Write -----------------------------------------------------------
    csv_path = DATA_PROCESSED / "inner_ear_samples_full.csv"
    full.to_csv(csv_path, index=False, encoding="utf-8-sig")
    log(f"wrote {csv_path.name} ({csv_path.stat().st_size / 1e6:.1f} MB)")

    xlsx_path = DATA_PROCESSED / "inner_ear_samples_full.xlsx"
    write_excel(xlsx_path, {
        "samples_full": full,
        "column_dictionary": dictionary,
        "biosample_attributes_long": long,
        "processing_protocols": protocols,
        "studies": studies,
    })
    log(f"wrote {xlsx_path.name} ({xlsx_path.stat().st_size / 1e6:.1f} MB)")

    long.to_parquet(DATA_INTERIM / "sample_attributes_long.parquet", index=False)
    if not runs_long.empty:
        runs_long.to_parquet(DATA_INTERIM / "sra_runs_long.parquet", index=False)
    studies.to_parquet(DATA_INTERIM / "studies_enriched.parquet", index=False)
    log("wrote interim long tables")

    report = build_report(full, base_columns, dictionary, long, studies, runs_long)
    report_path = REPORTS_DIR / "sample_attributes.md"
    report_path.write_text(report, encoding="utf-8")
    log(f"wrote {report_path.relative_to(report_path.parents[1])}")


def build_report(full: pd.DataFrame, base_columns: list[str], dictionary: pd.DataFrame,
                 long: pd.DataFrame, studies: pd.DataFrame, runs_long: pd.DataFrame) -> str:
    return (
        "# Sample attributes\\n\\n"
        f"The enriched table contains {len(full):,} experiments and {len(full.columns):,} fields. "
        f"The starting sample sheet supplied {len(base_columns):,} fields. "
        f"The workbook includes {len(dictionary):,} dictionary entries, "
        f"{len(long):,} BioSample attribute rows and {len(studies):,} study records. "
        f"The run table contains {len(runs_long):,} entries.\\n"
    )


if __name__ == "__main__":
    main()
