"""Inner-ear text/ontology matcher shared by the filtering and cross-check steps."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from common import CONFIG_DIR

# Shared triage vocabulary, used both when judging scBaseCount's own annotations
# and when judging samples recovered through the SRA text search.

# Tissue wording that means the sequenced material is not inner ear at all.
OTHER_ORGAN = re.compile(
    r"\bblood\b|\bPBMC\w*|\bperipheral blood\b|\bbone marrow\b|\blymph node\b|\bspleen\b|\bthymus\b"
    r"|\bliver\b|\blung\b|\bkidney\b|\bheart\b|\bmuscle\b|\bskin\b|\bepiderm\w*|\bdermal\b|\bbreast\b"
    r"|\bcolon\b|\bintestin\w*|\bstomach\b|\bpancrea\w*|\bprostate\b|\bovar\w*|\btestis\b|\bplacent\w*"
    r"|retina\w*|choroid\w*|\bbrain\b|\bhippocampus\b|\bcortex\b|\bcortic\w*|\bthalam\w*|\bbrainstem\b"
    r"|\btrachea\w*|\baqueous humor\b|\blamina propria\b|\bfibroblast\w*|\bmicroglia\b|\btumor\b|\btumour\b"
    r"|\bPDAC\b|\bmelanoma\b|\bleukemia\b|\bcarcinoma\b|\bmesothelioma\b|\bauricular nerve\b",
    re.I,
)
# Placeholder values SRAgent writes when it could not determine a field.
PLACEHOLDER = re.compile(
    r"^(?:unsure|unknown|other|n/?a|nan|healthy|normal|control|no perturbation"
    r"|none(?:\s+(?:reported|specified))?(?:\s*\(.*\))?"
    r"|not\s+(?:specified|reported|applicable|available)(?:\s*\(.*\))?)$",
    re.I,
)
# Allen Brain Atlas region-code strings ("TH - MG-SPFp-PP-POL-SGN-PoT-PIL", "AUD-TEa-PERI-ECT").
ALLEN_REGION_CODE = re.compile(r"^(?:TH|AUD|CTX|HPF|MB|HY|CB|OLF|STR|PAL|Isocortex)\s*[-\u2013]", re.I)
BARE_AUDITORY = re.compile(r"^(?:AUD\b.*|auditory)$", re.I)
# Bare "ear" in mouse work almost always means pinna skin.
BARE_EAR = re.compile(r"^\s*ears?(?:\s+tissues?)?\s*$", re.I)
# Wording that suggests a genuine in-vitro inner-ear model even when the
# anatomical term only shows up in the perturbation or cell-line field.
INVITRO_EAR_MODEL = re.compile(
    r"\borganoid\w*|\biPSC\b|\bhiPSC\b|\bESC\b|\bpluripotent\b|\bsensory epitheli\w*|\bprogenitor\w*", re.I
)
OTIC_INTENT = re.compile(
    r"\botic (?:differentiation|induction|lineage|specification|progenitor\w*|vesicle|placode)\b"
    r"|\binner[- ]ear\b|\bcochlea\w*|\butricl\w*|\botocyst\w*",
    re.I,
)
VESTIBULAR_TUMOR = re.compile(r"\bvestibular schwannoma\b|\bacoustic neuroma\b", re.I)
# Efferent / afferent projections that sit in the brainstem even though the
# study is framed around the cochlea.
CENTRAL_AUDITORY_STUDY = re.compile(
    r"\bolivocochlear\b|\bcochlear nucle\w*|\bauditory cort\w*|\bauditory brainstem\b|\binferior colliculus\b"
    r"|\bsuperior oliv\w*|\bmedial geniculate\b|\bvestibular nucle\w*",
    re.I,
)


@dataclass
class Hit:
    tier: str            # "A" (anatomical lexicon) or "B" (ambiguous lexicon)
    rule: str
    region: str
    field: str
    evidence: str
    start: int
    end: int
    strength: str = "weak"   # "strong" only for the tissue field / cell-line rules
    context_vetoed: bool = False
    vetoed_by: str = ""

    def render(self) -> str:
        flag = f" [context:{self.vetoed_by}]" if self.context_vetoed else ""
        return f"{self.field}='{self.evidence}'({self.rule}){flag}"


@dataclass
class MatchResult:
    hits: list[Hit] = field(default_factory=list)
    span_vetoed: list[str] = field(default_factory=list)

    @property
    def matched(self) -> bool:
        return bool(self.hits)

    def accepted(self) -> list[Hit]:
        """Hits strong enough to auto-accept the sample."""
        return [h for h in self.hits if h.tier == "A" and h.strength == "strong" and not h.context_vetoed]

    def tier(self) -> str:
        return "A" if self.accepted() else "B"

    def regions(self, order: list[str]) -> list[str]:
        pool = self.accepted() or [h for h in self.hits if h.tier == "A"] or self.hits
        seen = {h.region for h in pool}
        ranked = [r for r in order if r in seen]
        ranked += sorted(seen - set(ranked))
        return ranked

    def evidence(self, limit: int = 8) -> str:
        return "; ".join(h.render() for h in self.hits[:limit])

    def context_flags(self) -> str:
        return "; ".join(sorted({h.vetoed_by for h in self.hits if h.context_vetoed}))

    def review_reason(self) -> str:
        """Why this sample could not be auto-accepted."""
        if self.accepted():
            return ""
        reasons = []
        anat = [h for h in self.hits if h.tier == "A"]
        if anat:
            ctx = {h.vetoed_by for h in anat if h.context_vetoed and h.vetoed_by}
            if ctx:
                reasons.append("context_veto:" + ",".join(sorted(ctx)))
            weak_fields = sorted({h.field for h in anat if h.strength == "weak"})
            if weak_fields:
                if weak_fields == ["tissue_ontology_term_id"]:
                    reasons.append("ontology_id_only")
                else:
                    reasons.append("weak_field_only:" + ",".join(weak_fields))
        else:
            reasons.append("ambiguous_keyword_only")
            ctx = {h.vetoed_by for h in self.hits if h.context_vetoed and h.vetoed_by}
            if ctx:
                reasons.append("context_veto:" + ",".join(sorted(ctx)))
        return "; ".join(reasons)

    def droppable(self) -> bool:
        """Only ambiguous keywords survived and every one of them is context-vetoed."""
        if self.accepted():
            return False
        if any(h.tier == "A" for h in self.hits):
            return False
        return bool(self.hits) and all(h.context_vetoed for h in self.hits)


class InnerEarMatcher:
    def __init__(self, config_dir: Path = CONFIG_DIR) -> None:
        with open(config_dir / "inner_ear_terms.yaml", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        with open(config_dir / "uberon_inner_ear_terms.json", encoding="utf-8") as fh:
            onto = json.load(fh)

        self.cfg = cfg
        self.region_order: list[str] = cfg["region_order"]
        self.search_fields: list[str] = cfg["search_fields"]
        self.strong_fields: set[str] = set(cfg.get("strong_fields", ["tissue"]))
        self.strong_rules: set[str] = set(cfg.get("strong_rules", []))
        self.onto_blocklist: dict[str, str] = cfg.get("ontology_blocklist", {}) or {}
        self.onto_veto_ids: dict[str, str] = cfg.get("ontology_veto_ids", {}) or {}

        self.tier_a = [(r["name"], re.compile(r["regex"], re.I), r["region"]) for r in cfg["tier_a"]]
        self.tier_b = [(r["name"], re.compile(r["regex"], re.I), r["region"]) for r in cfg["tier_b"]]
        self.span_excl = [
            (r["name"], re.compile(r["regex"], re.I)) for r in cfg["exclusions"] if r.get("mode", "span") == "span"
        ]
        self.ctx_excl = [
            (r["name"], re.compile(r["regex"], re.I)) for r in cfg["exclusions"] if r.get("mode") == "context"
        ]
        self.kind_pats = [(r["kind"], re.compile(r["regex"], re.I)) for r in cfg["sample_kind_patterns"]]

        # Ontology IDs -> region, derived by running the Tier A lexicon on the term label.
        self.onto_region: dict[str, str] = {}
        self.onto_label: dict[str, str] = {}
        for term in onto["terms"]:
            oid, label = term["obo_id"], term.get("label") or ""
            if oid in self.onto_blocklist:
                continue
            self.onto_label[oid] = label
            region = "inner_ear_unspecified"
            for name, pat, reg in self.tier_a:
                if pat.search(label):
                    region = reg
                    break
            self.onto_region[oid] = region
        self.onto_ids = set(self.onto_region)

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _clean(value: object) -> str:
        if value is None:
            return ""
        text = str(value).strip()
        return "" if text.lower() in ("nan", "none", "null", "na", "n/a", "unknown", "not applicable") else text

    def _span_veto_ranges(self, text: str) -> list[tuple[int, int, str]]:
        out = []
        for name, pat in self.span_excl:
            for m in pat.finditer(text):
                out.append((m.start(), m.end(), name))
        return out

    def _context_veto(self, text: str) -> str:
        fired = [name for name, pat in self.ctx_excl if pat.search(text)]
        return "; ".join(fired)

    # -- public API -------------------------------------------------------
    def _strength(self, field_name: str, rule: str) -> str:
        if field_name in self.strong_fields or rule in self.strong_rules:
            return "strong"
        return "weak"

    def match_text(self, text: str, field_name: str, extra_context: str = "") -> tuple[list[Hit], list[str]]:
        text = self._clean(text)
        if not text:
            return [], []
        vetoes = self._span_veto_ranges(text)
        ctx = "; ".join(x for x in (self._context_veto(text), extra_context) if x)
        hits: list[Hit] = []
        vetoed: list[str] = []
        for tier, rules in (("A", self.tier_a), ("B", self.tier_b)):
            for name, pat, region in rules:
                for m in pat.finditer(text):
                    blocker = next(
                        (vname for vstart, vend, vname in vetoes if m.start() < vend and vstart < m.end()),
                        None,
                    )
                    if blocker:
                        vetoed.append(f"{field_name}='{m.group(0)}'({name}) blocked by {blocker}")
                        continue
                    hits.append(
                        Hit(
                            tier=tier,
                            rule=name,
                            region=region,
                            field=field_name,
                            evidence=m.group(0),
                            start=m.start(),
                            end=m.end(),
                            strength=self._strength(field_name, name),
                            context_vetoed=bool(ctx),
                            vetoed_by=ctx,
                        )
                    )
        return hits, vetoed

    def _ontology_tokens(self, value: object) -> list[str]:
        text = self._clean(value)
        return [t.strip() for t in re.split(r"[;,|\s]+", text) if t.strip()] if text else []

    def ontology_counter_signal(self, record: dict) -> str:
        """Central-auditory / retinal ontology IDs, only when no inner-ear ID is present."""
        tokens = self._ontology_tokens(record.get("tissue_ontology_term_id"))
        if not tokens or any(t in self.onto_ids for t in tokens):
            return ""
        fired = [self.onto_veto_ids[t] for t in tokens if t in self.onto_veto_ids]
        return "ontology:" + "; ".join(fired) if fired else ""

    def match_ontology(self, value: object, field_name: str) -> list[Hit]:
        hits = []
        for token in self._ontology_tokens(value):
            if token in self.onto_ids:
                hits.append(
                    Hit(
                        tier="A",
                        rule=f"ontology:{self.onto_label.get(token, '')}",
                        region=self.onto_region[token],
                        field=field_name,
                        evidence=token,
                        start=0,
                        end=len(token),
                        strength=self._strength(field_name, "ontology"),
                    )
                )
        return hits

    def match_record(self, record: dict, fields: list[str] | None = None) -> MatchResult:
        result = MatchResult()
        counter = self.ontology_counter_signal(record)
        for name in fields or self.search_fields:
            if name not in record:
                continue
            value = record[name]
            if name.endswith("ontology_term_id"):
                result.hits.extend(self.match_ontology(value, name))
                continue
            hits, vetoed = self.match_text(value, name, extra_context=counter)
            result.hits.extend(hits)
            result.span_vetoed.extend(vetoed)
        return result

    def sample_kind(self, record: dict, fields: tuple[str, ...] = ("tissue", "cell_line", "perturbation")) -> str:
        text = " | ".join(self._clean(record.get(f)) for f in fields)
        kinds = [kind for kind, pat in self.kind_pats if pat.search(text)]
        return "; ".join(dict.fromkeys(kinds)) if kinds else "primary_tissue"

    def raw_keyword_probe(self, text: str) -> bool:
        """True when any lexicon pattern matches, ignoring all veto rules."""
        text = self._clean(text)
        if not text:
            return False
        return any(pat.search(text) for _, pat, _ in self.tier_a + self.tier_b)
