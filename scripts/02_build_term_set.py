"""Build the inner-ear term set used for filtering.

Two sources are combined:
  1. Uberon/CL terms expanded recursively from anatomical roots via the EBI OLS4
     API (ontology IDs plus labels and synonyms).
  2. A curated regex lexicon split into Tier A (auto-accept, anatomical) and
     Tier B (ambiguous, goes to manual review), plus two kinds of veto rules.

Veto rules exist because the free-text `tissue` field is full of look-alikes:
"cortical"/"cortex" next to "Corti", "atherosclerotic"/"amniotic" ending in
"otic", placental "labyrinth", auditory cortex, hindbrain vestibular neurons.

  span    - drops only the hits whose characters sit inside the vetoed phrase
            (e.g. "cochlear" inside "dorsal cochlear nucleus")
  context - the whole field value is suspect, so Tier A hits are downgraded to
            the review queue instead of being accepted silently
            (e.g. "hindbrain vestibular neurons")

Outputs
  config/uberon_inner_ear_terms.json   regenerated on every run
  config/inner_ear_terms.yaml          created once, then hand-editable
"""

from __future__ import annotations

import json
import urllib.parse

import yaml

from common import CONFIG_DIR, ensure_dirs, log, make_session

# Roots are pinned by ID: OLS4 exact-label search is unreliable, and Uberon's
# primary label for the inner ear is "internal ear" ("inner ear" is a synonym).
OLS_ROOT_IDS = [
    "UBERON:0001846",  # internal ear (= inner ear)
    "UBERON:0001849",  # membranous labyrinth
    "UBERON:0003051",  # ear vesicle (= otic vesicle)
    "UBERON:0003069",  # otic placode
    "UBERON:0006273",  # otic pit
]

# Region priority: earlier entries win when one sample matches several regions.
REGION_ORDER = [
    "organ_of_Corti",
    "spiral_ganglion",
    "stria_vascularis",
    "cochlea",
    "otic_development",
    "vestibular",
    "inner_ear_unspecified",
    "inner_ear_cell_line",
    "hearing_disease",
    "ambiguous",
]

TIER_A = [
    {"name": "cochlea", "regex": r"\bcochlea\w*", "region": "cochlea"},
    {"name": "cochlear_duct", "regex": r"\bcochlear duct\b|\bscala (?:media|tympani|vestibuli)\b", "region": "cochlea"},
    {
        "name": "cochlear_microstructure",
        "regex": r"\bbasilar membrane\b|\btectorial membrane\b|\bmodiolus\b|\breissner'?s? membrane\b"
                 r"|\bvestibular membrane\b|\bspiral limbus\b|\bspiral prominence\b|\bhelicotrema\b"
                 r"|\bk(?:o|\u00f6)lliker'?s? organ\b|\bgreater epithelial ridge\b|\blesser epithelial ridge\b"
                 r"|\bround window\b|\boval window\b",
        "region": "cochlea",
    },
    {
        "name": "organ_of_corti",
        "regex": r"\borgan of corti\b|\bcorti'?s organ\b|\bspiral organ\b|\bcorti\b|\bcochlear sensory epitheli\w*",
        "region": "organ_of_Corti",
    },
    {
        "name": "spiral_ganglion",
        "regex": r"\bspiral ganglio\w*|\bcochlear ganglio\w*|\bauditory nerve\b|\bcochlear nerve\b"
                 r"|\bstatoacoustic ganglio\w*",
        "region": "spiral_ganglion",
    },
    {
        "name": "stria_vascularis",
        "regex": r"\bstria vascularis\b|\bstrial\b|\bspiral ligament\b|\blateral wall of (?:the )?cochlea\b",
        "region": "stria_vascularis",
    },
    {
        "name": "vestibular_organ",
        "regex": r"\butricle\w*|\butricular\b|\bsaccule\b|\bsaccular\b|\bsemicircular canal\w*|\bsemicircular duct\w*"
                 r"|\bcrista ampullaris\b|\bcristae ampullares\b|\bampullary crista\b"
                 r"|\bvestibular ganglio\w*|\bscarpa'?s ganglio\w*|\botolith\w*|\botoconi\w*"
                 r"|\bvestibular (?:end ?organ|sensory epitheli\w*|epitheli\w*|organ|hair cell)\w*",
        "region": "vestibular",
    },
    {
        "name": "inner_ear",
        "regex": r"\binner[- ]ear\b|\bmembranous labyrinth\b|\bbony labyrinth\b|\bosseous labyrinth\b"
                 r"|\bendolymph\w*|\bperilymph\w*|\bendolymphatic (?:sac|duct)\b",
        "region": "inner_ear_unspecified",
    },
    {
        "name": "otic_development",
        "regex": r"\botic (?:vesicle|placode|cup|pit|epitheli\w*|progenitor\w*|neuroblast\w*"
                 r"|differentiation|induction|lineage|specification|organoid\w*)\b|\botocyst\w*",
        "region": "otic_development",
    },
    {
        "name": "inner_ear_cell_line",
        "regex": r"\bHEI-?OC-?1\b|\bUB\s*/\s*OC-?\d?\b|\bOC-?k3\b|\bHouse Ear Institute\b",
        "region": "inner_ear_cell_line",
    },
]

TIER_B = [
    {"name": "auditory_generic", "regex": r"\bauditory\b|\bacoustic\b", "region": "ambiguous"},
    {"name": "hair_cell_generic", "regex": r"\bhair cells?\b|\bstereocili\w*|\bkinocili\w*", "region": "ambiguous"},
    {"name": "vestibular_generic", "regex": r"\bvestibular\b|\bvestibule\b", "region": "ambiguous"},
    {"name": "labyrinth_generic", "regex": r"\blabyrinth\w*", "region": "ambiguous"},
    {"name": "macula_generic", "regex": r"\bmacula\w*", "region": "ambiguous"},
    {"name": "ear_generic", "regex": r"\bears?\b|\botic\b|\botolog\w*|\botorhino\w*|\botopathol\w*", "region": "ambiguous"},
    {"name": "sgn_abbrev", "regex": r"\bSGNs?\b|\bOHCs?\b", "region": "ambiguous"},
    # bare "crista"/"cristae" is either the ampullary crista or a mitochondrion
    {"name": "crista_generic", "regex": r"\bcrista\w*|\bcristae\b", "region": "ambiguous"},
    {
        "name": "hearing_disease",
        "regex": r"\bhearing loss\b|\bhearing impair\w*|\bdeafness\b|\bdeaf\b|\bpresby(?:a)?cusis\b"
                 r"|\busher syndrome\b|\bwaardenburg\b|\bototoxi\w*|\bnoise-?induced\b|\bacoustic trauma\b"
                 r"|\bm(?:e|\u00e9)ni(?:e|\u00e8)re\w*|\bauditory neuropathy\b|\btinnitus\b"
                 r"|\bhair cell (?:loss|death|regeneration)\b|\bcochlear implant\w*|\bDFNA\d+\b|\bDFNB\d+\b",
        "region": "hearing_disease",
    },
]

# Evidence from the free-text `tissue` field describes the material that was
# actually sequenced. Everything else is circumstantial: scBaseCount's
# `tissue_ontology_term_id` is frequently inconsistent with its own tissue text
# (PBMCs labelled "tectorial membrane of cochlea", K562 labelled "scala
# vestibuli"), and `disease`/`perturbation` routinely capture patient
# comorbidities or instruments ("hearing loss" on a blood sample, "cochlear
# implantation" on a psoriasis skin biopsy). Weak-field-only hits therefore go
# to the review queue instead of being auto-accepted.
STRONG_FIELDS = ["tissue"]
WEAK_FIELDS = [
    "tissue_ontology_term_id",
    "disease",
    "disease_ontology_term_id",
    "perturbation",
    "cell_line",
    "czi_collection_name",
]
# A hit from these rules counts as strong evidence regardless of the field.
STRONG_RULES = ["inner_ear_cell_line"]

# Terms that sit in the inner-ear subtree but are too generic or purely skeletal
# to be usable evidence.
ONTOLOGY_BLOCKLIST = {
    "UBERON:0000054": "macula (generic; parent of the utricular/saccular maculae)",
    "UBERON:0011859": "internal acoustic meatus (skull canal)",
    "UBERON:0018323": "hyoid articular area",
    "UBERON:0018339": "metotic fissure",
    "UBERON:0018374": "sallet",
    "UBERON:0010910": "opisthotic",
}

# Counter-signals: when the ontology annotation points at the central auditory
# pathway or the retina and no inner-ear ID is present, the sample is out of scope.
ONTOLOGY_VETO_IDS = {
    "UBERON:0016490": "auditory system (used for auditory cortex samples)",
    "UBERON:0001393": "auditory cortex",
    "UBERON:0002828": "ventral cochlear nucleus",
    "UBERON:0002829": "dorsal cochlear nucleus",
    "UBERON:0000053": "macula lutea (retina)",
}

EXCLUSIONS = [
    {
        "name": "central_auditory",
        "mode": "span",
        "regex": r"\bcochlear nucle\w*|\bauditory cort\w*|\bauditory brainstem\w*|\bauditory pathway\b"
                 r"|\binferior colliculus\b|\bmedial geniculate\b|\bsuperior oliv\w*|\bvestibular nucle\w*"
                 r"|\bvestibulocerebell\w*|\bauditory thalam\w*",
    },
    {"name": "cerebral_cortex", "mode": "span", "regex": r"\bcortic\w*|\bcortex\w*|\bcortice\w*|\bneocort\w*|\bsubcort\w*"},
    {
        "name": "placental_labyrinth",
        "mode": "span",
        "regex": r"\bplacental labyrinth\b|\blabyrinth (?:zone|layer|compartment)\b|\blabyrinthine (?:zone|layer)\b",
    },
    {
        "name": "non_inner_ear_ear",
        "mode": "span",
        "regex": r"\bmiddle ear\b|\bouter ear\b|\bexternal ear\b|\bear canal\b|\bauricle\b|\bauricular\b|\bpinna\b"
                 r"|\btympanic\w*|\beustachian\b|\bauditory tube\b|\bear ?lobe\b|\bear punch\w*|\bear skin\b"
                 r"|\bear piercing\b",
    },
    # Clinical department label, not a tissue
    {"name": "ent_department", "mode": "span", "regex": r"\bENT\b|\bear,? ?nose,? ?(?:and )?throat\b|\botolaryngolog\w*"},
    {"name": "macula_densa", "mode": "span", "regex": r"\bmacula densa\b"},
    {"name": "mitochondrial_cristae", "mode": "span", "regex": r"\bmitochondrial cristae\b|\bcristae of mitochondri\w*"},
    {"name": "lateral_line", "mode": "span", "regex": r"\bneuromast\w*|\blateral line\b"},
    {"name": "hair_follicle", "mode": "span", "regex": r"\bhair follicl\w*|\bhair shaft\b|\bhair germ\b"},
    {
        "name": "retina_macula",
        "mode": "span",
        "regex": r"\bmacula lutea\b|\bmacular degener\w*|\bmacula of (?:the )?retina\b|\bretinal macula\b|\bmacular hole\b",
    },
    {
        "name": "other_vestibule",
        "mode": "span",
        "regex": r"\bvestibule of (?:the )?(?:vagina|mouth|nose|oral cavity|nasal cavity|larynx)\b"
                 r"|\bvulvar vestibul\w*|\bvestibular gland\w*|\boral vestibul\w*|\bnasal vestibul\w*|\baortic vestibul\w*",
    },
    {"name": "brainstem_context", "mode": "context", "regex": r"\bhindbrain\b|\bbrainstem\b|\bbrain stem\b|\bmedulla oblongata\b|\brhombomere\w*"},
    {"name": "placenta_context", "mode": "context", "regex": r"\bplacent\w*|\btrophoblast\w*|\bdecidua\w*"},
    {"name": "lateral_line_context", "mode": "context", "regex": r"\bneuromast\w*|\blateral line\b"},
    # no leading \b: these words also show up glued to sample codes ("CD31_choroid")
    {"name": "retina_context", "mode": "context", "regex": r"retina\w*|fove\w*|choroid\w*|\bRPE\b|retinal pigment epitheli\w*|\buvei\w*"},
    {"name": "hair_follicle_context", "mode": "context", "regex": r"\bhair follicl\w*"},
    # "ear" in mouse immunology almost always means pinna skin
    {
        "name": "skin_context",
        "mode": "context",
        "regex": r"\bskin\b|\bepiderm\w*|\bdermal\b|\bdermis\b|\bkeratinocyt\w*|\bfollicl\w*|\bpinna\b"
                 r"|\bear punch\w*|\bear piercing\b|\bwound\b|\btail\b|\bvitiligo\b|\bpsoriasi\w*",
    },
    {"name": "kidney_context", "mode": "context", "regex": r"\bmacula densa\b|\bjuxtaglomerul\w*|\bkidney cortex\b"},
]

# Used to tag how the material was obtained, which matters a lot when judging
# whether a hit is primary tissue or an in-vitro model.
SAMPLE_KIND_PATTERNS = [
    {"kind": "organoid", "regex": r"\borganoid\w*|\bspheroid\w*"},
    {"kind": "cell_line", "regex": r"\bcell line\b|\bHEI-?OC-?1\b|\bUB\s*/\s*OC\b|\bimmortali[sz]ed\b"},
    {"kind": "explant_culture", "regex": r"\bexplant\w*|\bcultured\b|\bculture\b|\bin vitro\b"},
    {"kind": "tumor", "regex": r"\bschwannoma\b|\btumou?r\b|\bneoplas\w*|\bcarcinoma\b"},
]

SINGLE_CELL_TERMS = [
    "single cell",
    "single-cell",
    "single nucleus",
    "single-nucleus",
    "scRNA-seq",
    "snRNA-seq",
    "10x Genomics",
    "Chromium",
]

NCBI_INNER_EAR_TERMS = [
    "cochlea", "cochlear", "organ of Corti", "spiral ganglion", "cochlear ganglion",
    "stria vascularis", "spiral ligament", "cochlear duct", "basilar membrane",
    "tectorial membrane", "inner ear", "membranous labyrinth", "utricle", "saccule",
    "semicircular canal", "crista ampullaris", "vestibular ganglion", "otic vesicle",
    "otocyst", "otic placode", "auditory hair cell", "cochlear hair cell",
    "vestibular hair cell", "inner ear organoid", "spiral ganglion neuron",
]


def ols_descendants(session, iri: str) -> list[dict]:
    enc = urllib.parse.quote(urllib.parse.quote(iri, safe=""), safe="")
    out: list[dict] = []
    page = 0
    while True:
        url = f"https://www.ebi.ac.uk/ols4/api/ontologies/uberon/terms/{enc}/hierarchicalDescendants"
        resp = session.get(url, params={"size": 500, "page": page}, timeout=120)
        if resp.status_code == 404:
            return out
        resp.raise_for_status()
        payload = resp.json()
        out.extend(payload.get("_embedded", {}).get("terms", []))
        meta = payload.get("page", {})
        page += 1
        if page >= int(meta.get("totalPages", 1)):
            break
    return out


def ols_term_by_id(session, obo_id: str) -> dict | None:
    resp = session.get(
        "https://www.ebi.ac.uk/ols4/api/ontologies/uberon/terms",
        params={"obo_id": obo_id},
        timeout=60,
    )
    resp.raise_for_status()
    terms = resp.json().get("_embedded", {}).get("terms", [])
    return terms[0] if terms else None


def main() -> None:
    ensure_dirs()
    session = make_session()

    roots: list[dict] = []
    for obo_id in OLS_ROOT_IDS:
        doc = ols_term_by_id(session, obo_id)
        if doc:
            roots.append({"obo_id": doc["obo_id"], "label": doc["label"], "iri": doc["iri"]})
            log(f"root resolved: {doc['obo_id']}  {doc['label']}")
        else:
            log(f"root NOT resolved: {obo_id}")
    if not roots:
        raise SystemExit("No Uberon roots resolved - OLS4 unreachable?")

    terms: dict[str, dict] = {}
    for root in roots:
        terms.setdefault(
            root["obo_id"],
            {"obo_id": root["obo_id"], "label": root["label"], "synonyms": [], "via_root": root["obo_id"]},
        )
        descendants = ols_descendants(session, root["iri"])
        log(f"  {root['obo_id']} {root['label']}: {len(descendants)} descendants")
        for term in descendants:
            oid = term.get("obo_id")
            if not oid:
                continue
            terms.setdefault(
                oid,
                {
                    "obo_id": oid,
                    "label": term.get("label"),
                    "synonyms": sorted({s for s in (term.get("synonyms") or []) if s}),
                    "via_root": root["obo_id"],
                },
            )

    uberon_ids = sorted(t for t in terms if t.startswith("UBERON:"))
    cl_ids = sorted(t for t in terms if t.startswith("CL:"))
    other_ids = sorted(t for t in terms if not t.startswith(("UBERON:", "CL:")))

    out_json = CONFIG_DIR / "uberon_inner_ear_terms.json"
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "roots": roots,
                "n_terms": len(terms),
                "uberon_ids": uberon_ids,
                "cl_ids": cl_ids,
                "other_ids": other_ids,
                "terms": [terms[k] for k in sorted(terms)],
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )
    log(f"wrote {out_json.name}: {len(uberon_ids)} UBERON + {len(cl_ids)} CL + {len(other_ids)} other terms")

    yaml_path = CONFIG_DIR / "inner_ear_terms.yaml"
    if yaml_path.exists():
        log(f"{yaml_path.name} already exists - left untouched so hand edits survive")
        return

    doc = {
        "description": "Inner-ear (cochlea-centric) term set. Tier A is auto-accepted, Tier B goes to the "
                       "manual review queue. Exclusions with mode=span drop only the overlapping hit; "
                       "mode=context downgrades the whole value to review.",
        "scope": "cochlea + organ of Corti + spiral ganglion + stria vascularis + vestibular organs "
                 "(+ otic development). Central auditory pathway is out of scope.",
        "region_order": REGION_ORDER,
        "search_fields": STRONG_FIELDS + WEAK_FIELDS,
        "strong_fields": STRONG_FIELDS,
        "weak_fields": WEAK_FIELDS,
        "strong_rules": STRONG_RULES,
        "ontology_blocklist": ONTOLOGY_BLOCKLIST,
        "ontology_veto_ids": ONTOLOGY_VETO_IDS,
        "tier_a": TIER_A,
        "tier_b": TIER_B,
        "exclusions": EXCLUSIONS,
        "sample_kind_patterns": SAMPLE_KIND_PATTERNS,
        "ncbi_single_cell_terms": SINGLE_CELL_TERMS,
        "ncbi_inner_ear_terms": NCBI_INNER_EAR_TERMS,
    }
    with open(yaml_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(doc, fh, allow_unicode=True, sort_keys=False, width=130)
    log(f"wrote {yaml_path.name}")


if __name__ == "__main__":
    main()
