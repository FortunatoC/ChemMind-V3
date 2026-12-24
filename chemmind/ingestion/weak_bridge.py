"""Weak-Bridge Promoter (V3.2 / schema s8).

High-precision, fully deterministic chemical rules that lift gold
``CHEM_OR_MAT`` spans to ``ORGANIC`` / ``INORGANIC`` **on the TRAIN split only**.
Validation and test splits are never touched: they keep 100% original human
labels and zero weak supervision (hard invariant, unit-tested). No network calls.

Rules (applied to gold ``CHEM_OR_MAT`` spans of :data:`WEAK_BRIDGE_DATASETS`):

* **INORGANIC** — span is a metal / oxide / nitride / carbide / phosphate /
  sulfate / alloy formula (or a curated inorganic substance) with **no C-H
  organic skeleton** -> ``INORGANIC=1, CHEM_OR_MAT=1`` with the mutually
  exclusive classes taught as explicit negatives ``ORGANIC=0, POLYMER=0``
  (NOT ignored).  Examples: TiO2, ZnO, Fe3O4, SiO2, Al2O3, YSZ, Pt, Au,
  Ti-6Al-4V, calcium phosphate, hydroxyapatite, graphene oxide, cisplatin.
* **ORGANIC** — span is a certain organic molecule from ``chemu`` / ``bc5cdr``
  (no solvent / inorganic / metal / ion), recognisable by organic IUPAC-style
  nomenclature / suffixes or a non-polymeric C-H formula -> ``ORGANIC=1,
  CHEM_OR_MAT=1`` with explicit negatives ``INORGANIC=0, POLYMER=0`` (NOT
  ignored — this is what stops INORGANIC firing on organics like doxorubicin).
  Examples: curcumin, doxorubicin.
* **Ambiguous** — matches neither rule with high confidence -> stays
  ``CHEM_OR_MAT=1`` only, with ``span_ignored`` on ``ORGANIC`` and
  ``INORGANIC`` so it can never produce a false-negative gradient.

The promoted classes are only learned because ``apply_weak_bridge`` also lifts
the row ``dataset_mask`` to ``(ORGANIC=1, INORGANIC=1, POLYMER=1, CHEM_OR_MAT=1)``
for the affected TRAIN rows (``class_mask`` would otherwise zero the new
positives in ``masked_focal_loss``).  With all four classes active, a promoted
span supervises its mutually exclusive classes as explicit ``0`` targets rather
than ignoring them; polymerabstracts still owns the positive POLYMER signal.
"""

from __future__ import annotations

import re
from collections import defaultdict

from chemmind.taxonomy import CLASS_TO_INDEX, CLASSES

# Datasets whose TRAIN-split CHEM_OR_MAT gold spans the promoter may lift.
# Val/test rows of these datasets are left byte-for-byte untouched.
WEAK_BRIDGE_DATASETS: frozenset[str] = frozenset(
    {"matscholar", "chemu", "bc5cdr", "sofc-exp"}
)
# Only these sources may be promoted to ORGANIC (organic chemistry / drug NER).
ORGANIC_SOURCES: frozenset[str] = frozenset({"chemu", "bc5cdr"})

# dataset_mask after promotion: ORGANIC, INORGANIC, POLYMER, CHEM_OR_MAT.
# All four active so a promoted span can teach its mutually exclusive classes
# as explicit 0-negatives (s7): ORGANIC-promoted -> INORGANIC=0/POLYMER=0,
# INORGANIC-promoted -> ORGANIC=0/POLYMER=0, instead of ignoring them.
_PROMOTED_MASK: tuple[int, int, int, int] = (1, 1, 1, 1)

# --- metal / metalloid element names (lowercase) used by the formula rule ---
_METALS = frozenset(
    {
        "lithium", "beryllium", "sodium", "magnesium", "aluminium", "aluminum",
        "potassium", "calcium", "scandium", "titanium", "vanadium", "chromium",
        "manganese", "iron", "cobalt", "nickel", "copper", "zinc", "gallium",
        "rubidium", "strontium", "yttrium", "zirconium", "niobium", "molybdenum",
        "ruthenium", "rhodium", "palladium", "silver", "cadmium", "tin", "antimony",
        "tellurium", "cesium", "caesium", "barium", "lanthanum", "cerium",
        "praseodymium", "neodymium", "samarium", "europium", "gadolinium",
        "terbium", "dysprosium", "holmium", "erbium", "thulium", "ytterbium",
        "lutetium", "hafnium", "tantalum", "tungsten", "rhenium", "osmium",
        "iridium", "platinum", "gold", "mercury", "thallium", "lead", "bismuth",
        "polonium", "astatine", "radium", "thorium", "uranium", "plutonium",
        "silicon", "germanium", "arsenic", "selenium", "antimony", "tellurium",
        "boron", "indium", "thallium", "germanium",
    }
)

# Inorganic anion / mineral keywords (matched as whole words or clear suffixes).
_INORGANIC_KEYWORDS = (
    "oxide", "dioxide", "trioxide", "monoxide", "hydroxide", "nitride", "carbide",
    "boride", "phosphide", "phosphate", "phosphite", "sulfate", "sulfite",
    "sulfide", "carbonate", "bicarbonate", "nitrate", "nitrite", "chlorate",
    "perchlorate", "chloride", "bromide", "iodide", "fluoride", "peroxide",
    "superoxide", "zirconia", "alumina", "titania", "silica", "ceria", "yttria",
    "magnesia", "chromia", "apatite", "ferrite", "garnet", "zirconate",
    "titanate", "stannate", "aluminate", "germanate", "molybdate", "chromate",
    "vanadate", "arsenate", "selenate", "tellurate", "perovskite",
    # V3.2 / s8: -ite mineral phases + bioactive-glass / spinel keywords. The
    # keyword rule matches SINGLE words (== or a longer word ending in the
    # keyword), so multi-word phases live in _CURATED_INORGANIC instead.
    "magnetite", "hematite", "maghemite", "hydroxyapatite", "fluorapatite",
    "fluoroapatite", "calcite", "aragonite", "dolomite", "zeolite",
    "kaolinite", "montmorillonite", "wollastonite", "bioglass", "spinel",
)

# Curated high-confidence inorganic substances (acronyms / minerals / complexes).
_CURATED_INORGANIC = frozenset(
    {
        "hydroxyapatite", "graphene oxide", "cisplatin", "carboplatin",
        "oxaliplatin", "ysz", "yttria-stabilized zirconia", "yttria stabilized zirconia",
        "ito", "fto", "nfo", "lsc", "lscfo", "gdc", "sdc", "smc",
        "scandia-stabilized zirconia", "steel", "stainless steel",
        "titanium alloy", "tial",
        # common mineral phases (V3.1 qualitative-test surfaces)
        "magnetite", "hematite", "rutile", "anatase", "calcite", "gypsum",
        "quartz", "zircon",
        # V3.2 / s8: multi-word phases (keyword rule is single-word only)
        "tricalcium phosphate", "biphasic calcium phosphate",
    }
)

# Organic suffixes used as organic evidence. Deliberately limited to
# UNAMBIGUOUS organic indicators: ambiguous endings (-ate, -ic, -ine, -al,
# -ane, -ene, -acid) also occur in inorganic names (silicate, ferric,
# chlorine, aluminum, silane, graphene, sulfuric acid) and would break high
# precision, so they are excluded. Curated lists + the C-H formula cover the
# rest (e.g. graphene oxide, drug names).
_ORGANIC_SUFFIXES = (
    "ol", "ose", "one", "nitrile", "amide", "ester", "ether", "aldehyde",
    "amine", "oic",
)

# V3.2 / s8: organic-acid roots. Every listed root is an organic-acid
# derivative; the generic "-ate" ending stays EXCLUDED because inorganic -ate
# salts (sulfate, nitrate, carbonate, phosphate, molybdate, ...) never end in
# any listed root, and metal salts of these acids (zinc stearate, calcium
# acetate) hit the metal guard -> ambiguous, never ORGANIC. Suffix rule: fires
# on ORGANIC_SOURCES (chemu/bc5cdr) only.
_ORGANIC_ROOTS = (
    "acetate", "lactate", "citrate", "benzoate", "salicylate", "oxalate",
    "succinate", "tartrate", "palmitate", "stearate", "oleate", "acrylate",
    "methacrylate", "phthalate", "butyrate", "propionate",
)

# V3.2 / s8: pharmaceutical stems (drug nomenclature) + the user-specified
# organosilicon stems. Same gating/length guards as _ORGANIC_SUFFIXES; "-mab"
# antibodies are deliberately NOT a stem (monoclonals stay ambiguous).
_ORGANIC_STEMS = (
    "rubicin", "mycin", "cillin", "statin", "prazole", "azepam", "olol",
    "dipine", "sartan", "pril", "azole", "lactone", "silane", "siloxane",
)

# Quantity / unit tokens that end in "-ol" (or look organic) but are measurement
# units, not compounds: never promote these to ORGANIC on the suffix rule.
_QUANTITY_UNITS = frozenset({
    "mmol", "mol", "umol", "nmol", "pmol", "kmol", "vol", "wt", "ml", "dl", "kl",
})

# Curated high-confidence organic molecules / drugs (seed; user-extendable).
_CURATED_ORGANIC = frozenset(
    {
        "curcumin", "doxorubicin", "paclitaxel", "docetaxel", "imatinib",
        "sorafenib", "lenvatinib", "cabozantinib", "temozolomide", "gemcitabine",
        "cellobiose", "chitosan", "cellulose", "starch", "glycogen",
        # proteins / biopolymers (V3.1 qualitative-test surfaces)
        "collagen", "gelatin", "fibrin", "albumin", "bsa", "elastin", "genipin",
        # V3.2 / s8: bioactives / crosslinkers / antibiotics (whole-surface)
        "glutaraldehyde", "dopamine", "resveratrol", "quercetin",
        "tannic acid", "ibuprofen", "dexamethasone", "vancomycin",
        "gentamicin", "tetracycline",
        # V3.3 / s10: bc5cdr drug recovery from the ambiguous pool. User-curated,
        # high-frequency pure-organic NON-organometallic drugs. Deliberately
        # EXCLUDED (stay ambiguous): inorganics (NO, oxygen), drug CLASSES
        # (NMDA, antidepressant, oral contraceptives), risky acronyms (DOX, SRL,
        # TAM, VPA, 5-FU ...), and modified surfaces (cocaine-induced).
        # User-specified top bc5cdr ambiguous drugs:
        "cocaine", "nicotine", "creatinine", "morphine", "lidocaine",
        "tacrolimus", "fk506", "caffeine", "carbamazepine", "cimetidine",
        "clozapine", "glutamate",
        # Additional high-frequency (>= 10 train spans) bc5cdr organic drugs:
        "sirolimus", "clonidine", "bupivacaine", "acetaminophen",
        "cyclosporine", "sevoflurane", "warfarin", "aspirin", "atropine",
        "nitroglycerin", "rizatriptan", "acetylcholine", "fentanyl",
        "5-fluorouracil", "epinephrine", "noradrenaline", "papaverine",
        "verapamil", "l-dopa", "amantadine", "amphotericin b",
        "bromocriptine", "ecstasy", "ephedrine", "phenylephrine",
        "serotonin", "theophylline",
    }
)

# A chemical formula containing a C-H backbone (organic indicator): C6H12O6 ...
_C_H_RE = re.compile(r"\bC\d*H\d+")
# Inorganic formula: element symbols (capitalised) + optional subscripts/parens,
# must contain a metal symbol and no C-H.  e.g. TiO2 Fe3O4 Ca3(PO4)2 ZnO Al2O3.
_INORGANIC_FORMULA_RE = re.compile(
    r"^(?:[A-Z][a-z]?\d*|\([^)]*\)\d*|\d*[-.]?)+$"
)
# Metal / metalloid element symbols (formula chunks are case-sensitive: TiO2).
_METAL_SYMBOLS = frozenset(
    {
        "Ti", "Zn", "Fe", "Si", "Al", "Ca", "Pt", "Au", "Ag", "Cu", "Ni", "Cr",
        "Mn", "Co", "Mg", "Na", "K", "Zr", "Ce", "Y", "Ba", "Sr", "Sn", "Pb",
        "Li", "Be", "Ru", "Rh", "Pd", "W", "Mo", "V", "Nb", "Ta", "Hf", "Ga",
        "In", "Bi", "Se", "Te", "As", "B", "La", "Sm", "Eu", "Gd",
    }
)
_ELEMENT_CHUNK_RE = re.compile(r"[A-Z][a-z]?")
# Alloy / metal-form pattern (hyphen-separated element tokens): Ti-6Al-4V,
# Al-Mg, Fe-Cr-Ni ...
_ALLOY_RE = re.compile(r"^[A-Z][a-z]?\d*(?:-\d*[A-Z][a-z]?\d*)+$")


def _normalise(surface: str) -> str:
    return " ".join(surface.split()).strip().lower()


def _has_organic_formula(surface: str) -> bool:
    return bool(_C_H_RE.search(surface))


def _has_organic_suffix(surface: str) -> bool:
    # A word ending in an organic suffix/root/stem (>=4 chars to avoid e.g.
    # "Al" noise). Roots and stems share the same gating + length guards.
    for word in re.findall(r"[a-z]+", surface.lower()):
        if len(word) < 4 or word in _QUANTITY_UNITS:
            continue
        for suf in _ORGANIC_SUFFIXES + _ORGANIC_ROOTS + _ORGANIC_STEMS:
            # Exact root/stem words count on their own ("acetate", "diazepam");
            # longer words must clearly END in the suffix (>= 2 chars beyond).
            if word == suf or (word.endswith(suf) and len(word) > len(suf) + 1):
                return True
    return False


def _inorganic_keyword_hit(surface: str) -> bool:
    for word in re.findall(r"[a-z]+", surface):
        for kw in _INORGANIC_KEYWORDS:
            # whole word, or a longer word clearly ending in the keyword
            # (dioxide/trioxide/... -> oxide). "epoxide" is an organic
            # functional group, so the epox- prefix is rejected.
            if word == kw or (word.endswith(kw) and len(word) > len(kw) + 1):
                if word.startswith("epox"):
                    continue
                return True
    return False


def _is_inorganic_formula(surface: str) -> bool:
    s = surface.replace(" ", "")
    if not s or not _INORGANIC_FORMULA_RE.match(s):
        return False
    if _C_H_RE.search(surface):
        return False
    syms = _ELEMENT_CHUNK_RE.findall(s)
    if len(syms) == 1:
        # single element span: "B", "Ti", "Fe", ... -> metal/metalloid check
        return syms[0] in _METAL_SYMBOLS
    # multi-chunk formula: require a >=2-letter metal symbol. A lone 1-letter
    # chunk (B/V/W/Y) inside an acronym (PBS, ABS, NBR, SBS ...) is not a metal
    # reference, so it must not mark the surface inorganic.
    return any(len(sym) == 2 and sym in _METAL_SYMBOLS for sym in syms)


def _is_alloy(surface: str) -> bool:
    return bool(_ALLOY_RE.search(surface))


def _inorganic_evidence(surface: str) -> bool:
    """Formula / alloy rules are case-sensitive (TiO2, Ti-6Al-4V); keyword and
    metal-name rules run on the lowercased surface. Curated substances are
    checked by the caller (classify_span)."""
    return (
        _inorganic_keyword_hit(surface.lower())
        or any(w in _METALS for w in re.findall(r"[a-z]+", surface.lower()))
        or _is_inorganic_formula(surface)
        or _is_alloy(surface)
        # platinum drugs / complexes (cisplatin, carboplatin, -platin, platinol):
        # a metal-bearing surface must never reach the ORGANIC rule.
        or "platin" in surface.lower()
    )


def _organic_evidence(surface: str, dataset: str) -> bool:
    if surface.lower() in _CURATED_ORGANIC:
        return True
    if _has_organic_formula(surface):
        return True
    if dataset in ORGANIC_SOURCES and _has_organic_suffix(surface):
        return True
    return False


def classify_span(surface: str, dataset: str) -> str:
    """Return ``"inorganic"``, ``"organic"`` or ``"ambiguous"`` for a gold
    CHEM_OR_MAT span surface, using high-precision deterministic rules.

    Curated substances take priority (graphene oxide, cisplatin, curcumin,
    doxorubicin ...); otherwise formula/keyword/suffix evidence decides, and
    anything ambiguous (or contradictory) stays ambiguous -> span_ignored.
    """
    s = _normalise(surface)
    if not s:
        return "ambiguous"
    if s in _CURATED_INORGANIC:
        return "inorganic"
    if s in _CURATED_ORGANIC:
        return "organic"
    # Evidence rules need the ORIGINAL casing: chemical formulas and alloys are
    # case-sensitive ("TiO2", "Ti-6Al-4V"); _normalise only folds whitespace+case
    # for the curated-set lookups above.
    original = " ".join(surface.split()).strip()
    inorg = _inorganic_evidence(original)
    org = _organic_evidence(original, dataset.strip().lower())
    if inorg and not org:
        return "inorganic"
    if org and not inorg:
        return "organic"
    # both or neither -> ambiguous (never guess; span_ignored keeps it safe)
    return "ambiguous"


def count_span_classes(rows: list[dict]) -> dict[str, dict[str, int]]:
    """Per-split, per-class count of gold span labels (for before/after audit)."""
    out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        split = row.get("split", "?")
        for labels in row.get("span_labels", []):
            for lbl in labels:
                out[split][lbl] += 1
    return {k: dict(v) for k, v in out.items()}


def apply_weak_bridge(rows: list[dict]) -> tuple[list[dict], dict]:
    """Promote gold CHEM_OR_MAT spans on TRAIN rows of weak-bridge datasets.

    Mutates a shallow copy of each affected row (span_labels / span_ignored /
    dataset_mask).  Val/test rows and non-weak-bridge datasets are returned
    unchanged.  Returns ``(rows, stats)``.
    """
    stats: dict[str, int] = defaultdict(int)
    out_rows: list[dict] = []
    for row in rows:
        dataset = str(row.get("dataset", "")).strip().lower()
        if row.get("split") != "train" or dataset not in WEAK_BRIDGE_DATASETS:
            out_rows.append(row)
            continue
        stats["wb_train_rows"] += 1
        surfaces = row.get("span_surfaces") or []
        labels = [list(l) for l in row.get("span_labels", [])]
        ignored = [list(l) for l in row.get("span_ignored", [])]
        changed = False
        for j, lab in enumerate(labels):
            if "CHEM_OR_MAT" not in lab:
                continue  # hard negative / other -> untouched
            stats["wb_chem_or_mat_spans"] += 1
            surface = surfaces[j] if j < len(surfaces) else ""
            verdict = classify_span(surface, dataset)
            ign = set(ignored[j]) if j < len(ignored) else set()
            if verdict == "inorganic":
                # INORGANIC=1, CHEM_OR_MAT=1; ORGANIC/POLYMER stay supervised as
                # explicit 0-negatives (NOT ignored) so inorganics are learned as
                # neither organic nor polymer.
                lab = sorted(set(lab) | {"CHEM_OR_MAT", "INORGANIC"})
                stats["wb_inorganic_promoted"] += 1
            elif verdict == "organic":
                # ORGANIC=1, CHEM_OR_MAT=1; INORGANIC/POLYMER stay supervised as
                # explicit 0-negatives (NOT ignored) — stops INORGANIC firing on
                # organic drugs (doxorubicin) instead of ignoring the negative.
                lab = sorted(set(lab) | {"CHEM_OR_MAT", "ORGANIC"})
                stats["wb_organic_promoted"] += 1
            else:
                # Ambiguous: never supervise ORGANIC/INORGANIC in either direction.
                ign |= {"ORGANIC", "INORGANIC"}
                stats["wb_ambiguous"] += 1
            # a positively-supervised class is never ignored
            ign -= set(lab)
            labels[j] = lab
            ignored[j] = sorted(ign)
            changed = True
        if changed:
            row = dict(row)
            row["span_labels"] = labels
            row["span_ignored"] = ignored
            # OR-semantics: activate all four classes on lifted rows so a promoted
            # span teaches its exclusive classes as 0-negatives (weak-bridge
            # sources are (0,0,0,1) -> (1,1,1,1)).
            old = list(row.get("dataset_mask") or [0, 0, 0, 1])
            row["dataset_mask"] = [a | b for a, b in zip(old, _PROMOTED_MASK)]
        out_rows.append(row)
    return out_rows, dict(stats)