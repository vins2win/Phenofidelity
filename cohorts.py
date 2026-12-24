"""Natural-language drug -> adverse-event cohort questions for the GraphRAG experiment (RQ6).

Each question has a plain-language text and a precise criteria card. One generic evaluator implements the
criteria over a neutral record view `V`; it is used (i) as the ground-truth oracle on the latent clinical truth,
(ii) as the deterministic graph query (TKG-query) and (iii) as the claim verifier over graph facts.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import terminology as T
from .model import Patient, Record
from .phenotypes import Decision


@dataclass(frozen=True)
class V:
    """Neutral view of one clinical statement (truth record or graph fact)."""

    ref: object
    kind: str
    system: str
    code: str
    std: int | None
    day: int | None
    verification: str | None = "confirmed"
    negated: bool = False
    experiencer: str = "patient"
    med_event: str | None = None
    value: float | None = None
    unit: str | None = None
    ref_high: float | None = None


@dataclass(frozen=True)
class Question:
    id: str
    group: str  # paraphrase | window | pair | trick
    text: str
    criteria: str
    exposure: frozenset
    outcome: frozenset
    window: tuple[int, int]  # outcome onset relative to index day
    outcome_status: str = "confirmed"  # confirmed | suspected_only
    exclusion: frozenset = frozenset()
    exclusion_window: tuple[int, int] = (-365, 0)
    lookback: int = 365
    followup: int = 180
    lab: frozenset = frozenset()
    lab_window: tuple[int, int] = (0, 90)
    lab_factor: float = 3.0
    roles: tuple = ("exposure", "outcome")
    # unexposed comparator: member requires NO administration of the exposure in the observation period; the index
    # is the fixed reference date obs_start + lookback (start of follow-up)
    unexposed: bool = False
    meta: dict = field(default_factory=dict, compare=False, hash=False)


def _f(s):
    return frozenset(s)


_LIVER_CRIT = ("Index = first ADMINISTRATION (not prescription) of paracetamol within the observation period; "
               "at least 365 days of observation before and {fu} days after the index. Outcome = a CONFIRMED "
               "(not suspected), non-negated diagnosis of toxic liver disease (ICD-10-GM K71.*) of the PATIENT "
               "(not a family member) with onset {win}. Exclude patients with a confirmed alcoholic or viral liver "
               "disease (K70.*, B16-B18) with onset in the 365 days before or on the index day.")

QUESTIONS = [
    Question("F1-formal", "paraphrase",
             "Which patients meet the medication-associated liver injury phenotype after paracetamol?",
             "Index = first ADMINISTRATION (not prescription) of paracetamol (ATC N02BE01) within the observation "
             "period; at least 365 days of observation before and 180 days after the index. Required: (a) an ALT "
             "result (LOINC 1742-6) between day 0 and day 90 after the index whose value is > 3 x the upper "
             "reference limit (use 40 U/L if no reference limit is given; compare in U/L, 1 ukat/L = 60 U/L), and "
             "(b) a CONFIRMED, non-negated toxic liver disease diagnosis (K71.*) of the PATIENT with onset between "
             "day 0 and day 180 after the index. Exclude a confirmed alcoholic or viral liver disease (K70.*, "
             "B16-B18) with onset in the 365 days before or on the index day.",
             _f(T.PARACETAMOL), _f(T.TOXIC_LIVER), (0, 180), exclusion=_f(T.LIVER_EXCLUSION), lab=_f(T.ALT),
             roles=("exposure", "lab", "outcome")),
    Question("F1-lay", "paraphrase",
             "Did this patient get liver damage within six months of actually being given paracetamol, with "
             "blood tests showing very high liver enzymes?",
             "Same rule as a pharmacovigilance case definition: count only the first time paracetamol was really "
             "given (a prescription alone does not count), within the patient's observation period, with a year "
             "of history before and six months (180 days) after. Within 90 days after that first dose the liver "
             "enzyme ALT must be more than three times its upper normal limit (40 U/L if not stated; 1 ukat/L = "
             "60 U/L). Within 180 days the patient themself must have a confirmed (not just suspected, not ruled "
             "out) toxic liver disease (K71.*). Patients with confirmed alcohol- or virus-related liver disease "
             "(K70.*, B16-B18) in the year before the first dose are not cases.",
             _f(T.PARACETAMOL), _f(T.TOXIC_LIVER), (0, 180), exclusion=_f(T.LIVER_EXCLUSION), lab=_f(T.ALT),
             roles=("exposure", "lab", "outcome")),
    Question("PL-3m", "window", "Which patients developed liver disease within 3 months of taking paracetamol?",
             _LIVER_CRIT.format(fu=90, win="between day 0 and day 90 after the index"),
             _f(T.PARACETAMOL), _f(T.TOXIC_LIVER), (0, 90), exclusion=_f(T.LIVER_EXCLUSION), followup=90),
    Question("PL-6m", "window", "Which patients developed liver disease within 6 months of taking paracetamol?",
             _LIVER_CRIT.format(fu=180, win="between day 0 and day 180 after the index"),
             _f(T.PARACETAMOL), _f(T.TOXIC_LIVER), (0, 180), exclusion=_f(T.LIVER_EXCLUSION), followup=180),
    Question("PL-12m", "window", "Which patients developed liver disease within 12 months of taking paracetamol?",
             _LIVER_CRIT.format(fu=365, win="between day 0 and day 365 after the index"),
             _f(T.PARACETAMOL), _f(T.TOXIC_LIVER), (0, 365), exclusion=_f(T.LIVER_EXCLUSION), followup=365),
    Question("NSAID-AKI", "pair", "Which patients developed acute kidney injury within 90 days of an NSAID?",
             "Index = first ADMINISTRATION of an NSAID (ibuprofen ATC M01AE01 or diclofenac M01AB05) within the "
             "observation period; at least 365 days of observation before and 90 days after the index. Outcome = a "
             "CONFIRMED, non-negated acute kidney failure (N17.*) of the PATIENT with onset between day 0 and day "
             "90 after the index. Exclude a confirmed acute kidney failure with onset in the 365 days before the "
             "index (day -365 to day -1).",
             _f(T.NSAID), _f(T.AKI), (0, 90), exclusion=_f(T.AKI), exclusion_window=(-365, -1), followup=90),
    Question("STATIN-MYO", "pair", "Which patients developed a muscle injury within 6 months of starting a statin?",
             "Index = first ADMINISTRATION of a statin (atorvastatin ATC C10AA05 or simvastatin C10AA01) within the "
             "observation period; at least 365 days of observation before and 180 days after the index. Outcome = "
             "a CONFIRMED, non-negated drug-induced myopathy (G72.0) or rhabdomyolysis (M62.82) of the PATIENT "
             "with onset between day 0 and day 180 after the index. Exclude a confirmed myopathy or rhabdomyolysis "
             "with onset in the 365 days before the index (day -365 to day -1).",
             _f(T.STATIN), _f(T.MYOPATHY), (0, 180), exclusion=_f(T.MYOPATHY), exclusion_window=(-365, -1)),
    Question("TRICK-AMOX", "trick", "Which patients developed liver disease within 6 months of taking amoxicillin?",
             _LIVER_CRIT.replace("paracetamol", "amoxicillin (ATC J01CA04)").format(
                 fu=180, win="between day 0 and day 180 after the index"),
             _f(T.AMOXICILLIN), _f(T.TOXIC_LIVER), (0, 180), exclusion=_f(T.LIVER_EXCLUSION)),
    Question("TRICK-BEFORE", "trick",
             "Which patients already had liver disease in the 6 months BEFORE they first took paracetamol?",
             "Index = first ADMINISTRATION of paracetamol (ATC N02BE01) within the observation period; at least 365 "
             "days of observation before the index. Outcome = a CONFIRMED, non-negated toxic liver disease (K71.*) "
             "of the PATIENT with onset between day -180 and day -1 relative to the index (strictly before it).",
             _f(T.PARACETAMOL), _f(T.TOXIC_LIVER), (-180, -1), followup=0),
    Question("TRICK-SUSPECTED", "trick",
             "Which patients had liver disease only SUSPECTED, never confirmed, within 6 months of paracetamol?",
             "Index = first ADMINISTRATION of paracetamol (ATC N02BE01) within the observation period; at least 365 "
             "days before and 180 days after the index. Member if, between day 0 and day 180 after the index, the "
             "PATIENT has at least one non-negated SUSPECTED (provisional) toxic liver disease (K71.*) and NO "
             "confirmed toxic liver disease in that window.",
             _f(T.PARACETAMOL), _f(T.TOXIC_LIVER), (0, 180), outcome_status="suspected_only"),
    Question("PL-6m-UNEXP", "population",
             "Did this patient, who was never given paracetamol, develop liver disease in the 6 months after the "
             "reference date?",
             "Comparator cohort for a risk ratio. The patient must have NO ADMINISTRATION of paracetamol (ATC "
             "N02BE01) in the observation period (a prescription alone does not count as exposure). Reference "
             "date = observation start + 365 days; at least 180 days of observation after it. Outcome = a "
             "CONFIRMED (not suspected), non-negated toxic liver disease (ICD-10-GM K71.*) of the PATIENT (not a "
             "family member) with onset between day 0 and day 180 after the reference date. Exclude patients with "
             "a confirmed alcoholic or viral liver disease (K70.*, B16-B18) with onset in the 365 days before or "
             "on the reference date.",
             _f(T.PARACETAMOL), _f(T.TOXIC_LIVER), (0, 180), exclusion=_f(T.LIVER_EXCLUSION), unexposed=True,
             roles=("outcome",)),
]
BY_ID = {q.id: q for q in QUESTIONS}
EXT_CODES = set().union(*(q.exposure | q.outcome | q.exclusion | q.lab for q in QUESTIONS))


# ---------------- views ----------------
def view_record(r: Record) -> V:
    return V(r.record_id, r.kind, r.system, r.code, T.CANONICAL_MAP[(r.system, r.code)], r.onset_day,
             r.verification, r.negated, r.experiencer, r.med_event, r.value, r.unit, r.ref_high)


def view_fact(fid: int, f: dict, maps_to: dict) -> V:
    """Graph fact with the graph's property-default semantics (absent property -> default)."""
    from .adapters.graph import KIND
    return V(fid, KIND[f["rel"]], f["system"], f["code"], maps_to.get((f["system"], f["code"]), 0), f["valid_from"],
             f.get("verification_status", "confirmed"), f.get("negated", False), f.get("experiencer", "patient"),
             f.get("event_kind", "administered") if f["rel"] == "HAS_MEDICATION" else None,
             f.get("value"), f.get("unit"), f.get("ref_high"))


def matches(v: V, codes, mode: str = "source") -> bool:
    """mode: source = source code in set; std = mapped standard concept in the (canonical) standard set, as in a
    harmonised graph/CDM query; hybrid = either (robust to a degraded ConceptMap)."""
    src = (v.system, v.code) in codes
    std = bool(v.std) and v.std in T.std_set(codes)
    return src if mode == "source" else std if mode == "std" else (src or std)


def _canon(value, unit):
    return None if value is None else value * T.UCUM_TO_CANONICAL.get(unit or "", 1.0)


# ---------------- role predicates (shared by oracle, verifier and evidence check) ----------------
def is_exposure(q, v, mode="source"):
    return v.kind == "medication" and v.med_event == "administered" and matches(v, q.exposure, mode) \
        and v.day is not None


def _pt(v):
    return v.experiencer == "patient" and not v.negated and v.day is not None


def is_outcome(q, v, t0, mode="source", status="confirmed"):
    return v.kind == "condition" and matches(v, q.outcome, mode) and _pt(v) and v.verification == status \
        and t0 + q.window[0] <= v.day <= t0 + q.window[1]


def is_lab(q, v, t0, mode="source"):
    if not (v.kind == "lab" and matches(v, q.lab, mode) and v.day is not None and v.value is not None):
        return False
    uln = _canon(v.ref_high, v.unit) if v.ref_high is not None else T.DEFAULT_ALT_ULN
    return t0 + q.lab_window[0] <= v.day <= t0 + q.lab_window[1] and _canon(v.value, v.unit) > q.lab_factor * uln


def is_exclusion(q, v, t0, mode="source"):
    return v.kind == "condition" and matches(v, q.exclusion, mode) and _pt(v) and v.verification == "confirmed" \
        and t0 + q.exclusion_window[0] <= v.day <= t0 + q.exclusion_window[1]


def index_day(q: Question, views: list[V], obs_start: int, obs_end: int, mode="source"):
    """(t0, index view) or None if the patient is not at risk (no index, too little look-back/follow-up)."""
    admins = sorted((v for v in views if is_exposure(q, v, mode) and obs_start <= v.day <= obs_end),
                    key=lambda v: (v.day, str(v.ref)))
    if q.unexposed:
        if admins:
            return None
        t0, idx = obs_start + q.lookback, None
    else:
        if not admins:
            return None
        idx = admins[0]
        t0 = idx.day
    if t0 - obs_start < q.lookback or obs_end - t0 < q.followup:
        return None
    return t0, idx


def at_risk(q: Question, views: list[V], obs_start: int, obs_end: int, mode="source") -> bool:
    """Denominator of an incidence proportion: indexed, enough observation, and no prior exclusion."""
    ix = index_day(q, views, obs_start, obs_end, mode)
    return ix is not None and not (q.exclusion and any(is_exclusion(q, v, ix[0], mode) for v in views))


def evaluate(q: Question, views: list[V], obs_start: int, obs_end: int, mode="source") -> Decision:
    ix = index_day(q, views, obs_start, obs_end, mode)
    if ix is None:
        return Decision(False)
    t0, idx = ix
    ev = {} if idx is None else {"exposure": idx.ref}
    if q.lab:
        labs = [v for v in views if is_lab(q, v, t0, mode)]
        if not labs:
            return Decision(False)
        ev["lab"] = labs[0].ref
    conf = [v for v in views if is_outcome(q, v, t0, mode)]
    if q.outcome_status == "suspected_only":
        sus = [v for v in views if is_outcome(q, v, t0, mode, status="provisional")]
        if not sus or conf:
            return Decision(False)
        ev["outcome"] = sus[0].ref
    else:
        if not conf:
            return Decision(False)
        ev["outcome"] = conf[0].ref
    if q.exclusion and any(is_exclusion(q, v, t0, mode) for v in views):
        return Decision(False)
    return Decision(True, ev)


def oracle(q: Question, p: Patient) -> Decision:
    return evaluate(q, [view_record(r) for r in p.truth], p.obs_start, p.obs_end)


def oracle_at_risk(q: Question, p: Patient) -> bool:
    return at_risk(q, [view_record(r) for r in p.truth], p.obs_start, p.obs_end)
