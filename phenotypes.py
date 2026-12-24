"""Source-neutral phenotype specifications q = (I, X, T, C, O) and the ground-truth oracle.

The oracle evaluates the specification directly on the latent clinical truth (no database),
so no representation under test judges itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import terminology as T
from .model import STUDY_END, Patient, Record

PHENOTYPES = {
    "F1": {
        "id": "pf.liver.drug_associated.v1",
        "name": "Medication-associated liver event",
        "index": {"kind": "medication", "codes": "PARACETAMOL", "med_event": "administered", "first": True},
        "inclusion": [
            {"id": "I1", "kind": "lab", "codes": "ALT", "value": "> 3 x ref_high (fallback ULN 40 U/L)",
             "window": "index + [0d, 90d]"},
            {"id": "I2", "kind": "condition", "codes": "TOXIC_LIVER (K71.*)", "verification": "confirmed",
             "experiencer": "patient", "negated": False, "window": "onset in index + [0d, 180d]"},
        ],
        "exclusion": [{"id": "X1", "kind": "condition", "codes": "LIVER_EXCLUSION (K70.*, B16-B18)",
                       "verification": "confirmed", "experiencer": "patient", "negated": False,
                       "window": "onset in index - [365d, 0d]"}],
        "observation": {"min_lookback": "365d", "min_followup": "180d"},
        "criteria": ["INDEX", "I1", "I2"],
    },
    "F2": {
        "id": "pf.ckd.chronic_reduced_egfr.v1",
        "name": "CKD progression (sustained eGFR < 60)",
        "inclusion": [{"id": "C1/C2", "kind": "lab pair", "codes": "EGFR",
                       "value": "< 60 mL/min/1.73m2 for both", "temporal": "C2 - C1 >= 90d; all eGFR in "
                       "[C1, C2] < 60"}],
        "exclusion": [{"id": "X1", "kind": "condition", "codes": "AKI (N17.*)", "verification": "confirmed",
                       "experiencer": "patient", "negated": False, "window": "onset within 14d of C1 or C2"}],
        "observation": {"within": "observation period"},
        "criteria": ["C1", "C2"],
    },
    "F3": {
        "id": "pf.dx_assertion.t2dm_active.v1",
        "name": "Diagnosis assertion (active confirmed T2DM)",
        "inclusion": [{"id": "I1", "kind": "condition", "codes": "T2DM (E11.*)", "verification": "confirmed",
                       "experiencer": "patient", "negated": False, "clinical_status": "active at 2025-12-31",
                       "window": "onset <= 2025-12-31"}],
        "exclusion": [],
        "observation": {},
        "criteria": ["I1"],
    },
}

FAMILIES = ["F1", "F2", "F3"]

# Source code sets referenced by each family (for semantic-fidelity scoping)
FAMILY_CODES = {
    "F1": T.PARACETAMOL | T.ALT | T.TOXIC_LIVER | T.LIVER_EXCLUSION,
    "F2": T.EGFR | T.AKI,
    "F3": T.T2DM,
}

# Phenotype-relevant semantic features R_q per record kind (weight 1 each; all others weight 0)
FAMILY_FEATURES = {
    "F1": {"condition": ["concept", "verification", "negated", "experiencer", "onset_day"],
           "medication": ["concept", "med_event", "onset_day"],
           "lab": ["concept", "onset_day", "value", "unit", "ref_high"]},
    "F2": {"condition": ["concept", "verification", "negated", "experiencer", "onset_day"],
           "lab": ["concept", "onset_day", "value", "unit"]},
    "F3": {"condition": ["concept", "verification", "clinical_status", "abatement_day", "negated",
                         "experiencer", "onset_day"]},
}

F3_REF_DAY = STUDY_END


@dataclass
class Decision:
    member: bool
    evidence: dict = field(default_factory=dict)  # criterion id -> representation-native reference


# ---------------- oracle ----------------
def _is_patient_confirmed(r: Record) -> bool:
    return r.verification == "confirmed" and r.experiencer == "patient" and not r.negated


def _canon_value(r: Record) -> float | None:
    return None if r.value is None else r.value * T.UCUM_TO_CANONICAL[r.unit]


def oracle_f1(p: Patient, recs: list[Record]) -> Decision:
    admins = sorted((r for r in recs if r.kind == "medication" and (r.system, r.code) in T.PARACETAMOL
                     and r.med_event == "administered" and p.obs_start <= r.onset_day <= p.obs_end),
                    key=lambda r: r.onset_day)
    if not admins:
        return Decision(False)
    idx = admins[0]
    t0 = idx.onset_day
    if t0 - p.obs_start < 365 or p.obs_end - t0 < 180:
        return Decision(False)
    i1 = [r for r in recs if r.kind == "lab" and (r.system, r.code) in T.ALT and t0 <= r.onset_day <= t0 + 90
          and _canon_value(r) > 3 * ((r.ref_high * T.UCUM_TO_CANONICAL[r.unit]) if r.ref_high is not None
                                     else T.DEFAULT_ALT_ULN)]
    i2 = [r for r in recs if r.kind == "condition" and (r.system, r.code) in T.TOXIC_LIVER
          and _is_patient_confirmed(r) and r.onset_day is not None and t0 <= r.onset_day <= t0 + 180]
    x1 = [r for r in recs if r.kind == "condition" and (r.system, r.code) in T.LIVER_EXCLUSION
          and _is_patient_confirmed(r) and r.onset_day is not None and t0 - 365 <= r.onset_day <= t0]
    member = bool(i1 and i2 and not x1)
    return Decision(member, {"INDEX": idx.record_id, "I1": i1[0].record_id if i1 else None,
                             "I2": i2[0].record_id if i2 else None} if member else {})


def ckd_pairs(labs: list[tuple[int, float, object]], akis: list[int]):
    """labs: (day, canonical value, ref). Returns the earliest qualifying (ref_a, ref_b) or None."""
    labs = sorted(labs, key=lambda x: (x[0], x[1]))
    for a in labs:
        if a[1] >= 60:
            continue
        for b in labs:
            if b[0] - a[0] < 90 or b[1] >= 60:
                continue
            if any(a[0] <= c[0] <= b[0] and c[1] >= 60 for c in labs):
                continue  # sustained: every eGFR in [C1, C2] must be < 60
            if any(abs(d - a[0]) <= 14 or abs(d - b[0]) <= 14 for d in akis):
                continue
            return a[2], b[2]
    return None


def oracle_f2(p: Patient, recs: list[Record]) -> Decision:
    labs = sorted(((r.onset_day, _canon_value(r), r.record_id) for r in recs
                   if r.kind == "lab" and (r.system, r.code) in T.EGFR
                   and p.obs_start <= r.onset_day <= p.obs_end), key=lambda x: (x[0], x[1]))
    akis = [r.onset_day for r in recs if r.kind == "condition" and (r.system, r.code) in T.AKI
            and _is_patient_confirmed(r) and r.onset_day is not None]
    pair = ckd_pairs(labs, akis)
    return Decision(True, {"C1": pair[0], "C2": pair[1]}) if pair else Decision(False)


def oracle_f3(p: Patient, recs: list[Record]) -> Decision:
    for r in recs:
        if (r.kind == "condition" and (r.system, r.code) in T.T2DM and _is_patient_confirmed(r)
                and r.clinical_status == "active" and r.onset_day is not None and r.onset_day <= F3_REF_DAY
                and (r.abatement_day is None or r.abatement_day > F3_REF_DAY)):
            return Decision(True, {"I1": r.record_id})
    return Decision(False)


ORACLES = {"F1": oracle_f1, "F2": oracle_f2, "F3": oracle_f3}


def oracle(family: str, p: Patient) -> Decision:
    """Ground truth: final clinical truth (after any lifecycle changes)."""
    return ORACLES[family](p, p.truth)
