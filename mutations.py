"""Twelve controlled semantic mutation operators (v1).

Layer semantics
  truth     : the clinical meaning changes (applied to truth and documentation) -> oracle changes
  doc       : only the documentation / transformation input changes -> oracle unchanged
  mapping   : the terminology ConceptMap used by harmonising ETLs changes -> oracle unchanged
  lifecycle : truth changes *after* the initial load; representations receive an update/delete event
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from . import terminology as T
from .model import STUDY_END, Change, Patient, Record
from .phenotypes import FAMILY_CODES

PHENO_CODES = set().union(*FAMILY_CODES.values())
LAB_CODES = T.ALT | T.EGFR


@dataclass(frozen=True)
class Mutation:
    id: str
    name: str
    layer: str


MUTATIONS = [
    Mutation("M0", "No mutation (baseline)", "none"),
    Mutation("M1", "Confirmed -> suspected", "truth"),
    Mutation("M2", "Active -> resolved", "truth"),
    Mutation("M3", "Patient -> family member", "truth"),
    Mutation("M4", "Positive -> negated", "truth"),
    Mutation("M5", "Administration -> prescription only", "truth"),
    Mutation("M6", "Onset/effective time -> recorded time", "doc"),
    Mutation("M7", "Alternative laboratory unit", "doc"),
    Mutation("M8", "Reference interval removed", "doc"),
    Mutation("M9", "Event re-sent (duplicate)", "doc"),
    Mutation("M10", "ConceptMap degraded", "mapping"),
    Mutation("M11", "Source event corrected after load", "lifecycle"),
    Mutation("M12", "Source event entered-in-error after load", "lifecycle"),
    # documentation-level counterparts of M1-M5: the modifier is not documented, clinical truth is unchanged
    Mutation("M1d", "Verification status not documented", "doc"),
    Mutation("M2d", "Clinical status not documented", "doc"),
    Mutation("M3d", "Family history documented as patient condition", "doc"),
    Mutation("M4d", "Negation not documented", "doc"),
    Mutation("M5d", "Prescription documented as administration", "doc"),
]
BY_ID = {m.id: m for m in MUTATIONS}
PRIMARY = [m.id for m in MUTATIONS if m.id != "M0" and not m.id.endswith("d")]
SUPPLEMENTARY = [m.id for m in MUTATIONS if m.id.endswith("d")]


def _rel(r: Record, codes=PHENO_CODES) -> bool:
    return (r.system, r.code) in codes and not r.is_resend


def _pt_cond(r: Record) -> bool:
    return r.kind == "condition" and r.experiencer == "patient" and not r.negated


def _set_both(p: Patient, rid: str, **changes):
    for layer in (p.truth, p.doc):
        for i, r in enumerate(layer):
            if r.record_id == rid:
                layer[i] = r.clone(**changes)


def _set_doc(p: Patient, rid: str, **changes):
    for i, r in enumerate(p.doc):
        if r.record_id == rid and not r.is_resend:
            p.doc[i] = r.clone(**changes)


def _abnormal(r: Record) -> bool:
    if (r.system, r.code) in T.ALT:
        return r.value > 3 * (r.ref_high or T.DEFAULT_ALT_ULN)
    return r.value < 60


def _corrected(r: Record, rng: random.Random) -> dict:
    if r.kind == "lab":
        if (r.system, r.code) in T.ALT:
            uln = r.ref_high or T.DEFAULT_ALT_ULN
            v = uln * (rng.uniform(0.4, 1.0) if _abnormal(r) else rng.uniform(3.2, 6.0))
        else:
            v = rng.uniform(65, 90) if _abnormal(r) else rng.uniform(40, 55)
        return {"value": float(round(v))}
    return {"verification": "provisional"}


def apply(mutation_id: str, patients: list[Patient], seed: int, rate: float = 0.25, codes=PHENO_CODES) -> dict:
    """Mutates patients in place. Returns run configuration (mapping name, affected record count).
    `codes` is the set of phenotype-relevant source codes eligible for mutation."""
    rng = random.Random(f"{seed}-{mutation_id}")
    n = 0
    mapping = "degraded" if mutation_id == "M10" else "canonical"
    if mutation_id == "M0":
        return {"mapping": mapping, "affected": 0}
    if mutation_id == "M10":
        n = sum((r.system, r.code) in T.DEGRADED_OVERRIDES for p in patients for r in p.doc if _rel(r, codes))
        return {"mapping": mapping, "affected": n}
    for p in patients:
        for r in list(p.truth):
            if not _rel(r, codes):
                continue
            hit = rng.random() < rate
            if mutation_id == "M1" and _pt_cond(r) and r.verification == "confirmed":
                if hit:
                    _set_both(p, r.record_id, verification="provisional"); n += 1
            elif mutation_id == "M2" and _pt_cond(r) and r.clinical_status == "active":
                if hit:
                    ab = min(STUDY_END - 1, r.key_day + rng.randint(30, 400)) if rng.random() < 0.5 else None
                    _set_both(p, r.record_id, clinical_status="resolved", abatement_day=ab); n += 1
            elif mutation_id == "M3" and _pt_cond(r):
                if hit:
                    _set_both(p, r.record_id, experiencer="family"); n += 1
            elif mutation_id == "M4" and _pt_cond(r):
                if hit:
                    _set_both(p, r.record_id, negated=True); n += 1
            elif mutation_id == "M5" and r.kind == "medication" and r.med_event == "administered":
                if hit:
                    _set_both(p, r.record_id, med_event="prescribed"); n += 1
            elif mutation_id == "M6" and r.kind in ("condition", "lab") and r.onset_day is not None:
                if hit:
                    if r.kind == "condition":
                        _set_doc(p, r.record_id, onset_day=None)
                    else:
                        _set_doc(p, r.record_id, onset_day=r.recorded_day)
                    n += 1
            elif mutation_id == "M7" and (r.system, r.code) in LAB_CODES:
                if hit:
                    f = T.UCUM_TO_CANONICAL[T.ALT_UNIT[r.code]]
                    conv = (lambda x: None if x is None else round(x / f, 2))
                    _set_doc(p, r.record_id, unit=T.ALT_UNIT[r.code], value=conv(r.value),
                             ref_low=conv(r.ref_low), ref_high=conv(r.ref_high)); n += 1
            elif mutation_id == "M8" and (r.system, r.code) in LAB_CODES:
                if hit:
                    _set_doc(p, r.record_id, ref_low=None, ref_high=None); n += 1
            elif mutation_id == "M9":
                if hit:
                    resend_day = r.recorded_day + rng.randint(30, 200)
                    dup = r.clone(is_resend=True, recorded_day=resend_day)
                    if r.kind in ("lab", "medication"):
                        dup = dup.clone(onset_day=resend_day)
                    p.doc.append(dup); n += 1
            elif mutation_id == "M11" and (r.kind == "lab" and (r.system, r.code) in LAB_CODES
                                           or _pt_cond(r) and r.verification == "confirmed"):
                if hit:
                    after = r.clone(**_corrected(r, rng))
                    p.changes.append(Change("correct", r.record_id, p.patient_id, r, after))
                    p.truth = [after if t.record_id == r.record_id else t for t in p.truth]; n += 1
            elif mutation_id == "M12":
                if hit:
                    p.changes.append(Change("delete", r.record_id, p.patient_id, r, None))
                    p.truth = [t for t in p.truth if t.record_id != r.record_id]; n += 1
            elif mutation_id == "M1d" and _pt_cond(r):
                if hit:
                    _set_doc(p, r.record_id, verification=None); n += 1
            elif mutation_id == "M2d" and _pt_cond(r):
                if hit:
                    _set_doc(p, r.record_id, clinical_status=None); n += 1
            elif mutation_id == "M3d" and r.kind == "condition" and r.experiencer == "family":
                if hit:
                    _set_doc(p, r.record_id, experiencer="patient"); n += 1
            elif mutation_id == "M4d" and r.kind == "condition" and r.negated:
                if hit:
                    _set_doc(p, r.record_id, negated=False); n += 1
            elif mutation_id == "M5d" and r.kind == "medication" and r.med_event == "prescribed":
                if hit:
                    _set_doc(p, r.record_id, med_event="administered"); n += 1
    return {"mapping": mapping, "affected": n}
