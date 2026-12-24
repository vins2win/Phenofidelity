"""Adapter contract shared by all representations."""
from __future__ import annotations

from dataclasses import dataclass

from .. import terminology as T
from ..model import Patient, Record
from ..phenotypes import Decision

CONDITION_FEATURES = ["concept", "verification", "clinical_status", "abatement_day", "negated", "experiencer",
                      "onset_day"]
MED_FEATURES = ["concept", "med_event", "onset_day"]
LAB_FEATURES = ["concept", "onset_day", "value", "unit", "ref_high"]


def record_features(r: Record) -> dict:
    """Reference feature values of a documented source record (concept via canonical map)."""
    f = {"concept": T.CANONICAL_MAP[(r.system, r.code)], "onset_day": r.onset_day}
    if r.kind == "condition":
        f.update(verification=r.verification, clinical_status=r.clinical_status, abatement_day=r.abatement_day,
                 negated=r.negated, experiencer=r.experiencer)
    elif r.kind == "medication":
        f.update(med_event=r.med_event)
    else:
        f.update(value=r.value, unit=r.unit, ref_high=r.ref_high)
    return f


@dataclass
class Assertion:
    """A representation's native assertion read back into the neutral feature space."""

    patient_id: str
    kind: str
    system: str
    code: str
    day: int | None  # the date the representation would use for temporal logic
    features: dict
    source_ids: tuple | None  # exact source identifiers carried natively; None if not representable
    native_ref: str


@dataclass
class Resolution:
    candidates: list | None  # source record ids carried natively; None -> resolve by natural key
    code: str | None
    day: int | None
    value: float | None
    patient_id: str | None = None
    match: dict | None = None  # extra natural-key discriminators the representation can express


class Adapter:
    name = "abstract"
    carries_source_id = True

    def load(self, patients: list[Patient], mapping_name: str) -> None:
        raise NotImplementedError

    def apply_change(self, change) -> None:
        raise NotImplementedError

    def query(self, family: str, patients: list[Patient]) -> dict[str, Decision]:
        raise NotImplementedError

    def readback(self) -> list[Assertion]:
        raise NotImplementedError

    def resolve(self, ref: str) -> Resolution:
        raise NotImplementedError

    def run_lifecycle(self, patients: list[Patient]) -> None:
        for p in patients:
            for ch in p.changes:
                self.apply_change(ch)
