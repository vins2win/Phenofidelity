"""Representation-neutral latent clinical history model (the benchmark fixture, not a standard)."""
from __future__ import annotations

import copy
import datetime as _dt
from dataclasses import dataclass, field, replace

EPOCH = _dt.date(2018, 1, 1)
STUDY_END = 2921  # 2025-12-31 as day offset from EPOCH


def day_to_iso(day: int | None) -> str | None:
    return None if day is None else (EPOCH + _dt.timedelta(days=day)).isoformat()


def iso_to_day(iso: str | None) -> int | None:
    return None if iso is None else (_dt.date.fromisoformat(iso[:10]) - EPOCH).days


@dataclass
class Record:
    """One documented clinical statement. `record_id` is the originating source-system identifier."""

    record_id: str
    patient_id: str
    kind: str  # condition | medication | lab
    system: str  # ICD10GM | ATC | LOINC
    code: str
    onset_day: int | None  # clinical onset / effective time / administration time
    recorded_day: int  # documentation / issue time
    verification: str = "confirmed"  # confirmed | provisional
    clinical_status: str = "active"  # active | resolved
    abatement_day: int | None = None
    negated: bool = False
    experiencer: str = "patient"  # patient | family
    med_event: str | None = None  # prescribed | administered
    value: float | None = None
    unit: str | None = None
    ref_low: float | None = None
    ref_high: float | None = None
    is_resend: bool = False  # duplicate transmission of an existing source record (same record_id)

    def clone(self, **changes) -> "Record":
        return replace(self, **changes)

    @property
    def key_day(self) -> int:
        return self.onset_day if self.onset_day is not None else self.recorded_day


@dataclass
class Change:
    """Post-load lifecycle event on a source record."""

    kind: str  # correct | delete
    record_id: str
    patient_id: str
    before: Record
    after: Record | None  # None for delete


@dataclass
class Patient:
    patient_id: str
    birth_year: int
    sex: str
    obs_start: int
    obs_end: int
    truth: list[Record] = field(default_factory=list)  # clinical truth used by the oracle
    doc: list[Record] = field(default_factory=list)  # what the source systems emit at initial load
    changes: list[Change] = field(default_factory=list)  # lifecycle events after initial load

    def final_doc(self) -> list[Record]:
        """Documentation state after all lifecycle changes (resends excluded)."""
        by_id = {r.record_id: r for r in self.doc if not r.is_resend}
        for ch in self.changes:
            if ch.kind == "delete":
                by_id.pop(ch.record_id, None)
            else:
                by_id[ch.record_id] = ch.after
        return list(by_id.values())

    def copy(self) -> "Patient":
        return copy.deepcopy(self)
