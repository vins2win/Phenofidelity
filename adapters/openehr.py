"""openEHR adapter: renders latent records as versioned COMPOSITIONs using CKM archetypes and evaluates
phenotypes via AQL-style archetype-path retrieval. Archetype node ids are written as named paths for
readability. AQL has no UCUM conversion and no cross-composition temporal join, so (i) magnitude predicates
are restricted to the canonical unit and (ii) temporal joins are executed in the harness (expressivity gap).
"""
from __future__ import annotations

import uuid
from collections import defaultdict

from .. import terminology as T
from ..model import Record, day_to_iso, iso_to_day
from ..phenotypes import F3_REF_DAY, Decision, ckd_pairs
from .base import Adapter, Assertion, Resolution

PROBLEM = "openEHR-EHR-EVALUATION.problem_diagnosis.v1"
EXCLUSION = "openEHR-EHR-EVALUATION.exclusion_specific.v1"
FAMILY = "openEHR-EHR-EVALUATION.family_history.v2"
ORDER = "openEHR-EHR-INSTRUCTION.medication_order.v3"
MED_ACTION = "openEHR-EHR-ACTION.medication.v1"
LAB = "openEHR-EHR-OBSERVATION.laboratory_test_result.v1"
ANALYTE = "openEHR-EHR-CLUSTER.laboratory_test_analyte.v1"
QUALIFIER = "openEHR-EHR-CLUSTER.problem_qualifier.v2"
TERM = {"ICD10GM": "ICD-10-GM", "ATC": "ATC", "LOINC": "LOINC"}
TERM_REV = {v: k for k, v in TERM.items()}
CERTAINTY = {"confirmed": "Confirmed", "provisional": "Suspected"}
CERTAINTY_REV = {v: k for k, v in CERTAINTY.items()}
P_NAME = "/data/items[Problem/Diagnosis name]/value"
P_ONSET = "/data/items[Date/time of onset]/value"
P_RESOLVED = "/data/items[Date/time of resolution]/value"
P_CERT = "/data/items[Diagnostic certainty]/value"
P_STATUS = f"/data/items[{QUALIFIER}]/items[Active/Inactive]/value"
P_PHASE = f"/data/items[{QUALIFIER}]/items[Resolution phase]/value"
X_STMT = "/data/items[Exclusion statement]/value"
X_PROBLEM = "/data/items[Problem/diagnosis]/value"
FH_REL = "/data/items[Per family member]/items[Relationship]/value"
FH_PROBLEM = "/data/items[Per family member]/items[Clinical history]/items[Problem/diagnosis name]/value"
FH_ONSET = "/data/items[Per family member]/items[Clinical history]/items[Onset]/value"
MO_ITEM = "/activities[Order]/description/items[Medication item]/value"
MO_TIME = "/activities[Order]/timing/value"
MA_ITEM = "/description/items[Medication item]/value"
MA_STATE = "/ism_transition/current_state/value"
MA_TIME = "/time/value"
L_TIME = "/data/events[Any event]/time/value"
L_ANALYTE = f"/data/events[Any event]/data/items[{ANALYTE}]/items[Analyte name]/value"
L_RESULT = f"/data/events[Any event]/data/items[{ANALYTE}]/items[Analyte result]/value"


def _coded(system, code):
    return {"terminology_id": TERM[system], "code_string": code}


def _uncode(v):
    return TERM_REV[v["terminology_id"]], v["code_string"]


class OpenEhrAdapter(Adapter):
    name = "openEHR"

    def __init__(self):
        self.versioned: dict[str, list[dict]] = {}  # versioned_object uid -> versions
        self.by_ehr: dict[str, list[str]] = defaultdict(list)
        self.by_feeder: dict[str, list[str]] = defaultdict(list)
        self.ehr_status: dict[str, dict] = {}

    # ---------- rendering ----------
    def to_entry(self, r: Record) -> dict:
        if r.kind == "condition" and r.experiencer == "family":
            d = {FH_REL: "Family member", FH_PROBLEM: _coded(r.system, r.code)}
            if r.onset_day is not None:
                d[FH_ONSET] = day_to_iso(r.onset_day)
            return {"archetype_node_id": FAMILY, "data": d}
        if r.kind == "condition" and r.negated:
            return {"archetype_node_id": EXCLUSION,
                    "data": {X_STMT: "No known diagnosis", X_PROBLEM: _coded(r.system, r.code)}}
        if r.kind == "condition":
            d = {P_NAME: _coded(r.system, r.code)}
            if r.verification is not None:
                d[P_CERT] = CERTAINTY[r.verification]
            if r.clinical_status is not None:
                d[P_STATUS] = "Active" if r.clinical_status == "active" else "Inactive"
            if r.clinical_status == "resolved":
                d[P_PHASE] = "Resolved"
            if r.onset_day is not None:
                d[P_ONSET] = day_to_iso(r.onset_day)
            if r.abatement_day is not None:
                d[P_RESOLVED] = day_to_iso(r.abatement_day)
            return {"archetype_node_id": PROBLEM, "data": d}
        if r.kind == "medication":
            if r.med_event == "administered":
                return {"archetype_node_id": MED_ACTION, "data": {
                    MA_ITEM: _coded(r.system, r.code), MA_STATE: {"value": "completed", "code_string": "532"},
                    MA_TIME: day_to_iso(r.onset_day)}}
            return {"archetype_node_id": ORDER, "data": {MO_ITEM: _coded(r.system, r.code),
                                                         MO_TIME: day_to_iso(r.onset_day)}}
        q = {"magnitude": r.value, "units": r.unit}
        if r.ref_low is not None or r.ref_high is not None:
            q["normal_range"] = {"lower": r.ref_low, "upper": r.ref_high}
        return {"archetype_node_id": LAB, "data": {L_TIME: day_to_iso(r.onset_day),
                                                   L_ANALYTE: _coded(r.system, r.code), L_RESULT: q}}

    def _composition(self, r: Record, uid: str, version: int, lifecycle="complete") -> dict:
        return {"uid": f"{uid}::pf.local::{version}", "archetype_node_id": "openEHR-EHR-COMPOSITION.encounter.v1",
                "lifecycle_state": lifecycle, "context": {"start_time": day_to_iso(r.recorded_day)},
                "feeder_audit": {"originating_system_item_ids": [{"id": r.record_id, "type": "pf-source"}]},
                "content": [self.to_entry(r)]}

    def load(self, patients, mapping_name):
        for p in patients:
            ehr_id = f"ehr-{p.patient_id}"
            self.ehr_status[p.patient_id] = {"ehr_id": ehr_id, "other_details": {
                "episode_start": day_to_iso(p.obs_start), "episode_end": day_to_iso(p.obs_end)}}
            for r in p.doc:  # the REST API has no identifier-based de-duplication: every message commits
                uid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{r.record_id}-{len(self.by_feeder[r.record_id])}"))
                self.versioned[uid] = [self._composition(r, uid, 1)]
                self.by_ehr[p.patient_id].append(uid)
                self.by_feeder[r.record_id].append(uid)

    def apply_change(self, ch):
        for uid in self.by_feeder.get(ch.record_id, []):  # located via AQL on feeder_audit
            versions = self.versioned[uid]
            n = len(versions) + 1
            if ch.kind == "correct":
                versions.append(self._composition(ch.after, uid, n))
            else:
                deleted = dict(versions[-1]); deleted["uid"] = f"{uid}::pf.local::{n}"
                deleted["lifecycle_state"] = "deleted"
                versions.append(deleted)

    # ---------- AQL-style retrieval ----------
    def _entries(self, pid, archetype):
        """SELECT c/uid, e FROM EHR[ehr_id] CONTAINS COMPOSITION c CONTAINS <archetype> e (latest, not deleted)."""
        out = []
        for uid in self.by_ehr.get(pid, []):
            c = self.versioned[uid][-1]
            if c["lifecycle_state"] == "deleted":
                continue
            for e in c["content"]:
                if e["archetype_node_id"] == archetype:
                    out.append((uid, c, e["data"]))
        return out

    def _period(self, pid):
        od = self.ehr_status[pid]["other_details"]
        return iso_to_day(od["episode_start"]), iso_to_day(od["episode_end"])

    @staticmethod
    def _problem_day(c, d):
        return iso_to_day(d.get(P_ONSET) or c["context"]["start_time"])

    def _confirmed(self, pid, codes):
        return [(u, c, d) for u, c, d in self._entries(pid, PROBLEM)
                if _uncode(d[P_NAME]) in codes and d.get(P_CERT) == "Confirmed"]

    def query(self, family, patients):
        return {p.patient_id: getattr(self, f"_{family.lower()}")(p.patient_id) for p in patients}

    def _f1(self, pid):
        start, end = self._period(pid)
        admins = sorted(((iso_to_day(d[MA_TIME]), u) for u, c, d in self._entries(pid, MED_ACTION)
                         if _uncode(d[MA_ITEM]) in T.PARACETAMOL and d[MA_STATE]["code_string"] == "532"
                         and start <= iso_to_day(d[MA_TIME]) <= end))
        if not admins:
            return Decision(False)
        t0, idx = admins[0]
        if t0 - start < 365 or end - t0 < 180:
            return Decision(False)
        i1 = []
        for u, c, d in self._entries(pid, LAB):
            q = d[L_RESULT]
            if _uncode(d[L_ANALYTE]) in T.ALT and q["units"] == "U/L" and t0 <= iso_to_day(d[L_TIME]) <= t0 + 90:
                uln = (q.get("normal_range") or {}).get("upper") or T.DEFAULT_ALT_ULN
                if q["magnitude"] > 3 * uln:
                    i1.append(u)
        i2 = [u for u, c, d in self._confirmed(pid, T.TOXIC_LIVER) if t0 <= self._problem_day(c, d) <= t0 + 180]
        x1 = [u for u, c, d in self._confirmed(pid, T.LIVER_EXCLUSION) if t0 - 365 <= self._problem_day(c, d) <= t0]
        if i1 and i2 and not x1:
            return Decision(True, {"INDEX": idx, "I1": i1[0], "I2": i2[0]})
        return Decision(False)

    def _f2(self, pid):
        start, end = self._period(pid)
        labs = sorted(((iso_to_day(d[L_TIME]), d[L_RESULT]["magnitude"], u) for u, c, d in self._entries(pid, LAB)
                       if _uncode(d[L_ANALYTE]) in T.EGFR and d[L_RESULT]["units"] == "mL/min/{1.73_m2}"
                       and start <= iso_to_day(d[L_TIME]) <= end), key=lambda x: (x[0], x[1]))
        akis = [self._problem_day(c, d) for u, c, d in self._confirmed(pid, T.AKI)]
        pair = ckd_pairs(labs, akis)
        return Decision(True, {"C1": pair[0], "C2": pair[1]}) if pair else Decision(False)

    def _f3(self, pid):
        for u, c, d in self._confirmed(pid, T.T2DM):
            ab = iso_to_day(d.get(P_RESOLVED))
            if d.get(P_STATUS) == "Active" and d.get(P_PHASE) != "Resolved" and self._problem_day(c, d) <= F3_REF_DAY \
                    and (ab is None or ab > F3_REF_DAY):
                return Decision(True, {"I1": u})
        return Decision(False)

    # ---------- read-back, evidence ----------
    def _assert(self, uid) -> Assertion | None:
        c = self.versioned[uid][-1]
        if c["lifecycle_state"] == "deleted":
            return None
        e = c["content"][0]
        d, a = e["data"], e["archetype_node_id"]
        sid = tuple(x["id"] for x in c["feeder_audit"]["originating_system_item_ids"])
        pid = sid[0].split("-R")[0]
        ctx_day = iso_to_day(c["context"]["start_time"])
        if a == PROBLEM:
            s, code = _uncode(d[P_NAME])
            status = d.get(P_STATUS)
            f = {"verification": CERTAINTY_REV.get(d.get(P_CERT)), "negated": False, "experiencer": "patient",
                 "clinical_status": "resolved" if d.get(P_PHASE) == "Resolved" or status == "Inactive"
                 else ("active" if status == "Active" else None),
                 "abatement_day": iso_to_day(d.get(P_RESOLVED)), "onset_day": iso_to_day(d.get(P_ONSET))}
            kind, day = "condition", self._problem_day(c, d)
        elif a == EXCLUSION:
            s, code = _uncode(d[X_PROBLEM])
            f = {"verification": "confirmed", "negated": True, "experiencer": "patient", "clinical_status": "active",
                 "abatement_day": None, "onset_day": None}
            kind, day = "condition", ctx_day
        elif a == FAMILY:
            s, code = _uncode(d[FH_PROBLEM])
            onset = iso_to_day(d.get(FH_ONSET))
            f = {"verification": "confirmed", "negated": False, "experiencer": "family", "clinical_status": "active",
                 "abatement_day": None, "onset_day": onset}
            kind, day = "condition", onset if onset is not None else ctx_day
        elif a == MED_ACTION:
            s, code = _uncode(d[MA_ITEM])
            day = iso_to_day(d[MA_TIME])
            f, kind = {"med_event": "administered", "onset_day": day}, "medication"
        elif a == ORDER:
            s, code = _uncode(d[MO_ITEM])
            day = iso_to_day(d[MO_TIME])
            f, kind = {"med_event": "prescribed", "onset_day": day}, "medication"
        else:
            s, code = _uncode(d[L_ANALYTE])
            q = d[L_RESULT]
            day = iso_to_day(d[L_TIME])
            f = {"onset_day": day, "value": q["magnitude"], "unit": q["units"],
                 "ref_high": (q.get("normal_range") or {}).get("upper")}
            kind = "lab"
        f["concept"] = T.CANONICAL_MAP[(s, code)]
        return Assertion(pid, kind, s, code, day, f, sid, uid)

    def readback(self):
        return [a for uid in self.versioned if (a := self._assert(uid)) is not None]

    def resolve(self, ref):
        a = self._assert(ref)
        if a is None:
            return Resolution([], None, None, None)
        return Resolution(list(a.source_ids), a.code, a.day, a.features.get("value"))
