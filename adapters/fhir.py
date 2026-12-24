"""FHIR R4 adapter: renders latent records as FHIR resources and evaluates phenotypes with CQL semantics
(UCUM-aware Quantity comparison, verificationStatus/clinicalStatus filters, onset->recordedDate fallback).
"""
from __future__ import annotations

from collections import defaultdict

from .. import terminology as T
from ..model import Record, day_to_iso, iso_to_day
from ..phenotypes import F3_REF_DAY, Decision, ckd_pairs
from .base import Adapter, Assertion, Resolution

SRC = "urn:pf:source-record"
SYS = {"ICD10GM": "http://fhir.de/CodeSystem/bfarm/icd-10-gm", "ATC": "http://www.whocc.no/atc",
       "LOINC": "http://loinc.org"}
SYS_REV = {v: k for k, v in SYS.items()}
VER = "http://terminology.hl7.org/CodeSystem/condition-ver-status"
CLIN = "http://terminology.hl7.org/CodeSystem/condition-clinical"
UCUM = "http://unitsofmeasure.org"
OBS_VALID = {"final", "amended", "corrected"}


def _cc(system, code):
    return {"coding": [{"system": SYS[system], "code": code}]}


def _code(cc):
    c = cc["coding"][0]
    return SYS_REV[c["system"]], c["code"]


def _status(res, element):
    cc = res.get(element)
    return cc["coding"][0]["code"] if cc else None


def _qty(v, unit):
    return {"value": v, "unit": unit, "system": UCUM, "code": unit}


def _ucum_canonical(q):
    """CQL Quantity semantics: convert to the canonical unit of the analyte via UCUM."""
    return None if q is None else q["value"] * T.UCUM_TO_CANONICAL[q["code"]]


class FhirAdapter(Adapter):
    name = "FHIR"

    def __init__(self, name="FHIR", terminology_server=False):
        # terminology_server: value sets are authored on standard concepts and expanded via the active ConceptMap
        self.name, self.terminology_server = name, terminology_server
        self.cmap = T.CANONICAL_MAP
        self.store: dict[str, dict] = {}  # "Type/id" -> current version
        self.by_identifier: dict[str, str] = {}
        self.by_patient: dict[str, list[str]] = defaultdict(list)
        self.episode: dict[str, tuple[int, int]] = {}
        self._n = 0

    # ---------- rendering ----------
    def to_resource(self, r: Record) -> dict:
        base = {"identifier": [{"system": SRC, "value": r.record_id}], "meta": {"versionId": "1"}}
        if r.kind == "condition" and r.experiencer == "family":
            cond = {"code": _cc(r.system, r.code)}
            if r.onset_day is not None:
                cond["onsetPeriod"] = {"start": day_to_iso(r.onset_day)}
            return {"resourceType": "FamilyMemberHistory", "status": "completed",
                    "patient": {"reference": f"Patient/{r.patient_id}"}, "date": day_to_iso(r.recorded_day),
                    "relationship": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/v3-RoleCode",
                                                 "code": "FAMMEMB"}]}, "condition": [cond], **base}
        if r.kind == "condition":
            res = {"resourceType": "Condition", "subject": {"reference": f"Patient/{r.patient_id}"},
                   "code": _cc(r.system, r.code), "recordedDate": day_to_iso(r.recorded_day), **base}
            vs = "refuted" if r.negated else r.verification
            if vs is not None:
                res["verificationStatus"] = {"coding": [{"system": VER, "code": vs}]}
            if r.clinical_status is not None:
                res["clinicalStatus"] = {"coding": [{"system": CLIN, "code": r.clinical_status}]}
            if r.onset_day is not None:
                res["onsetDateTime"] = day_to_iso(r.onset_day)
            if r.abatement_day is not None:
                res["abatementDateTime"] = day_to_iso(r.abatement_day)
            return res
        if r.kind == "medication":
            if r.med_event == "administered":
                return {"resourceType": "MedicationAdministration", "status": "completed",
                        "subject": {"reference": f"Patient/{r.patient_id}"},
                        "medicationCodeableConcept": _cc(r.system, r.code),
                        "effectiveDateTime": day_to_iso(r.onset_day), **base}
            return {"resourceType": "MedicationRequest", "status": "active", "intent": "order",
                    "subject": {"reference": f"Patient/{r.patient_id}"},
                    "medicationCodeableConcept": _cc(r.system, r.code), "authoredOn": day_to_iso(r.onset_day),
                    **base}
        res = {"resourceType": "Observation", "status": "final",
               "category": [{"coding": [{"code": "laboratory"}]}], "code": _cc(r.system, r.code),
               "subject": {"reference": f"Patient/{r.patient_id}"}, "effectiveDateTime": day_to_iso(r.onset_day),
               "issued": day_to_iso(r.recorded_day), "valueQuantity": _qty(r.value, r.unit), **base}
        if r.ref_low is not None or r.ref_high is not None:
            rr = {}
            if r.ref_low is not None:
                rr["low"] = _qty(r.ref_low, r.unit)
            if r.ref_high is not None:
                rr["high"] = _qty(r.ref_high, r.unit)
            res["referenceRange"] = [rr]
        return res

    def load(self, patients, mapping_name):
        # Source codes are preserved natively; the ConceptMap is only used for value-set expansion (if enabled).
        self.cmap = T.mapping(mapping_name)
        for p in patients:
            self.store[f"Patient/{p.patient_id}"] = {"resourceType": "Patient", "id": p.patient_id,
                                                     "gender": "female" if p.sex == "F" else "male",
                                                     "birthDate": f"{p.birth_year}"}
            self.episode[p.patient_id] = (p.obs_start, p.obs_end)  # EpisodeOfCare.period
            for r in p.doc:
                if r.record_id in self.by_identifier:
                    continue  # conditional create: If-None-Exist identifier=urn:pf:source-record|<id>
                self._n += 1
                res = self.to_resource(r)
                res["id"] = str(self._n)
                key = f"{res['resourceType']}/{res['id']}"
                self.store[key] = res
                self.by_identifier[r.record_id] = key
                self.by_patient[p.patient_id].append(key)

    def apply_change(self, ch):
        key = self.by_identifier.get(ch.record_id)
        if key is None:
            return
        old = self.store[key]
        ver = str(int(old["meta"]["versionId"]) + 1)
        if ch.kind == "correct":
            new = self.to_resource(ch.after)
            new["id"] = old["id"]
        else:
            new = dict(old)
            t = old["resourceType"]
            if t == "Condition":
                new["verificationStatus"] = {"coding": [{"system": VER, "code": "entered-in-error"}]}
            else:
                new["status"] = "entered-in-error"
        new["meta"] = {"versionId": ver}
        self.store[key] = new

    # ---------- CQL-equivalent retrieval helpers ----------
    def _of(self, pid, rtype):
        return [self.store[k] for k in self.by_patient.get(pid, []) if k.startswith(rtype + "/")]

    @staticmethod
    def _key(res):
        return f"{res['resourceType']}/{res['id']}"

    @staticmethod
    def _cond_day(c):  # "Prevalence Period" start: onset, else recordedDate
        return iso_to_day(c.get("onsetDateTime") or c.get("recordedDate"))

    def _in(self, cc, codes) -> bool:
        sc = _code(cc)
        if self.terminology_server:
            return self.cmap.get(sc, 0) in T.std_set(codes)
        return sc in codes

    def _confirmed(self, pid, codes):
        return [c for c in self._of(pid, "Condition")
                if self._in(c["code"], codes) and _status(c, "verificationStatus") == "confirmed"]

    def query(self, family, patients):
        out = {}
        for p in patients:
            out[p.patient_id] = getattr(self, f"_{family.lower()}")(p.patient_id)
        return out

    def _f1(self, pid):
        start, end = self.episode[pid]
        admins = sorted((m for m in self._of(pid, "MedicationAdministration")
                         if m["status"] == "completed" and self._in(m["medicationCodeableConcept"], T.PARACETAMOL)
                         and start <= iso_to_day(m["effectiveDateTime"]) <= end),
                        key=lambda m: iso_to_day(m["effectiveDateTime"]))
        if not admins:
            return Decision(False)
        t0 = iso_to_day(admins[0]["effectiveDateTime"])
        if t0 - start < 365 or end - t0 < 180:
            return Decision(False)
        i1 = []
        for o in self._of(pid, "Observation"):
            if o["status"] in OBS_VALID and self._in(o["code"], T.ALT) and \
                    t0 <= iso_to_day(o["effectiveDateTime"]) <= t0 + 90:
                hi = (o.get("referenceRange") or [{}])[0].get("high")
                uln = _ucum_canonical(hi) if hi else T.DEFAULT_ALT_ULN
                if _ucum_canonical(o["valueQuantity"]) > 3 * uln:
                    i1.append(o)
        i2 = [c for c in self._confirmed(pid, T.TOXIC_LIVER) if t0 <= self._cond_day(c) <= t0 + 180]
        x1 = [c for c in self._confirmed(pid, T.LIVER_EXCLUSION) if t0 - 365 <= self._cond_day(c) <= t0]
        if i1 and i2 and not x1:
            return Decision(True, {"INDEX": self._key(admins[0]), "I1": self._key(i1[0]), "I2": self._key(i2[0])})
        return Decision(False)

    def _f2(self, pid):
        start, end = self.episode[pid]
        labs = sorted(((iso_to_day(o["effectiveDateTime"]), _ucum_canonical(o["valueQuantity"]), self._key(o))
                       for o in self._of(pid, "Observation")
                       if o["status"] in OBS_VALID and self._in(o["code"], T.EGFR)
                       and start <= iso_to_day(o["effectiveDateTime"]) <= end), key=lambda x: (x[0], x[1]))
        akis = [self._cond_day(c) for c in self._confirmed(pid, T.AKI)]
        pair = ckd_pairs(labs, akis)
        return Decision(True, {"C1": pair[0], "C2": pair[1]}) if pair else Decision(False)

    def _f3(self, pid):
        for c in self._confirmed(pid, T.T2DM):
            ab = iso_to_day(c.get("abatementDateTime"))
            if _status(c, "clinicalStatus") == "active" and self._cond_day(c) <= F3_REF_DAY \
                    and (ab is None or ab > F3_REF_DAY):
                return Decision(True, {"I1": self._key(c)})
        return Decision(False)

    # ---------- read-back, evidence ----------
    def _assert(self, key) -> Assertion | None:
        res = self.store[key]
        t = res["resourceType"]
        sid = (res["identifier"][0]["value"],)
        pid = res.get("subject", res.get("patient", {})).get("reference", "/").split("/")[1]
        if t == "Condition":
            vs = _status(res, "verificationStatus")
            if vs == "entered-in-error":
                return None
            sys_, code = _code(res["code"])
            f = {"concept": T.CANONICAL_MAP[(sys_, code)], "onset_day": iso_to_day(res.get("onsetDateTime")),
                 "verification": "confirmed" if vs == "refuted" else vs, "negated": vs == "refuted",
                 "clinical_status": _status(res, "clinicalStatus"),
                 "abatement_day": iso_to_day(res.get("abatementDateTime")), "experiencer": "patient"}
            return Assertion(pid, "condition", sys_, code, self._cond_day(res), f, sid, key)
        if t == "FamilyMemberHistory":
            if res["status"] == "entered-in-error":
                return None
            cond = res["condition"][0]
            sys_, code = _code(cond["code"])
            onset = iso_to_day(cond.get("onsetPeriod", {}).get("start"))
            f = {"concept": T.CANONICAL_MAP[(sys_, code)], "onset_day": onset, "verification": "confirmed",
                 "negated": False, "clinical_status": "active", "abatement_day": None, "experiencer": "family"}
            return Assertion(pid, "condition", sys_, code, onset if onset is not None else iso_to_day(res["date"]),
                             f, sid, key)
        if t in ("MedicationAdministration", "MedicationRequest"):
            if res["status"] == "entered-in-error":
                return None
            sys_, code = _code(res["medicationCodeableConcept"])
            day = iso_to_day(res.get("effectiveDateTime") or res.get("authoredOn"))
            f = {"concept": T.CANONICAL_MAP[(sys_, code)], "onset_day": day,
                 "med_event": "administered" if t == "MedicationAdministration" else "prescribed"}
            return Assertion(pid, "medication", sys_, code, day, f, sid, key)
        if t == "Observation":
            if res["status"] not in OBS_VALID:
                return None
            sys_, code = _code(res["code"])
            hi = (res.get("referenceRange") or [{}])[0].get("high")
            day = iso_to_day(res["effectiveDateTime"])
            f = {"concept": T.CANONICAL_MAP[(sys_, code)], "onset_day": day, "value": res["valueQuantity"]["value"],
                 "unit": res["valueQuantity"]["code"], "ref_high": hi["value"] if hi else None}
            return Assertion(pid, "lab", sys_, code, day, f, sid, key)
        return None

    def readback(self):
        return [a for k in self.by_identifier.values() if (a := self._assert(k)) is not None]

    def resolve(self, ref):
        a = self._assert(ref)
        if a is None:
            return Resolution([], None, None, None)
        return Resolution(list(a.source_ids), a.code, a.day, a.features.get("value"))
