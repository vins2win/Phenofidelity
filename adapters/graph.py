"""Temporal knowledge-graph adapter: bitemporal reified facts
(:CanonicalNode)-[:SUBJECT]->(:Fact)-[:OBJECT]->(:Concept)-[:MAPS_TO]->(:Concept {standard})
with SUPERSEDES correction chains and as-of reads (tx_to IS NULL), following the forge-ai model.

`drop` removes semantic properties from the renderer; the query then falls back to the property default
(coalesce semantics). This yields the naive graph (TKG-base) and the RQ3 single-feature ablations.
"""
from __future__ import annotations

from collections import defaultdict

from .. import terminology as T
from ..phenotypes import F3_REF_DAY, Decision, ckd_pairs
from .base import Adapter, Assertion, Resolution

ABLATION_FEATURES = ["verification", "clinical_status", "abatement", "negated", "experiencer", "event_kind",
                     "onset", "unit", "ref_range"]
BASE_DROP = frozenset({"verification", "clinical_status", "negated", "experiencer", "event_kind"})
REL = {"condition": "HAS_CONDITION", "medication": "HAS_MEDICATION", "lab": "HAS_LAB_RESULT"}
KIND = {v: k for k, v in REL.items()}


class GraphAdapter(Adapter):
    def __init__(self, name="TKG", drop=frozenset()):
        self.name, self.drop = name, frozenset(drop)
        self.facts: dict[int, dict] = {}
        self.by_patient: dict[str, list[int]] = defaultdict(list)
        self.by_source: dict[str, int] = {}
        self.maps_to: dict[tuple[str, str], int] = {}
        self.canonical: dict[str, dict] = {}
        self.supersedes: list[tuple[int, int]] = []
        self.tx = 0
        self.mapping_version = None

    def _fact(self, r) -> dict:
        d = self.drop
        valid_from = r.recorded_day if "onset" in d else r.key_day
        f = {"rel": REL[r.kind], "patient": r.patient_id, "system": r.system, "code": r.code,
             "valid_from": valid_from, "valid_to": None if "abatement" in d else r.abatement_day,
             "tx_from": self.tx, "tx_to": None, "confidence": 1.0, "source_id": r.record_id,
             "recorded_time": r.recorded_day, "mapping_version": self.mapping_version}
        if "onset" not in d:
            f["onset_time"] = r.onset_day
        if r.kind == "condition":
            for feat, prop, val in (("verification", "verification_status", r.verification),
                                    ("clinical_status", "clinical_status", r.clinical_status),
                                    ("negated", "negated", r.negated), ("experiencer", "experiencer", r.experiencer)):
                if feat not in d and val is not None:  # Neo4j does not store null properties
                    f[prop] = val
        elif r.kind == "medication":
            if "event_kind" not in d:
                f["event_kind"] = r.med_event
        else:
            f["value"] = r.value
            if "unit" not in d:
                f["unit"] = r.unit
            if "ref_range" not in d:
                f["ref_low"], f["ref_high"] = r.ref_low, r.ref_high
        return f

    def load(self, patients, mapping_name):
        mp = T.mapping(mapping_name)
        self.mapping_version = T.MAPPING_VERSIONS[mapping_name]
        self.maps_to = {sc: mp.get(sc, 0) for sc in T.ALL_SOURCE}
        for p in patients:
            self.canonical[p.patient_id] = {"obs_start": p.obs_start, "obs_end": p.obs_end}
            for r in p.doc:
                if r.record_id in self.by_source:
                    continue  # MERGE (f:Fact {source_id}) ON CREATE SET ...
                self._create(r)

    def _create(self, r) -> int:
        fid = len(self.facts) + 1
        self.facts[fid] = self._fact(r)
        self.by_patient[r.patient_id].append(fid)
        self.by_source[r.record_id] = fid
        return fid

    def apply_change(self, ch):
        old = self.by_source.get(ch.record_id)
        if old is None:
            return
        self.tx += 1
        self.facts[old]["tx_to"] = self.tx
        if ch.kind == "correct":
            new = self._create(ch.after)
            self.supersedes.append((new, old))

    # ---------- Cypher-equivalent matching ----------
    def _current(self, pid, rel, codes):
        std = T.std_set(codes)
        return [(fid, f) for fid in self.by_patient.get(pid, []) if (f := self.facts[fid])["tx_to"] is None
                and f["rel"] == rel and self.maps_to[(f["system"], f["code"])] in std]

    @staticmethod
    def _pt_confirmed(f):
        return (f.get("verification_status", "confirmed") == "confirmed" and f.get("experiencer", "patient") ==
                "patient" and not f.get("negated", False))

    def query(self, family, patients):
        return {p.patient_id: getattr(self, f"_{family.lower()}")(p.patient_id) for p in patients}

    def _f1(self, pid):
        cn = self.canonical[pid]
        admins = sorted((f["valid_from"], fid) for fid, f in self._current(pid, "HAS_MEDICATION", T.PARACETAMOL)
                        if f.get("event_kind", "administered") == "administered"
                        and cn["obs_start"] <= f["valid_from"] <= cn["obs_end"])
        if not admins:
            return Decision(False)
        t0, idx = admins[0]
        if t0 - cn["obs_start"] < 365 or cn["obs_end"] - t0 < 180:
            return Decision(False)
        i1 = [fid for fid, f in self._current(pid, "HAS_LAB_RESULT", T.ALT)
              if f.get("unit", "U/L") == "U/L" and t0 <= f["valid_from"] <= t0 + 90
              and f["value"] > 3 * (f.get("ref_high") or T.DEFAULT_ALT_ULN)]
        i2 = [fid for fid, f in self._current(pid, "HAS_CONDITION", T.TOXIC_LIVER)
              if self._pt_confirmed(f) and t0 <= f["valid_from"] <= t0 + 180]
        x1 = [fid for fid, f in self._current(pid, "HAS_CONDITION", T.LIVER_EXCLUSION)
              if self._pt_confirmed(f) and t0 - 365 <= f["valid_from"] <= t0]
        if i1 and i2 and not x1:
            return Decision(True, {"INDEX": idx, "I1": i1[0], "I2": i2[0]})
        return Decision(False)

    def _f2(self, pid):
        cn = self.canonical[pid]
        labs = [(f["valid_from"], f["value"], fid) for fid, f in self._current(pid, "HAS_LAB_RESULT", T.EGFR)
                if f.get("unit", "mL/min/{1.73_m2}") == "mL/min/{1.73_m2}"
                and cn["obs_start"] <= f["valid_from"] <= cn["obs_end"]]
        akis = [f["valid_from"] for fid, f in self._current(pid, "HAS_CONDITION", T.AKI) if self._pt_confirmed(f)]
        pair = ckd_pairs(labs, akis)
        return Decision(True, {"C1": pair[0], "C2": pair[1]}) if pair else Decision(False)

    def _f3(self, pid):
        for fid, f in self._current(pid, "HAS_CONDITION", T.T2DM):
            if self._pt_confirmed(f) and f.get("clinical_status", "active") == "active" \
                    and f["valid_from"] <= F3_REF_DAY and (f["valid_to"] is None or f["valid_to"] > F3_REF_DAY):
                return Decision(True, {"I1": fid})
        return Decision(False)

    # ---------- read-back, evidence ----------
    def _assert(self, fid) -> Assertion | None:
        f = self.facts[fid]
        if f["tx_to"] is not None:
            return None
        kind = KIND[f["rel"]]
        feats = {"concept": self.maps_to[(f["system"], f["code"])],
                 "onset_day": f["onset_time"] if "onset_time" in f else f["valid_from"]}
        if kind == "condition":
            feats.update(verification=f.get("verification_status", "confirmed"),
                         clinical_status=f.get("clinical_status", "active"), abatement_day=f["valid_to"],
                         negated=f.get("negated", False), experiencer=f.get("experiencer", "patient"))
        elif kind == "medication":
            feats["med_event"] = f.get("event_kind", "administered")
        else:
            feats.update(value=f["value"], unit=f.get("unit"), ref_high=f.get("ref_high"))
        return Assertion(f["patient"], kind, f["system"], f["code"], f["valid_from"], feats, (f["source_id"],), fid)

    def readback(self):
        return [a for fid in self.facts if (a := self._assert(fid)) is not None]

    def resolve(self, ref):
        a = self._assert(ref)
        if a is None:
            return Resolution([], None, None, None)
        return Resolution(list(a.source_ids), a.code, a.day, a.features.get("value"))
