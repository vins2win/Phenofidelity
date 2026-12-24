"""Fidelity metrics (CF, SF, EF, XF, PISLR) and statistics."""
from __future__ import annotations

import math
from collections import defaultdict

from .adapters.base import Adapter, record_features
from .model import Patient
from .phenotypes import FAMILY_CODES, FAMILY_FEATURES


def _eq(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(a - b) < 1e-9
    return a == b


# ---------------- classification ----------------
def classification(truth: dict, pred: dict) -> dict:
    tp = sum(truth[p].member and pred[p].member for p in truth)
    fp = sum(not truth[p].member and pred[p].member for p in truth)
    fn = sum(truth[p].member and not pred[p].member for p in truth)
    tn = len(truth) - tp - fp - fn
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "cf": (tp + tn) / len(truth), "precision": prec,
            "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "jaccard": tp / (tp + fp + fn) if tp + fp + fn else 1.0}


# ---------------- linkage ----------------
class Linker:
    """Links representation assertions to latent source records (by carried id, or by natural key)."""

    def __init__(self, adapter: Adapter, assertions):
        self.by_id = defaultdict(list)
        self.by_key = defaultdict(list)
        self.carries = adapter.carries_source_id
        for a in assertions:
            if a.source_ids:
                for s in a.source_ids:
                    self.by_id[s].append(a)
            self.by_key[(a.patient_id, a.code, a.day)].append(a)

    def linked(self, r):
        if self.carries:
            return self.by_id.get(r.record_id, [])
        return self.by_key.get((r.patient_id, r.code, r.key_day), [])


# ---------------- semantic fidelity ----------------
def semantic_fidelity(family: str, patients: list[Patient], linker: Linker) -> dict:
    feats_by_kind = FAMILY_FEATURES[family]
    codes = FAMILY_CODES[family]
    scores, per_feature = [], defaultdict(lambda: [0, 0])
    for p in patients:
        for r in p.final_doc():
            if (r.system, r.code) not in codes or r.kind not in feats_by_kind:
                continue
            feats = feats_by_kind[r.kind]
            ref = record_features(r)
            best, best_hits = 0.0, {f: False for f in feats}
            for a in linker.linked(r):
                hits = {f: _eq(a.features.get(f), ref[f]) for f in feats}
                s = sum(hits.values()) / len(feats)
                if s > best:
                    best, best_hits = s, hits
            scores.append(best)
            for f, h in best_hits.items():
                per_feature[f][0] += h
                per_feature[f][1] += 1
    return {"sf": sum(scores) / len(scores) if scores else 1.0, "n_assertions": len(scores),
            "per_feature": {f: v[0] / v[1] for f, v in per_feature.items()}}


# ---------------- evidence fidelity ----------------
def evidence_fidelity(family: str, criteria: list[str], pred: dict, adapter: Adapter,
                      patients: list[Patient]) -> dict:
    final = {p.patient_id: {r.record_id: r for r in p.final_doc()} for p in patients}
    per_patient, broken = [], defaultdict(int)
    for pid, d in pred.items():
        if not d.member:
            continue
        ok = 0
        for c in criteria:
            res = adapter.resolve(d.evidence[c])
            recs = final[pid]
            if res.candidates is not None:
                cands = [recs[i] for i in res.candidates if i in recs]
            else:
                cands = [r for r in recs.values() if r.code == res.code and r.key_day == res.day
                         and (r.kind != "lab" or _eq(r.value, res.value))
                         and all(getattr(r, k) == v for k, v in (res.match or {}).items())]
            if len(cands) != 1:
                broken["ambiguous" if len(cands) > 1 else "unresolvable"] += 1
                continue
            r = cands[0]
            if r.code == res.code and r.key_day == res.day and (r.kind != "lab" or _eq(r.value, res.value)):
                ok += 1
            else:
                broken["content_mismatch"] += 1
        per_patient.append(ok / len(criteria))
    return {"ef": sum(per_patient) / len(per_patient) if per_patient else float("nan"),
            "ef_complete_share": (sum(x == 1.0 for x in per_patient) / len(per_patient)) if per_patient
            else float("nan"), "n_members": len(per_patient), "broken": dict(broken)}


# ---------------- change fidelity ----------------
def change_fidelity(patients: list[Patient], linker: Linker) -> dict:
    n = reflected = stale = 0
    for p in patients:
        for ch in p.changes:
            n += 1
            before = record_features(ch.before)
            linked = linker.linked(ch.before)
            if ch.kind == "delete":
                if not self_present(linked, before, before.keys()):
                    reflected += 1
                else:
                    stale += 1
                continue
            after = record_features(ch.after)
            changed = [k for k in before if before[k] != after[k]]
            linked_after = linked if linker.carries else linker.linked(ch.after)
            old_present = self_present(linked, before, changed)
            new_present = self_present(linked_after, after, changed)
            reflected += new_present and not old_present
            stale += old_present
    return {"xf": reflected / n if n else float("nan"), "stale_rate": stale / n if n else float("nan"),
            "n_changes": n}


def self_present(assertions, feats: dict, keys) -> bool:
    return any(all(_eq(a.features.get(k), feats[k]) for k in keys if k in a.features) for a in assertions)


# ---------------- statistics ----------------
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(pvals: list[float]) -> list[float]:
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj
