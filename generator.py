"""Seeded generator of latent clinical histories covering three phenotype families."""
from __future__ import annotations

import random

from . import terminology as T
from .model import STUDY_END, Patient, Record


class _Builder:
    def __init__(self, pid: str, rng: random.Random):
        self.pid, self.rng, self.n, self.records = pid, rng, 0, []

    def add(self, **kw) -> Record:
        self.n += 1
        r = Record(record_id=f"{self.pid}-R{self.n:03d}", patient_id=self.pid, **kw)
        self.records.append(r)
        return r

    def cond_lag(self) -> int:
        return self.rng.randint(0, 14) if self.rng.random() < 0.7 else self.rng.randint(15, 240)

    def condition(self, sc, onset, **kw):
        recorded = (onset if onset is not None else kw.pop("recorded", 0)) + self.cond_lag()
        return self.add(kind="condition", system=sc[0], code=sc[1], onset_day=onset,
                        recorded_day=recorded, **kw)

    def med(self, sc, day, event):
        return self.add(kind="medication", system=sc[0], code=sc[1], onset_day=day, recorded_day=day,
                        med_event=event)

    def lab(self, sc, day, value, ref_low=None, ref_high=None):
        return self.add(kind="lab", system=sc[0], code=sc[1], onset_day=day,
                        recorded_day=day + self.rng.randint(0, 3), value=value,
                        unit=T.CANONICAL_UNIT[sc[1]], ref_low=ref_low, ref_high=ref_high)


def _pick(rng, s):
    return rng.choice(sorted(s))


def _f1_liver(b: _Builder, rng, obs_start, obs_end):
    if rng.random() >= 0.45:
        if rng.random() < 0.3:
            uln = rng.choice([35, 40, 45, 50, 55])
            b.lab(_pick(rng, T.ALT), rng.randint(obs_start, obs_end), round(uln * rng.uniform(0.3, 4.0)), 5, uln)
        if rng.random() < 0.04:
            b.condition(_pick(rng, T.TOXIC_LIVER), rng.randint(obs_start, obs_end))
        return
    t0 = rng.randint(obs_start + 150, obs_end - 60)
    para = _pick(rng, T.PARACETAMOL)
    if rng.random() < 0.85:
        if rng.random() < 0.5:
            b.med(para, t0, "prescribed")
        b.med(para, t0, "administered")
        if rng.random() < 0.3:
            b.med(para, t0 + rng.randint(1, 20), "administered")
    else:
        b.med(para, t0, "prescribed")
    uln = rng.choice([35, 40, 45, 50, 55])
    if rng.random() < 0.6:
        b.lab(_pick(rng, T.ALT), t0 - rng.randint(10, 300), round(uln * rng.uniform(0.3, 1.0)), 5, uln)
    hepatotox = rng.random() < 0.55
    for _ in range(1 + (rng.random() < 0.25)):
        day = t0 + rng.randint(1, 120)
        if day <= obs_end:
            v = uln * (rng.uniform(2.4, 8.0) if hepatotox else rng.uniform(0.3, 1.3))
            b.lab(_pick(rng, T.ALT), day, round(v), 5, uln)
    if (hepatotox and rng.random() < 0.8) or (not hepatotox and rng.random() < 0.06):
        onset = t0 + rng.randint(3, 200)
        if onset <= obs_end:
            b.condition(_pick(rng, T.TOXIC_LIVER), onset,
                        verification="confirmed" if rng.random() < 0.88 else "provisional")
    if rng.random() < 0.12:
        b.condition(_pick(rng, T.LIVER_EXCLUSION), t0 - rng.randint(0, 600))


def _f2_ckd(b: _Builder, rng, obs_start, obs_end):
    traj = rng.choices(["normal", "ckd", "borderline", "aki"], [0.45, 0.25, 0.15, 0.15])[0]
    code = _pick(rng, T.EGFR)
    n = rng.randint(2, 6)
    day = rng.randint(obs_start, max(obs_start, obs_end - 400))
    days = []
    for _ in range(n):
        if day > obs_end:
            break
        days.append(day)
        day += rng.randint(30, 240)
    base = rng.uniform(30, 58)
    dip = rng.randrange(len(days)) if traj == "aki" else -1
    for k, d in enumerate(days):
        if traj == "normal":
            v = rng.uniform(65, 110)
        elif traj == "ckd":
            v = base + rng.uniform(-5, 4)
        elif traj == "borderline":
            v = rng.uniform(52, 68)
        else:
            v = rng.uniform(25, 50) if k == dip else rng.uniform(62, 100)
        b.lab(code, d, round(v), 60, None)
    if traj == "aki":
        d = days[dip]
        if rng.random() < 0.6:
            b.lab(code, d + rng.randint(5, 25), round(rng.uniform(30, 55)), 60, None)
        b.condition(_pick(rng, T.AKI), d + rng.randint(-3, 3),
                    verification="confirmed" if rng.random() < 0.8 else "provisional")


def _f3_t2dm(b: _Builder, rng, obs_start):
    if rng.random() < 0.38:
        onset = rng.randint(max(0, obs_start - 600), STUDY_END - 30)
        for _ in range(rng.choice([1, 1, 2, 3])):
            kw = {"verification": "confirmed" if rng.random() < 0.85 else "provisional"}
            if rng.random() < 0.06:
                kw["clinical_status"] = "resolved"
                if rng.random() < 0.5:
                    kw["abatement_day"] = min(STUDY_END - 1, onset + rng.randint(30, 600))
            b.condition(_pick(rng, T.T2DM), onset, **kw)
    if rng.random() < 0.25:
        b.condition(("ICD10GM", "E11.90"), None, recorded=rng.randint(obs_start, STUDY_END - 60),
                    experiencer="family")
    if rng.random() < 0.06:
        b.condition(("ICD10GM", "E11.90"), rng.randint(obs_start, STUDY_END - 60), negated=True)


def _noise(b: _Builder, rng, obs_start, obs_end):
    for _ in range(rng.randint(0, 3)):
        b.condition(rng.choice(T.NOISE_CONDITIONS), rng.randint(obs_start, obs_end))
    for _ in range(rng.randint(0, 2)):
        b.med(rng.choice(T.NOISE_MEDS), rng.randint(obs_start, obs_end), "administered")
    for _ in range(rng.randint(0, 3)):
        b.lab(rng.choice(T.NOISE_LABS), rng.randint(obs_start, obs_end), round(rng.uniform(4, 11), 1), 3.9, 5.6)


def _ext_drug_events(b: _Builder, rng, obs_start, obs_end):
    """Extension histories (separate RNG stream): NSAID -> AKI, statin -> myopathy, late paracetamol liver events.
    Includes suspected, negated and family-history outcomes and prior events so cohort questions need assertion
    and temporal semantics."""

    def outcome(codes, onset, p_prov=0.18, p_neg=0.05, p_fam=0.05):
        u = rng.random()
        if u < p_neg:
            b.condition(_pick(rng, codes), onset, negated=True)
        elif u < p_neg + p_fam:
            b.condition(_pick(rng, codes), None, recorded=onset, experiencer="family")
        else:
            b.condition(_pick(rng, codes), onset,
                        verification="provisional" if rng.random() < p_prov else "confirmed")

    for drug, event, p_drug, p_event, lag in ((T.NSAID, T.AKI, 0.30, 0.30, (1, 120)),
                                             (T.STATIN, T.MYOPATHY, 0.25, 0.30, (5, 400))):
        if rng.random() >= p_drug or obs_end - obs_start < 200:
            continue
        t0 = rng.randint(obs_start + 100, obs_end - 30)
        sc = _pick(rng, drug)
        if rng.random() < 0.85:
            b.med(sc, t0, "administered")
        else:
            b.med(sc, t0, "prescribed")
        if rng.random() < 0.3:
            b.med(sc, min(obs_end, t0 + rng.randint(7, 90)), "administered")
        if rng.random() < p_event:
            onset = t0 + rng.randint(*lag)
            if onset <= obs_end:
                outcome(event, onset)
        if rng.random() < 0.08:
            outcome(event, max(0, t0 - rng.randint(1, 500)))
    para = [r for r in b.records if r.kind == "medication" and (r.system, r.code) in T.PARACETAMOL]
    if para and rng.random() < 0.15:
        t0 = min(r.onset_day for r in para)
        onset = t0 + rng.choice([rng.randint(60, 120), rng.randint(200, 360), -rng.randint(10, 170)])
        if 0 <= onset <= obs_end:
            outcome(T.TOXIC_LIVER, onset, p_prov=0.3)
    # Background for the unexposed comparator (PL-6m-UNEXP): liver disease without paracetamol, prescription-only
    # paracetamol (not exposure) and prior exclusion diagnoses around the reference date obs_start + 365.
    administered = any(r.kind == "medication" and r.med_event == "administered" and (r.system, r.code)
                       in T.PARACETAMOL for r in b.records)
    ref = obs_start + 365
    if not administered and obs_end - ref >= 180:
        if rng.random() < 0.10:
            b.med(_pick(rng, T.PARACETAMOL), rng.randint(obs_start, obs_end), "prescribed")
        if rng.random() < 0.16:
            outcome(T.TOXIC_LIVER, ref + rng.randint(-120, 300), p_prov=0.25)
        if rng.random() < 0.03:
            b.condition(_pick(rng, T.LIVER_EXCLUSION), ref - rng.randint(1, 300))


def generate(n: int, seed: int, extended: bool = False) -> list[Patient]:
    """`extended` adds the drug -> adverse-event histories from an independent RNG stream; the base cohort
    (records, ids and values) is identical with and without it."""
    rng = random.Random(seed)
    patients = []
    for i in range(n):
        pid = f"P{i:05d}"
        obs_start = rng.randint(0, 900)
        obs_end = STUDY_END if rng.random() < 0.88 else rng.randint(obs_start + 500, STUDY_END - 1)
        b = _Builder(pid, rng)
        _f1_liver(b, rng, obs_start, obs_end)
        _f2_ckd(b, rng, obs_start, obs_end)
        _f3_t2dm(b, rng, obs_start)
        _noise(b, rng, obs_start, obs_end)
        p = Patient(pid, rng.randint(1935, 2000), rng.choice("FM"), obs_start, obs_end)
        if extended:
            ext = _Builder(pid, random.Random(f"{seed}-ext-{pid}"))
            ext.n, ext.records = b.n, b.records
            _ext_drug_events(ext, ext.rng, obs_start, obs_end)
        p.truth = b.records
        p.doc = [r.clone() for r in b.records]
        patients.append(p)
    return patients
