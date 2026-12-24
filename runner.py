"""Benchmark runner: one latent cohort -> 13 mutation arms -> all representations -> fidelity metrics."""
from __future__ import annotations

import time
from collections import defaultdict

from . import mutations as M
from .adapters.fhir import FhirAdapter
from .adapters.graph import ABLATION_FEATURES, BASE_DROP, GraphAdapter
from .adapters.omop import OmopAdapter
from .adapters.openehr import OpenEhrAdapter
from .evaluate import Linker, change_fidelity, classification, evidence_fidelity, semantic_fidelity
from .generator import generate
from .phenotypes import FAMILIES, PHENOTYPES, oracle

MAIN_REPS = ["FHIR", "openEHR", "OMOP", "TKG", "TKG-base"]


def make_adapters(with_ablations: bool):
    reps = [FhirAdapter(), OpenEhrAdapter(), OmopAdapter(), GraphAdapter("TKG"), GraphAdapter("TKG-base", BASE_DROP),
            FhirAdapter("FHIR-TS", terminology_server=True)]
    if with_ablations:
        reps += [GraphAdapter(f"TKG-no-{f}", {f}) for f in ABLATION_FEATURES]
    return reps


def run_seed(seed: int, n: int, full: bool = True) -> dict:
    base = generate(n, seed)
    rows, errors, sf_features, timing, arm_info = [], {}, {}, defaultdict(list), {}
    for mut in M.MUTATIONS:
        pats = [p.copy() for p in base]
        cfg = M.apply(mut.id, pats, seed)
        truth = {f: {p.patient_id: oracle(f, p) for p in pats} for f in FAMILIES}
        arm_info[mut.id] = {"affected": cfg["affected"], "mapping": cfg["mapping"],
                            "changes": sum(len(p.changes) for p in pats),
                            "truth_members": {f: sum(d.member for d in truth[f].values()) for f in FAMILIES}}
        for ad in make_adapters(full):
            t = time.perf_counter()
            ad.load(pats, cfg["mapping"])
            ad.run_lifecycle(pats)
            timing[(ad.name, "load")].append(time.perf_counter() - t)
            main = ad.name in MAIN_REPS
            linker = Linker(ad, ad.readback()) if main and full else None
            for fam in FAMILIES:
                t = time.perf_counter()
                pred = ad.query(fam, pats)
                timing[(ad.name, fam)].append(time.perf_counter() - t)
                row = {"seed": seed, "arm": mut.id, "family": fam, "rep": ad.name,
                       **classification(truth[fam], pred),
                       "truth_members": sum(d.member for d in truth[fam].values()),
                       "rep_members": sum(d.member for d in pred.values())}
                errors[(mut.id, fam, ad.name)] = {p for p in truth[fam] if truth[fam][p].member != pred[p].member}
                if linker is not None:
                    sf = semantic_fidelity(fam, pats, linker)
                    ef = evidence_fidelity(fam, PHENOTYPES[fam]["criteria"], pred, ad, pats)
                    row.update(sf=sf["sf"], sf_n=sf["n_assertions"], ef=ef["ef"],
                               ef_complete=ef["ef_complete_share"], ef_broken=ef["broken"])
                    sf_features[(mut.id, fam, ad.name)] = sf["per_feature"]
                rows.append(row)
            if linker is not None:
                xf = change_fidelity(pats, linker)
                for r in rows[-len(FAMILIES):]:
                    r.update(xf=xf["xf"], stale_rate=xf["stale_rate"], n_changes=xf["n_changes"])
        if mut.id == "M0":
            base_truth = truth
        flips = {f: sum(truth[f][p].member != base_truth[f][p].member for p in truth[f]) for f in FAMILIES}
        arm_info[mut.id]["truth_flips"] = flips
    # PISLR: errors under mutation that were not errors at baseline (paired by patient)
    for r in rows:
        e_m = errors[(r["arm"], r["family"], r["rep"])]
        e_0 = errors[("M0", r["family"], r["rep"])]
        r["n_err"] = len(e_m)
        r["pisl"] = len(e_m - e_0)
        r["fixed"] = len(e_0 - e_m)
        r["pislr"] = r["pisl"] / n
    return {"seed": seed, "n": n, "rows": rows, "errors": errors, "sf_features": sf_features,
            "timing": {f"{k[0]}|{k[1]}": v for k, v in timing.items()}, "arms": arm_info}
