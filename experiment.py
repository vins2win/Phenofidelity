"""Multi-seed experiment driver: runs the benchmark, writes raw CSV/JSON and LaTeX tables + macros.

    python -m phenofidelity.experiment --seeds 5 --n 1000
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics as st
import time
from collections import Counter, defaultdict
from pathlib import Path

from . import mutations as M
from .adapters.graph import ABLATION_FEATURES
from .evaluate import holm, mcnemar_exact
from .phenotypes import FAMILIES, PHENOTYPES
from .runner import MAIN_REPS, run_seed

ARMS = [m.id for m in M.MUTATIONS]
PRIMARY, SUPP = M.PRIMARY, M.SUPPLEMENTARY
PISL_REPS = MAIN_REPS + ["FHIR-TS"]
# representations that never consult the ConceptMap: M10 is not applicable to them
NOT_APPLICABLE = {("M10", "FHIR"), ("M10", "openEHR")}
FAM_NAME = {"F1": "Liver", "F2": "CKD", "F3": "T2DM"}
COMPARATORS = ["FHIR", "openEHR", "OMOP", "TKG-base"]
LAYER = {"truth": "T", "doc": "D", "mapping": "C", "lifecycle": "L", "none": "--"}
BOOT = 2000


def _poisson(lam, rng):
    if lam <= 0:
        return 0
    if lam > 40:
        return max(0, round(rng.gauss(lam, math.sqrt(lam))))
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def boot_ci(per_cluster: dict, n_clusters: int, per_cluster_denom: int, seed=0):
    """Patient-cluster Poisson bootstrap 95% CI of sum(v)/(denom * clusters); zero-valued clusters may be omitted."""
    groups = Counter(v for v in per_cluster.values() if v)
    k = sum(groups.values())
    if not k:
        return 0.0, 0.0
    rng, est = random.Random(seed), []
    for _ in range(BOOT):
        num = w = 0
        # sorted: groups is filled from sets of string ids, whose order depends on PYTHONHASHSEED
        for v, cnt in sorted(groups.items()):  # sum of cnt iid Poisson(1) weights is Poisson(cnt)
            x = _poisson(cnt, rng)
            num += v * x
            w += x
        w += _poisson(n_clusters - k, rng)
        est.append(num / (w * per_cluster_denom))
    est.sort()
    return est[int(0.025 * BOOT)], est[int(0.975 * BOOT) - 1]


def _ms(xs):
    xs = [x for x in xs if x == x]
    if not xs:
        return float("nan"), 0.0
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0)


def _f(x, d=3):
    return "--" if x != x else f"{x:.{d}f}"


def _pm(xs, d=3):
    m, s = _ms(xs)
    return "--" if m != m else f"{m:.{d}f}\\,{{\\scriptsize$\\pm${s:.{d}f}}}"


def _tex_name(rep):
    return rep.replace("TKG-no-", "TKG$\\setminus$").replace("_", "\\_")


def _table(path: Path, caption, label, colspec, header, body, star=False, note=None, size="small", fit=False):
    env = "table*" if star else "table"
    lines = [f"\\begin{{{env}}}[t]", "\\centering", f"\\{size}", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             *(["\\resizebox{\\linewidth}{!}{%"] if fit else []),
             f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header + " \\\\", "\\midrule"]
    lines += [b if b.startswith("\\") else b + " \\\\" for b in body]
    lines += ["\\bottomrule", "\\end{tabular}" + ("}" if fit else "")]
    if note:
        lines += ["\\par\\smallskip", f"\\parbox{{0.95\\linewidth}}{{\\footnotesize {note}}}"]
    lines.append(f"\\end{{{env}}}")
    path.write_text("\n".join(lines) + "\n")


def run(seeds: list[int], n: int):
    out = []
    for s in seeds:
        t = time.perf_counter()
        out.append(run_seed(s, n, full=True))
        print(f"seed {s}: {time.perf_counter() - t:.1f}s")
    return out


def analyse(runs, n, out_dir: Path, tex_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir.mkdir(parents=True, exist_ok=True)
    seeds = [r["seed"] for r in runs]
    rows = [row for r in runs for row in r["rows"]]
    keys = sorted({k for row in rows for k in row})
    with open(out_dir / "rows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, dict) else v for k, v in row.items()})
    (out_dir / "arms.json").write_text(json.dumps({r["seed"]: r["arms"] for r in runs}, indent=1))

    by = defaultdict(list)  # (arm, family, rep) -> rows over seeds
    for row in rows:
        by[(row["arm"], row["family"], row["rep"])].append(row)
    errs = defaultdict(set)  # (arm, family, rep) -> {(seed, pid)}
    for r in runs:
        for (arm, fam, rep), e in r["errors"].items():
            errs[(arm, fam, rep)] |= {(r["seed"], p) for p in e}
    units = len(seeds) * n * len(FAMILIES)
    clusters = len(seeds) * n
    summary = {"seeds": seeds, "n": n}
    macros = {"PFseeds": len(seeds), "PFn": f"{n:,}".replace(",", "{,}"),
              "PFnTotal": f"{clusters:,}".replace(",", "{,}"), "PFarms": len(PRIMARY),
              "PFunits": f"{units:,}".replace(",", "{,}"), "PFboot": f"{BOOT:,}".replace(",", "{,}")}

    def per_patient(arm, rep, sub=None):
        """Errors per patient (summed over families); with `sub`, only errors not present in arm `sub`."""
        c = Counter()
        for f in FAMILIES:
            e = errs[(arm, f, rep)] - (errs[(sub, f, rep)] if sub else set())
            c.update(e)
        return c

    # ---- T1 cohort / arm description ----
    body = []
    for mut in M.MUTATIONS:
        if mut.id == SUPP[0]:
            body.append("\\midrule")
        aff = [r["arms"][mut.id]["affected"] for r in runs]
        flips = [sum(r["arms"][mut.id]["truth_flips"][f] for f in FAMILIES) for r in runs]
        chg = [r["arms"][mut.id]["changes"] for r in runs]
        name = mut.name.replace("->", "$\\to$")
        body.append(f"{mut.id} & {name} & {LAYER[mut.layer]} & "
                    f"{st.mean(aff):.0f} & {st.mean(chg):.0f} & {st.mean(flips):.1f}")
    _table(tex_dir / "tab_arms.tex",
           f"Mutation arms. Mean per seed ({len(seeds)} seeds, {n:,} patients each). "
           "Layer: T = clinical truth, D = documentation, C = ConceptMap, L = post-load lifecycle. "
           "Records = phenotype-relevant source records affected (for M10: records whose code is re-mapped). "
           "M1d--M5d are supplementary documentation-level counterparts of M1--M5.",
           "tab:arms", "llcrrr", "Arm & Mutation & Layer & Records & Lifecycle events & Ground-truth flips", body)

    prev = {f: _ms([r["arms"]["M0"]["truth_members"][f] for r in runs]) for f in FAMILIES}
    body = [f"{f} & {PHENOTYPES[f]['name']} & {prev[f][0]:.1f}\\,{{\\scriptsize$\\pm${prev[f][1]:.1f}}} & "
            f"{100 * prev[f][0] / n:.1f}" for f in FAMILIES]
    _table(tex_dir / "tab_families.tex", "Phenotype families and ground-truth prevalence at baseline (M0), "
           "mean $\\pm$ SD over seeds.", "tab:families", "lp{6cm}rr",
           "Family & Phenotype & Members & \\%", body)
    for f in FAMILIES:
        macros[f"PFprev{FAM_NAME[f].replace('T2DM', 'Diabetes')}"] = f"{100 * prev[f][0] / n:.1f}"  # no digits in TeX macro names

    # ---- T2 baseline fidelity ----
    body = []
    for f in FAMILIES:
        for i, rep in enumerate(MAIN_REPS):
            rs = by[("M0", f, rep)]
            body.append(f"{f if i == 0 else ''} & {rep} & {_pm([x['cf'] for x in rs])} & "
                        f"{_pm([x['f1'] for x in rs])} & {_pm([x['sf'] for x in rs])} & "
                        f"{_pm([x['ef'] for x in rs])} & {_pm([x['ef_complete'] for x in rs])}")
        if f != FAMILIES[-1]:
            body.append("\\midrule")
    _table(tex_dir / "tab_baseline.tex", "Baseline fidelity without mutation (M0), mean $\\pm$ SD over seeds. "
           "CF = classification fidelity (accuracy against the ground truth); SF = semantic fidelity of phenotype-relevant "
           "assertions; EF = evidence fidelity; EF$_{1}$ = share of members with all criteria fully traceable.",
           "tab:baseline", "llccccc", "Family & Representation & CF & $F_1$-score & SF & EF & EF$_{1}$", body,
           star=True, fit=True)

    # ---- T3 PISLR (pooled over families) with patient-cluster bootstrap CIs ----
    pislr = {}
    body = []
    for arm in PRIMARY + SUPP:
        if arm == SUPP[0]:
            body.append("\\midrule")
            body.append(f"\\multicolumn{{{2 + len(PISL_REPS)}}}{{l}}{{\\emph{{Supplementary: modifier not "
                        "documented (clinical truth unchanged)}} \\\\")
        cells = []
        vals = {rep: sum(x["pisl"] for f in FAMILIES for x in by[(arm, f, rep)]) for rep in PISL_REPS}
        mx = max(v for rep, v in vals.items() if rep in MAIN_REPS)
        for rep in PISL_REPS:
            if (arm, rep) in NOT_APPLICABLE:
                cells.append("n/a")
                continue
            k = vals[rep]
            lo, hi = boot_ci(per_patient(arm, rep, "M0"), clusters, len(FAMILIES))
            fixed = sum(x["fixed"] for f in FAMILIES for x in by[(arm, f, rep)])
            pislr[(arm, rep)] = {"pisl": k, "pislr": k / units, "lo": lo, "hi": hi, "fixed": fixed}
            c = f"{100 * k / units:.2f}"
            if k == mx and k > 0 and rep in MAIN_REPS:
                c = f"\\textbf{{{c}}}"
            cells.append(c + (f"\\,{{\\tiny[{100 * lo:.2f}, {100 * hi:.2f}]}}" if k else ""))
        body.append(f"{arm} & {LAYER[M.BY_ID[arm].layer]} & " + " & ".join(cells))
    body.append("\\midrule")
    applicable = {rep: [a for a in PRIMARY if (a, rep) not in NOT_APPLICABLE] for rep in PISL_REPS}
    tot = {rep: sum(pislr[(a, rep)]["pisl"] for a in applicable[rep]) for rep in PISL_REPS}
    mean = {rep: 100 * tot[rep] / (units * len(applicable[rep])) for rep in PISL_REPS}
    body.append("Mean M1--M12 & & " + " & ".join(f"{mean[rep]:.2f}" for rep in PISL_REPS))
    body.append("Arms $>0$ & & " + " & ".join(
        f"{sum(pislr[(a, rep)]['pisl'] > 0 for a in applicable[rep])}/{len(applicable[rep])}" for rep in PISL_REPS))
    body.append("Fixed errors & & " + " & ".join(
        str(sum(pislr[(a, rep)]["fixed"] for a in applicable[rep])) for rep in PISL_REPS))
    _table(tex_dir / "tab_pislr.tex", "Phenotype-impacting semantic loss rate (PISLR, \\%) per mutation arm: "
           "share of patient--phenotype decisions that are correct at baseline but wrong under the mutation, "
           f"pooled over the three families and {len(seeds)} seeds ($N={units:,}$ decisions per cell), with "
           f"patient-cluster bootstrap 95\\% CIs ({BOOT:,} replicates). n/a: the representation does not use the "
           "ConceptMap. Bold marks the worst of the five main representations; FHIR-TS is a sensitivity variant "
           "that expands value sets through the ConceptMap. Means are over applicable arms; Fixed errors = "
           "baseline errors that the mutation happened to correct (summed over applicable M1--M12).",
           "tab:pislr", "ll" + "r" * len(PISL_REPS), "Arm & Layer & " + " & ".join(PISL_REPS), body, star=True,
           size="footnotesize", fit=True)
    for rep in PISL_REPS:
        tag = rep.replace("-", "").replace("openEHR", "OpenEHR")
        macros[f"PFpislr{tag}"] = f"{mean[rep]:.2f}"
        macros[f"PFarmsHit{tag}"] = sum(pislr[(a, rep)]["pisl"] > 0 for a in applicable[rep])
        macros[f"PFarmsApp{tag}"] = len(applicable[rep])
    summary["pislr"] = {f"{a}|{r}": v for (a, r), v in pislr.items()}

    # ---- T4 PISL counts per family ----
    body = []
    for arm in PRIMARY + SUPP:
        if arm == SUPP[0]:
            body.append("\\midrule")
        cells = []
        for f in FAMILIES:
            cells += ["--" if (arm, rep) in NOT_APPLICABLE else str(sum(x["pisl"] for x in by[(arm, f, rep)]))
                      for rep in MAIN_REPS]
        body.append(f"{arm} & " + " & ".join(cells))
    hdr = (" & " + " & ".join(f"\\multicolumn{{{len(MAIN_REPS)}}}{{c}}{{{f} ({FAM_NAME[f]})}}"
                                                  for f in FAMILIES) + " \\\\\n"
           + " ".join(f"\\cmidrule(lr){{{2 + i * len(MAIN_REPS)}-{1 + (i + 1) * len(MAIN_REPS)}}}"
                      for i in range(len(FAMILIES))) + "\nArm & "
           + " & ".join(["Fh", "oE", "OM", "TKG", "base"] * len(FAMILIES)))
    _table(tex_dir / "tab_pisl_family.tex", f"Mutation-induced phenotype errors (PISL counts) by family, summed over "
           f"{len(seeds)} seeds of {n:,} patients. Fh = FHIR, oE = openEHR, OM = OMOP, base = TKG-base; "
           "-- = not applicable.",
           "tab:pislfamily", "l" + "r" * (len(MAIN_REPS) * len(FAMILIES)), hdr, body, star=True, size="footnotesize")

    # ---- T5 paired comparison TKG vs comparators: exact McNemar + cluster-bootstrap risk difference ----
    tests = []
    for arm in ARMS:
        for comp in COMPARATORS:
            b = sum(len(errs[(arm, f, comp)] - errs[(arm, f, "TKG")]) for f in FAMILIES)  # TKG right, comp wrong
            c = sum(len(errs[(arm, f, "TKG")] - errs[(arm, f, comp)]) for f in FAMILIES)
            pc, pt = per_patient(arm, comp), per_patient(arm, "TKG")
            diff = {k: pc[k] - pt[k] for k in set(pc) | set(pt)}
            lo, hi = boot_ci(diff, clusters, len(FAMILIES))
            tests.append([arm, comp, b, c, mcnemar_exact(b, c), (b - c) / units, lo, hi])
    adj = holm([t[4] for t in tests])
    for t, a in zip(tests, adj):
        t.append(a)
    summary["mcnemar"] = tests

    def star(p):
        return "$^{***}$" if p < 0.001 else "$^{**}$" if p < 0.01 else "$^{*}$" if p < 0.05 else ""

    def delta(t):
        if t[2] == t[3] == 0:
            return "0"
        return f"{100 * t[5]:+.2f} {{\\tiny[{100 * t[6]:+.2f}, {100 * t[7]:+.2f}]}}"

    body = []
    tmap = {(t[0], t[1]): t for t in tests}
    for arm in ARMS:
        if arm == SUPP[0]:
            body.append("\\midrule")
        body.append(f"{arm} & " + " & ".join(f"{tmap[(arm, c)][2]}/{tmap[(arm, c)][3]}{star(tmap[(arm, c)][8])} & "
                                             f"{delta(tmap[(arm, c)])}" for c in COMPARATORS))
    hdr = (" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{c}}}" for c in COMPARATORS) + " \\\\\n"
           + " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(COMPARATORS)))
           + "\nArm & " + " & ".join(["$b/c$", "$\\Delta$ pp"] * len(COMPARATORS)))
    _table(tex_dir / "tab_mcnemar.tex", "Paired comparison of the bitemporal knowledge graph (TKG) with each "
           "comparator. $b/c$ = decisions where only the comparator / only TKG is wrong (pooled over families and "
           f"seeds); exact McNemar test, Holm-adjusted over {len(tests)} tests "
           "($^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$). $\\Delta$ = error rate of comparator minus TKG in "
           "percentage points (positive favours TKG) with patient-cluster bootstrap 95\\% CI, which accounts for "
           "the three decisions per patient.", "tab:mcnemar", "l" + "rr" * len(COMPARATORS), hdr, body,
           star=True, size="footnotesize", fit=True)
    macros["PFnTests"] = len(tests)
    macros["PFsigTKGworse"] = sum(t[8] < 0.05 and t[3] > t[2] for t in tests)
    macros["PFsigTKGbetter"] = sum(t[8] < 0.05 and t[2] > t[3] for t in tests)

    # ---- T6 SF / EF under mutation ----
    body = []
    for arm in ARMS:
        if arm == SUPP[0]:
            body.append("\\midrule")
        cells = []
        for rep in MAIN_REPS:
            sf = st.mean(x["sf"] for f in FAMILIES for x in by[(arm, f, rep)])
            ef = _ms([x["ef"] for f in FAMILIES for x in by[(arm, f, rep)]])[0]
            cells.append(f"{_f(sf)} & {_f(ef)}")
        body.append(f"{arm} & " + " & ".join(cells))
    hdr = (" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{r}}}" for r in MAIN_REPS) + " \\\\\n"
           + " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(MAIN_REPS))) + "\nArm & "
           + " & ".join(["SF", "EF"] * len(MAIN_REPS)))
    _table(tex_dir / "tab_sf_ef.tex", "Semantic fidelity (SF) and evidence fidelity (EF) per arm, averaged over "
           "families and seeds.", "tab:sfef", "l" + "rr" * len(MAIN_REPS), hdr, body, star=True)

    # ---- T7 change fidelity ----
    body = []
    for arm in ("M11", "M12"):
        for rep in MAIN_REPS:
            rs = by[(arm, "F1", rep)]  # xf is per (arm, rep); identical across families
            body.append(f"{arm if rep == MAIN_REPS[0] else ''} & {rep} & {_pm([x['xf'] for x in rs])} & "
                        f"{_pm([x['stale_rate'] for x in rs])} & "
                        f"{100 * sum(x['pisl'] for f in FAMILIES for x in by[(arm, f, rep)]) / units:.2f}")
        if arm == "M11":
            body.append("\\midrule")
        xf = _ms([x["xf"] for x in by[(arm, "F1", "OMOP")]])[0]
        macros[f"PFxfOMOP{'Corr' if arm == 'M11' else 'Del'}"] = _f(xf)
    _table(tex_dir / "tab_xf.tex", "Change fidelity under post-load lifecycle events: XF = share of source "
           "corrections/retractions correctly reflected; Stale = share where the superseded assertion remains "
           "current; PISLR in \\%.", "tab:xf", "llccr", "Arm & Representation & XF & Stale & PISLR", body)

    # ---- T8 ablation ----
    abl = ["TKG"] + [f"TKG-no-{f}" for f in ABLATION_FEATURES] + ["TKG-base"]
    body = []
    for rep in abl:
        base_err = sum(x["n_err"] for f in FAMILIES for x in by[("M0", f, rep)])
        per_arm = {a: sum(x["pisl"] for f in FAMILIES for x in by[(a, f, rep)]) for a in PRIMARY}
        hit = [a for a in PRIMARY if per_arm[a] > 0]
        body.append(f"{_tex_name(rep)} & {base_err} & {sum(per_arm.values())} & "
                    f"{100 * sum(per_arm.values()) / (units * len(PRIMARY)):.2f} & "
                    f"{', '.join(hit) if hit else '--'}")
        if rep in ("TKG", abl[-2]):
            body.append("\\midrule")
    _table(tex_dir / "tab_ablation.tex", "Single-feature ablation of the knowledge-graph representation "
           "($\\setminus$ = property removed, query falls back to the property default). Baseline = ground-truth "
           "disagreements at M0; PISL = mutation-induced errors summed over arms, families and seeds.",
           "tab:ablation", "lrrrp{4.8cm}", "Variant & Baseline err. & PISL & PISLR (\\%) & Arms affected", body,
           star=True)

    # ---- T9 runtime ----
    timing = defaultdict(list)
    for r in runs:
        for k, v in r["timing"].items():
            timing[k] += v
    body = []
    for rep in MAIN_REPS:
        body.append(f"{rep} & {1000 * st.mean(timing[f'{rep}|load']):.0f} & "
                    + " & ".join(f"{1000 * st.mean(timing[f'{rep}|{f}']):.1f}" for f in FAMILIES))
    _table(tex_dir / "tab_runtime.tex", f"Mean wall-clock time (ms) per arm for {n:,} patients: load including "
           "lifecycle replay, and phenotype execution (in-memory reference implementations).", "tab:runtime",
           "lrrrr", "Representation & Load & F1 & F2 & F3", body)

    (tex_dir / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default="results")
    ap.add_argument("--tex", default="paper/generated")
    a = ap.parse_args()
    runs = run(list(range(1, a.seeds + 1)), a.n)
    analyse(runs, a.n, Path(a.out), Path(a.tex))
    print("wrote", a.out, a.tex)


if __name__ == "__main__":
    main()
