"""RQ6 driver: LLM cohort adjudication with GraphRAG vs vector RAG, across all mutation arms.

    python -m phenofidelity.llm_experiment --seeds 5 --n 1000 --model claude-sonnet-5
    python -m phenofidelity.llm_experiment --analyse-only        # tables from saved arm checkpoints

Every (seed, arm) is checkpointed to results/llm/arms/; LLM responses are cached in results/llm/cache.sqlite,
so an interrupted run resumes without repeating calls.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

from . import cohorts as C
from . import mutations as M
from .adapters.fhir import FhirAdapter
from .adapters.graph import GraphAdapter
from .adapters.openehr import OpenEhrAdapter
from .evaluate import holm, mcnemar_exact
from .generator import generate
from .graphrag import METHODS, run_arm
from .llm import LLMClient

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "llm"
TEX = ROOT / "paper" / "generated"
CODES = M.PHENO_CODES | C.EXT_CODES
PRIMARY_MODEL = "claude-sonnet-5"  # drives the main RQ6 tables and macros; other models feed tab_llm_models.tex
EXP_Q, UNEXP_Q = "PL-6m", "PL-6m-UNEXP"
PAIRS = (("GraphRAG", "VecRAG"), ("GraphRAG+V", "VecRAG"), ("GraphRAG", "FhirRAG"), ("GraphRAG+V", "FhirRAG"),
         ("FhirRAG", "VecRAG"), ("GraphRAG+V", "GraphRAG"))


def run_one(seed, arm, n, llm, questions, base=None, progress=None):
    pats = [p.copy() for p in (base or generate(n, seed, extended=True))]
    cfg = M.apply(arm, pats, seed, codes=CODES)
    reps = {"graph": GraphAdapter("TKG"), "fhir": FhirAdapter(), "ehr": OpenEhrAdapter()}
    for ad in reps.values():
        ad.load(pats, cfg["mapping"])
        ad.run_lifecycle(pats)
    truth = {q.id: {p.patient_id: C.oracle(q, p).member for p in pats} for q in questions}
    risk = {q.id: sorted(p.patient_id for p in pats if C.oracle_at_risk(q, p)) for q in questions}
    res = run_arm(pats, questions, reps["graph"], reps["fhir"], reps["ehr"], llm, progress)
    out = {"seed": seed, "arm": arm, "n": len(pats), "affected": cfg["affected"], "methods": METHODS,
           "at_risk": risk, "cells": {}}
    for (qid, method), per in res.items():
        t = truth[qid]
        cell = dict.fromkeys(("tp", "fp", "fn", "tn", "pos", "supported", "fp_grounded", "n_cites", "fabricated",
                              "stale", "errors_llm", "parse_fail"), 0)
        errs, pos = [], []
        for pid, r in per.items():
            m, g = r["member"], t[pid]
            cell["tp" if m and g else "fp" if m else "fn" if g else "tn"] += 1
            if m != g:
                errs.append(pid)
            if m:
                pos.append(pid)
            if m:
                cell["pos"] += 1
                cell["supported"] += bool(r["supported"])
                # false positive whose cited evidence is real (exposure->outcome in window) but the protocol
                # (index = first administration, lookback/follow-up, exclusions) was misapplied: a reasoning error
                cell["fp_grounded"] += bool(r["supported"]) and not g
            for k in ("n_cites", "fabricated", "stale"):
                cell[k] += r[k]
            cell["errors_llm"] += r["error"]
            cell["parse_fail"] += r["parse_fail"]
        out["cells"][f"{qid}|{method}"] = {**cell, "err_ids": sorted(errs), "pos_ids": sorted(pos),
                                           "true_pos": sum(t.values())}
    return out


def run(seeds, n, model, concurrency, arms, questions):
    (OUT / "arms").mkdir(parents=True, exist_ok=True)
    llm = LLMClient(model, str(OUT / "cache.sqlite"), concurrency=concurrency)
    for s in seeds:
        base = generate(n, s, extended=True)
        for arm in arms:
            path = OUT / "arms" / f"{model}_s{s}_n{n}_{arm}.json"
            if path.exists() and json.loads(path.read_text()).get("methods") == METHODS:
                continue
            t = time.time()
            last = [0.0]

            def prog(done, total):
                if time.time() - last[0] > 30:
                    last[0] = time.time()
                    st = llm.stats
                    print(f"  seed {s} {arm}: {done}/{total} prompts | calls {st['calls']} hits {st['hits']} "
                          f"err {st['errors']} tok {st['prompt_tokens']}+{st['completion_tokens']}", flush=True)

            res = run_one(s, arm, n, llm, questions, base, prog)
            fails = sum(c["errors_llm"] for c in res["cells"].values())
            if fails:
                print(f"seed {s} {arm}: {fails} LLM failures -> not checkpointed, re-run to retry", flush=True)
                continue
            path.write_text(json.dumps(res))
            print(f"seed {s} {arm}: {time.time() - t:.0f}s  stats {llm.stats}", flush=True)


# ---------------- analysis ----------------
def _rate(a, b):
    return a / b if b else float("nan")


def _fmt(x, d=3):
    return "--" if x != x else f"{x:.{d}f}"


def analyse(model, n):
    files = sorted((OUT / "arms").glob(f"{model}_s*_n{n}_*.json"))
    runs = [json.loads(f.read_text()) for f in files]
    runs = [r for r in runs if r.get("methods") == METHODS]
    if not runs:
        print("no checkpoints"); return
    by = {(r["seed"], r["arm"]): r for r in runs}
    seeds = sorted({r["seed"] for r in runs if r["arm"] == "M0"})
    # unbalanced designs are allowed: M0 may cover more seeds than the mutation arms (budget-limited LLM runs)
    arm_seeds = {a: [s for s in seeds if (s, a) in by] for a in (m.id for m in M.MUTATIONS)}
    arms = [a for a, ss in arm_seeds.items() if ss]
    qids = [q.id for q in C.QUESTIONS]
    agg = defaultdict(lambda: defaultdict(float))  # (arm, method) -> counters
    aggq = defaultdict(lambda: defaultdict(float))  # (qid, method) at M0
    for (s, a), r in by.items():
        if a not in arms:
            continue
        for key, c in r["cells"].items():
            qid, method = key.split("|")
            base = set(by[(s, "M0")]["cells"][key]["err_ids"])
            e = set(c["err_ids"])
            for tgt in (agg[(a, method)],) + ((aggq[(qid, method)],) if a == "M0" else ()):
                for k in ("tp", "fp", "fn", "tn", "pos", "supported", "fp_grounded", "n_cites", "fabricated",
                          "stale", "parse_fail"):
                    tgt[k] += c.get(k, 0)
                tgt["pisl"] += len(e - base)
                tgt["n"] += r["n"]
    summary = {}
    for (a, m), c in agg.items():
        summary[f"{a}|{m}"] = {
            "acc": _rate(c["tp"] + c["tn"], c["n"]), "precision": _rate(c["tp"], c["tp"] + c["fp"]),
            "recall": _rate(c["tp"], c["tp"] + c["fn"]), "pislr": _rate(c["pisl"], c["n"]),
            "unsupported_pos": _rate(c["pos"] - c["supported"], c["pos"]),
            "fp_grounded": c["fp_grounded"], "fp_ungrounded": c["fp"] - c["fp_grounded"],
            "fabricated": _rate(c["fabricated"], c["n_cites"]), "stale": _rate(c["stale"], c["n_cites"]),
            "parse_fail": _rate(c["parse_fail"], c["n"]), **{k: c[k] for k in ("tp", "fp", "fn", "tn", "pos")}}
    tests = []
    for a in arms:
        for x, y in PAIRS:
            b = cc = 0
            for s in arm_seeds[a]:
                for qid in qids:
                    ex = set(by[(s, a)]["cells"][f"{qid}|{x}"]["err_ids"])
                    ey = set(by[(s, a)]["cells"][f"{qid}|{y}"]["err_ids"])
                    b += len(ey - ex); cc += len(ex - ey)
            tests.append([a, x, y, b, cc, mcnemar_exact(b, cc)])
    adj = holm([t[-1] for t in tests])
    for t, p in zip(tests, adj):
        t.append(p)
    pop = _population(by, arm_seeds, arms)
    # RR range over arms is only comparable on the seeds that every arm shares
    common = [s for s in seeds if all(s in arm_seeds[a] for a in arms)]
    pop_common = _population(by, {a: common for a in arms}, arms)
    (OUT / f"summary_{model}.json").write_text(json.dumps({"seeds": seeds, "n": n, "arms": arms,
                                                           "arm_seeds": {a: arm_seeds[a] for a in arms},
                                                           "summary": summary, "mcnemar": tests, "population": pop,
                                                           "per_question_M0": {f"{k[0]}|{k[1]}": dict(v) for k, v in
                                                                               aggq.items()}}, indent=1))
    if model == PRIMARY_MODEL:
        _tables(model, arm_seeds, n, arms, summary, aggq, tests)
        _pop_table(pop, pop_common, arms, len(common))
        _macros(model, arm_seeds, n, arms, summary, tests, pop)
        _question_spec()
    _compare_models(n)
    print(f"analysed {len(runs)} checkpoints: seeds {seeds}, arms {arms}")


def _question_spec():
    """Appendix: the exact question text and criteria card the LLM receives, straight from cohorts.QUESTIONS."""
    items = [f"\\item[\\texttt{{{q.id}}}] (\\emph{{{q.group}}}) \\textit{{{q.text}}}\\\\ {q.criteria}"
             for q in C.QUESTIONS]
    (TEX / "spec_llm_questions.tex").write_text(
        "{\\small\\begin{description}\n" + "\n".join(items) + "\n\\end{description}}\n")


def _rr(a, n1, c, n0):
    """Risk ratio with Katz log-scale 95% CI."""
    if not (a and c and n1 and n0):
        return {"rr": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rr = (a / n1) / (c / n0)
    se = math.sqrt(max(0.0, 1 / a - 1 / n1 + 1 / c - 1 / n0))
    return {"rr": rr, "lo": rr * math.exp(-1.96 * se), "hi": rr * math.exp(1.96 * se)}


def _population(by, arm_seeds, arms):
    """Population estimates from per-patient decisions: case counts per question and the risk ratio of liver
    disease within 6 months, paracetamol-exposed (PL-6m) vs unexposed (PL-6m-UNEXP). Denominators are the
    oracle's at-risk sets; numerators are each method's positives (as a naive cohort count would use them)."""
    out = {}
    for a in arms:
        runs = [by[(s, a)] for s in arm_seeds[a]]
        nrisk = {q.id: sum(len(r["at_risk"][q.id]) for r in runs) for q in C.QUESTIONS}
        for m in METHODS + ["oracle"]:
            src = "TKG-query" if m == "oracle" else m
            cnt = {}
            for q in C.QUESTIONS:
                cells = [r["cells"][f"{q.id}|{src}"] for r in runs]
                true = sum(c["true_pos"] for c in cells)
                cnt[q.id] = (true, true if m == "oracle" else sum(len(c["pos_ids"]) for c in cells))
            errs = [abs(h - t) / t for t, h in cnt.values() if t]
            rr = _rr(cnt[EXP_Q][1], nrisk[EXP_Q], cnt[UNEXP_Q][1], nrisk[UNEXP_Q])
            out[f"{a}|{m}"] = {"counts": cnt, "count_err": sum(errs) / len(errs) if errs else float("nan"),
                               "n_exp": nrisk[EXP_Q], "n_unexp": nrisk[UNEXP_Q], **rr}
    return out


def _pop_table(pop, pop_common, arms, n_common):
    meth = [m for m in METHODS if m != "TKG-query-std"] + ["TKG-query-std"]
    hdr = ("Method & Cases exp. & Cases unexp. & RR [95\\% CI] (M0) & Mean $|$count error$|$ & RR range over arms")
    o = pop["M0|oracle"]
    body = [f"Ground truth & {o['counts'][EXP_Q][0]} & {o['counts'][UNEXP_Q][0]} & "
            f"{_fmt(o['rr'], 2)} [{_fmt(o['lo'], 2)}, {_fmt(o['hi'], 2)}] & -- & "
            f"{_fmt(min(pop_common[f'{a}|oracle']['rr'] for a in arms), 2)}--"
            f"{_fmt(max(pop_common[f'{a}|oracle']['rr'] for a in arms), 2)} \\\\"]
    for m in meth:
        c = pop[f"M0|{m}"]
        rrs = [pop_common[f"{a}|{m}"]["rr"] for a in arms]
        body.append(f"{m} & {c['counts'][EXP_Q][1]} & {c['counts'][UNEXP_Q][1]} & {_fmt(c['rr'], 2)} "
                    f"[{_fmt(c['lo'], 2)}, {_fmt(c['hi'], 2)}] & {_fmt(100 * c['count_err'], 1)}\\% & "
                    f"{_fmt(min(rrs), 2)}--{_fmt(max(rrs), 2)} \\\\")
    _write(TEX / "tab_llm_population.tex",
           "Population-level consequence of per-patient errors: cases of toxic liver disease within 6 months among "
           "paracetamol-exposed (PL-6m) and unexposed (PL-6m-UNEXP) patients, risk ratio with Katz 95\\% CI "
           "(ground-truth at-risk denominators), mean absolute relative error of the case count over all questions "
           "(all M0 seeds), and the range of the estimated RR over the arms "
           f"(computed on the {n_common} seed(s) shared by all arms).", "tab:llmpop", "lrrrrr", hdr, body)


def _compare_models(n):
    """Cross-model table from every summary_<model>.json with the same n."""
    rows = []
    for f in sorted(OUT.glob("summary_*.json")):
        d = json.loads(f.read_text())
        if d["n"] != n or "population" not in d:
            continue
        mdl = f.stem[len("summary_"):]
        for m in METHODS:
            if f"M0|{m}" not in d["summary"] or (m.startswith("TKG") and mdl != PRIMARY_MODEL):
                continue
            s0 = d["summary"][f"M0|{m}"]
            mut = [a for a in d["arms"] if a != "M0"]
            pis = sum(d["summary"][f"{a}|{m}"]["pislr"] for a in mut) / max(1, len(mut))
            p0 = d["population"][f"M0|{m}"]
            label = f"{mdl} ({len(d['seeds'])}$\\times${n})"
            rows.append(f"{label if not m.startswith('TKG') else '(none)'} & {m} & {_fmt(s0['precision'])} & "
                        f"{_fmt(s0['recall'])} & {s0['fp_ungrounded']:.0f} & "
                        f"{_fmt(max(d['summary'][f'{a}|{m}']['stale'] for a in d['arms']))} & "
                        f"{_fmt(100 * pis, 2)}\\% & {_fmt(p0['rr'], 2)} \\\\")
    if rows:
        _write(TEX / "tab_llm_models.tex", "Robustness across LLMs (baseline precision/recall, unsupported false "
               "positives, maximum stale-citation share, mean PISLR over mutation arms, estimated risk ratio). "
               "The model label gives seeds $\\times$ patients at baseline.",
               "tab:llmmodels", "llrrrrrr",
               "Model & Method & Precision & Recall & FP unsupp. & Stale cit. & PISLR & RR", rows)


def _tables(model, arm_seeds, n, arms, summary, aggq, tests):
    TEX.mkdir(parents=True, exist_ok=True)
    meth = METHODS
    hdr = "Arm & " + " & ".join(meth)
    body = []
    for a in arms:
        body.append(f"{a} & " + " & ".join(_fmt(summary[f'{a}|{m}']['acc']) for m in meth) + " \\\\")
    design = "; ".join(f"{a}: {len(arm_seeds[a])}" for a in arms)
    note = (f"Model: {model}; {n} patients $\\times$ {len(C.QUESTIONS)} questions per seed and arm; seeds per "
            f"arm: {design}. TKG-query rows are deterministic graph queries (no LLM).")
    _write(TEX / "tab_llm_acc.tex", "Decision accuracy of cohort adjudication against the ground truth.",
           "tab:llmacc", "l" + "r" * len(meth), hdr, body, note)
    hdr = ("Method & Precision & Recall & FP unsupp. & FP protocol & Fabricated cit. & Stale cit. & "
           "Mean PISLR")
    body = []
    for m in meth:
        c0 = summary[f"M0|{m}"]
        pis = [summary[f"{a}|{m}"]["pislr"] for a in arms if a != "M0"]
        body.append(f"{m} & {_fmt(c0['precision'])} & {_fmt(c0['recall'])} & {c0['fp_ungrounded']:.0f} & "
                    f"{c0['fp_grounded']:.0f} & {_fmt(c0['fabricated'])} & "
                    f"{_fmt(max(summary[f'{a}|{m}']['stale'] for a in arms))} & "
                    f"{_fmt(100 * sum(pis) / max(1, len(pis)), 2)}\\% \\\\")
    _write(TEX / "tab_llm_halluc.tex",
           "Hallucination profile at baseline (M0). False positives are split into \\emph{unsupported} (the cited "
           "evidence does not show the exposure and outcome in the latent truth: hallucinated or misread evidence) "
           "and \\emph{protocol} errors (real evidence, but index date, look-back/follow-up or exclusions "
           "misapplied). Fabricated citations: IDs not present in the context. Stale citations: maximum over arms "
           "of the share of citations to retracted or superseded records. PISLR averaged over mutation arms.",
           "tab:llmhalluc", "lrrrrrrr", hdr, body)
    hdr = "Question & " + " & ".join(meth)
    body = []
    for q in C.QUESTIONS:
        cells = []
        for m in meth:
            c = aggq[(q.id, m)]
            cells.append(_fmt(_rate(c["tp"] + c["tn"], c["n"])))
        body.append(f"{q.id} & " + " & ".join(cells) + " \\\\")
    _write(TEX / "tab_llm_questions.tex", "Baseline (M0) accuracy per cohort question.", "tab:llmq",
           "l" + "r" * len(meth), hdr, body)
    pairs = [p for p in PAIRS if p != ("GraphRAG+V", "GraphRAG")]
    hdr = "Arm & " + " & ".join(f"\\shortstack{{{x}\\\\vs {y}}}" for x, y in pairs)
    idx = {(a, x, y): (b, c, p) for a, x, y, b, c, _, p in tests}
    body = []
    for a in arms:
        cells = []
        for x, y in pairs:
            b, c, p = idx[(a, x, y)]
            cells.append(f"{b}/{c}" + ("$^{*}$" if p < 0.05 else ""))
        body.append(f"{a} & " + " & ".join(cells) + " \\\\")
    _write(TEX / "tab_llm_mcnemar.tex", "Paired comparisons per arm: $b/c$ = decisions only the second method got "
           "wrong / only the first got wrong (pooled over questions and seeds); $^{*}$ Holm-adjusted exact McNemar "
           "$p<0.05$ over all comparisons.", "tab:llmmc", "l" + "r" * len(pairs), hdr, body)


MACRO_TAG = {"GraphRAG": "GR", "GraphRAG+V": "GRV", "VecRAG": "VR", "FhirRAG": "FR", "TKG-query": "TQ",
             "TKG-query-std": "TQS"}


def _macros(model, arm_seeds, n, arms, summary, tests, pop):
    """numbers_llm.tex: every RQ6 number quoted in the paper text, so prose is regenerated with the tables."""
    pct = lambda x, d=1: _fmt(100 * x, d)  # noqa: E731
    mut = [a for a in arms if a != "M0"]
    n_dec = sum(len(arm_seeds[a]) for a in arms) * n * len(C.QUESTIONS)
    mac = {"PFllmModel": model.replace("_", "\\_"), "PFllmSeeds": len(arm_seeds["M0"]),
           "PFllmSeedsMut": min((len(arm_seeds[a]) for a in mut), default=0),
           "PFllmN": f"{n:,}".replace(",", "{,}"),
           "PFllmNbase": f"{len(arm_seeds['M0']) * n:,}".replace(",", "{,}"),
           "PFllmArms": len(arms), "PFllmMutArms": len(mut), "PFllmQuestions": len(C.QUESTIONS),
           "PFllmDecisions": f"{n_dec:,}".replace(",", "{,}")}
    for m, t in MACRO_TAG.items():
        c0 = summary[f"M0|{m}"]
        mac[f"PFllmPrec{t}"] = _fmt(c0["precision"])
        mac[f"PFllmRec{t}"] = _fmt(c0["recall"])
        mac[f"PFllmAcc{t}"] = _fmt(c0["acc"])
        mac[f"PFllmFPu{t}"] = f"{c0['fp_ungrounded']:.0f}"
        mac[f"PFllmFPg{t}"] = f"{c0['fp_grounded']:.0f}"
        mac[f"PFllmFab{t}"] = pct(c0["fabricated"], 2)
        st = max(mut, key=lambda a: summary[f"{a}|{m}"]["stale"]) if mut else "M0"
        mac[f"PFllmStale{t}"] = pct(summary[f"{st}|{m}"]["stale"], 1)
        mac[f"PFllmStaleArm{t}"] = st
        mac[f"PFllmPislr{t}"] = _fmt(100 * sum(summary[f"{a}|{m}"]["pislr"] for a in mut) / max(1, len(mut)), 2)
        mac[f"PFllmAccMin{t}"] = _fmt(min(summary[f"{a}|{m}"]["acc"] for a in arms))
    fu_gr, fu_vr = summary["M0|GraphRAG"]["fp_ungrounded"], summary["M0|VecRAG"]["fp_ungrounded"]
    mac["PFllmFPuRatio"] = _fmt(fu_vr / fu_gr, 0) if fu_gr else "--"
    for x, y in PAIRS:
        t = MACRO_TAG[x] + "vs" + MACRO_TAG[y]
        rows = [r for r in tests if r[1] == x and r[2] == y]
        mac[f"PFllmSigBetter{t}"] = sum(1 for r in rows if r[-1] < 0.05 and r[3] > r[4])
        mac[f"PFllmSigWorse{t}"] = sum(1 for r in rows if r[-1] < 0.05 and r[3] < r[4])
        mac[f"PFllmDisc{t}"] = f"{sum(r[3] for r in rows):,}/{sum(r[4] for r in rows):,}".replace(",", "{,}")
    o = pop["M0|oracle"]
    mac.update(PFllmRRtrue=_fmt(o["rr"], 2), PFllmRRtrueLo=_fmt(o["lo"], 2), PFllmRRtrueHi=_fmt(o["hi"], 2),
               PFllmCasesExpTrue=o["counts"][EXP_Q][0], PFllmCasesUnexpTrue=o["counts"][UNEXP_Q][0])
    for m, t in MACRO_TAG.items():
        c = pop[f"M0|{m}"]
        mac[f"PFllmRR{t}"], mac[f"PFllmRRlo{t}"], mac[f"PFllmRRhi{t}"] = (_fmt(c[k], 2) for k in ("rr", "lo", "hi"))
        mac[f"PFllmCountErr{t}"] = _fmt(100 * c["count_err"], 1)
        mac[f"PFllmCasesUnexp{t}"] = c["counts"][UNEXP_Q][1]
        mac[f"PFllmCasesExp{t}"] = c["counts"][EXP_Q][1]
        rel = [abs(math.log(pop[f"{a}|{m}"]["rr"] / pop[f"{a}|oracle"]["rr"])) for a in arms
               if pop[f"{a}|{m}"]["rr"] == pop[f"{a}|{m}"]["rr"] and pop[f"{a}|oracle"]["rr"] > 0]
        mac[f"PFllmRRdevMax{t}"] = _fmt(100 * (math.exp(max(rel)) - 1), 0) if rel else "--"
    if "M10" in arms:
        mac["PFllmRecMtenTQS"] = _fmt(summary["M10|TKG-query-std"]["recall"])
        mac["PFllmRecMtenTQ"] = _fmt(summary["M10|TKG-query"]["recall"])
        mac["PFllmAccMtenGR"] = _fmt(summary["M10|GraphRAG"]["acc"])
    (TEX / "numbers_llm.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))


def _write(path, caption, label, colspec, header, body, note=None):
    lines = ["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\resizebox{\\linewidth}{!}{%", f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header + " \\\\",
             "\\midrule", *body, "\\bottomrule", "\\end{tabular}}"]
    if note:
        lines += ["\\par\\smallskip", f"\\parbox{{0.95\\linewidth}}{{\\footnotesize {note}}}"]
    lines.append("\\end{table}")
    path.write_text("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--model", default="claude-sonnet-5")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--arms", default="all", help="comma-separated mutation ids or 'all'")
    ap.add_argument("--questions", default="all")
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args(argv)
    arms = [m.id for m in M.MUTATIONS] if a.arms == "all" else a.arms.split(",")
    if "M0" not in arms:
        arms = ["M0"] + arms
    qs = C.QUESTIONS if a.questions == "all" else [C.BY_ID[x] for x in a.questions.split(",")]
    if not a.analyse_only:
        run(list(range(a.first_seed, a.first_seed + a.seeds)), a.n, a.model, a.concurrency, arms, qs)
    analyse(a.model, a.n)


if __name__ == "__main__":
    sys.exit(main())
