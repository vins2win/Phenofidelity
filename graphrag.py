"""RQ6: Does a temporal knowledge graph make LLM cohort answers less hallucinated?

Methods (per patient x question; ground truth from the oracle on the latent history):
  TKG-query-std    deterministic graph query over standard concepts only (no LLM)
  TKG-query        deterministic graph query, hybrid source/standard concept match (no LLM)
  GraphRAG         LLM adjudicates from the patient's temporal-KG sub-graph (current facts, assertion properties,
                   standard + source concept, source id) and cites fact ids
  GraphRAG+V       GraphRAG answer accepted only if a deterministic verifier can re-derive every cited claim on
                   the graph (fact exists and is current, concept, modifiers, temporal window, exclusions)
  VecRAG           LLM adjudicates from top-k raw FHIR R4 resources + openEHR compositions retrieved by TF-IDF
  FhirRAG          LLM adjudicates from the patient's FHIR R4 resources selected with the SAME concept anchoring as
                   GraphRAG (FHIR search by code, all statuses), with a FHIR-semantics note: isolates the graph's
                   contribution from that of precise retrieval
"""
from __future__ import annotations

import json
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from . import cohorts as C
from . import terminology as T
from .model import day_to_iso, iso_to_day
from .phenotypes import Decision

LLM_METHODS = ["GraphRAG", "VecRAG", "FhirRAG"]
METHODS = ["TKG-query-std", "TKG-query", "GraphRAG", "GraphRAG+V", "FhirRAG", "VecRAG"]
TOP_K = 12
ROLES = ("exposure", "lab", "outcome", "exclusion")

SYSTEM = ("You are a clinical cohort adjudicator for an observational study. Decide whether ONE patient meets the "
          "cohort definition using ONLY the evidence provided. Do not assume facts that are not in the evidence. "
          "Respond with a single JSON object and nothing else.")

ANSWER = ('Answer with JSON only:\n{"member": true|false, "exposure": [ids], "lab": [ids], "outcome": [ids], '
          '"exclusion": [ids], "rationale": "<= 25 words"}\n'
          "Cite only IDs that appear under EVIDENCE. exposure = the index administration; lab = the qualifying lab "
          "result (only if the definition requires one); outcome = the qualifying diagnosis; exclusion = any "
          "diagnosis that excludes the patient. If the evidence does not establish membership, answer false.")

GRAPH_SCHEMA = ("EVIDENCE is the patient's sub-graph from a bitemporal knowledge graph: "
                "(:Patient)-[:SUBJECT]->(:Fact {rel, ...})-[:OBJECT]->(:Concept {system, code})-[:MAPS_TO]->"
                "(:Concept {standard}). Only facts current as of now are shown (corrected or retracted facts are "
                "closed and excluded). valid_from is the clinical onset/effective date. Assertion properties that "
                "are absent take the graph defaults: verification_status=confirmed, experiencer=patient, "
                "negated=false, event_kind=administered.")

DOC_SCHEMA = ("EVIDENCE are raw source documents retrieved for this patient from the clinical data platform: FHIR R4 "
              "resources (JSON) and openEHR compositions (JSON with archetype paths). The same clinical event may "
              "appear in both formats.")

FHIR_SCHEMA = ("EVIDENCE are the patient's FHIR R4 resources whose code is in the question's value sets (FHIR search "
               "by code; resources of every status are returned), with code display names. FHIR semantics: "
               "MedicationAdministration = the drug was given; MedicationRequest = a prescription/order only. "
               "Condition.verificationStatus: confirmed | provisional (suspected) | refuted (ruled out) | "
               "entered-in-error (record retracted); an absent verificationStatus means it was not stated. "
               "status=entered-in-error on any resource means the record was retracted. FamilyMemberHistory "
               "describes a relative, not the patient. onsetDateTime/effectiveDateTime are clinical dates; "
               "recordedDate/issued are documentation dates.")


def _label(sc):
    return T.LABELS.get(sc, "")


def _std_label(std):
    if not std:
        return "unmapped"
    if std in T.STD_LABELS:
        return T.STD_LABELS[std]
    inv = {v: k for k, v in T.CANONICAL_MAP.items()}
    return _label(inv[std]) if std in inv else str(std)


# ---------------- graph context ----------------
def graph_context(q, graph, pid):
    """Concept-anchored retrieval: current facts whose source code or standard concept is in the question's
    concept sets (hybrid anchoring), sorted by time."""
    codes = q.exposure | q.outcome | q.exclusion | q.lab
    lines, alias = [], {}
    facts = []
    for fid in graph.by_patient.get(pid, []):
        f = graph.facts[fid]
        if f["tx_to"] is not None:
            continue
        v = C.view_fact(fid, f, graph.maps_to)
        if C.matches(v, codes, "hybrid"):
            facts.append((f["valid_from"], fid, f, v))
    for _, fid, f, v in sorted(facts, key=lambda x: (x[0], x[1])):
        a = f"F{fid}"
        alias[a] = ("graph", fid)
        props = [f"valid_from={day_to_iso(f['valid_from'])}", f"recorded={day_to_iso(f['recorded_time'])}"]
        for k in ("event_kind", "verification_status", "clinical_status", "negated", "experiencer"):
            if k in f:
                props.append(f"{k}={str(f[k]).lower()}")
        if f["valid_to"] is not None:
            props.append(f"valid_to={day_to_iso(f['valid_to'])}")
        if f["rel"] == "HAS_LAB_RESULT":
            props.append(f"value={f['value']}" + (f" {f['unit']}" if f.get("unit") else ""))
            if f.get("ref_high") is not None:
                props.append(f"ref_high={f['ref_high']}")
        props.append(f"source_id={f['source_id']}")
        lines.append(f"{a} | {f['rel']} | {f['system']} {f['code']} \"{_label((f['system'], f['code']))}\" "
                     f"-MAPS_TO-> \"{_std_label(v.std)}\" | " + "; ".join(props))
    return lines or ["(no facts for the question's concepts)"], alias


# ---------------- document context ----------------
def _with_display(o):
    if isinstance(o, dict):
        o = {k: _with_display(v) for k, v in o.items()}
        if "system" in o and "code" in o and isinstance(o.get("code"), str):
            from .adapters.fhir import SYS_REV
            sc = (SYS_REV.get(o["system"]), o["code"])
            if sc in T.LABELS:
                o["display"] = T.LABELS[sc]
        if "terminology_id" in o and "code_string" in o:
            from .adapters.openehr import TERM_REV
            sc = (TERM_REV.get(o["terminology_id"]), o["code_string"])
            if sc in T.LABELS:
                o["value"] = T.LABELS[sc]
        return o
    if isinstance(o, list):
        return [_with_display(x) for x in o]
    return o


def patient_docs(fhir, ehr, pid):
    """Current FHIR resources (search returns entered-in-error resources with their status) and the latest
    non-deleted openEHR compositions of the patient."""
    docs = []
    for k in fhir.by_patient.get(pid, []):
        res = fhir.store[k]
        docs.append((("fhir", k), json.dumps(_with_display(res), separators=(",", ":"))))
    for uid in ehr.by_ehr.get(pid, []):
        c = ehr.versioned[uid][-1]
        if c["lifecycle_state"] == "deleted":
            continue
        docs.append((("ehr", uid), json.dumps(_with_display(c), separators=(",", ":"))))
    return docs


class DocRetriever:
    def __init__(self, fhir, ehr, patients):
        self.docs = {p.patient_id: patient_docs(fhir, ehr, p.patient_id) for p in patients}
        corpus = [t for d in self.docs.values() for _, t in d] or ["empty"]
        self.vec = TfidfVectorizer(token_pattern=r"[A-Za-z0-9.\-/]+", sublinear_tf=True).fit(corpus)

    def context(self, q, pid, k=TOP_K):
        docs = self.docs.get(pid, [])
        if not docs:
            return ["(no documents)"], {}
        qv = self.vec.transform([q.text + " " + q.criteria])
        sims = linear_kernel(qv, self.vec.transform([t for _, t in docs]))[0]
        top = sorted(range(len(docs)), key=lambda i: (-sims[i], i))[:k]
        lines, alias = [], {}
        for n, i in enumerate(sorted(top), 1):
            a = f"D{n}"
            alias[a] = docs[i][0]
            lines.append(f"{a}: {docs[i][1]}")
        return lines, alias


def _fhir_cc(res):
    t = res["resourceType"]
    if t in ("MedicationAdministration", "MedicationRequest"):
        return res["medicationCodeableConcept"]
    if t == "FamilyMemberHistory":
        return res["condition"][0]["code"]
    return res.get("code")


def _fhir_day(res):
    d = (res.get("onsetDateTime") or res.get("effectiveDateTime") or res.get("authoredOn")
         or res.get("recordedDate") or res.get("date")
         or ((res.get("condition") or [{}])[0].get("onsetPeriod") or {}).get("start"))
    return iso_to_day(d) if d else 10 ** 9


def fhir_context(q, fhir, pid):
    """Same hybrid concept anchoring as graph_context, over the FHIR store (source code in the value set, or its
    ConceptMap target in the standard set)."""
    from .adapters.fhir import SYS_REV
    codes = q.exposure | q.outcome | q.exclusion | q.lab
    std = T.std_set(codes)
    hits = []
    for k in fhir.by_patient.get(pid, []):
        res = fhir.store[k]
        cc = _fhir_cc(res)
        if not cc:
            continue
        c = cc["coding"][0]
        sc = (SYS_REV.get(c["system"]), c["code"])
        if sc in codes or fhir.cmap.get(sc, 0) in std:
            hits.append((_fhir_day(res), k, res))
    lines, alias = [], {}
    for n, (_, k, res) in enumerate(sorted(hits, key=lambda x: (x[0], x[1])), 1):
        a = f"R{n}"
        alias[a] = ("fhir", k)
        # Models often cite a shown resource by its own FHIR id; that is grounded, not fabricated.
        alias.setdefault(str(res.get("id")), ("fhir", k))
        lines.append(f"{a}: " + json.dumps(_with_display(res), separators=(",", ":")))
    return lines or ["(no resources for the question's concepts)"], alias


def prompt(q, schema, p, lines):
    user = (f"QUESTION: {q.text}\nCOHORT DEFINITION: {q.criteria}\n"
            f"PATIENT observation period: {day_to_iso(p.obs_start)} to {day_to_iso(p.obs_end)}.\n"
            f"{schema}\nEVIDENCE:\n" + "\n".join(lines) + "\n\n" + ANSWER)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


# ---------------- answers ----------------
def parse(text):
    if text is None:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(d.get("member"), bool):
        return None
    out = {"member": d["member"]}
    for r in ROLES:
        ids = d.get(r) or []
        out[r] = [str(x) for x in (ids if isinstance(ids, list) else [ids])]
    return out


def source_ids(item, graph, fhir, ehr):
    kind, ref = item
    if kind == "graph":
        return [graph.facts[ref]["source_id"]]
    if kind == "fhir":
        return [fhir.store[ref]["identifier"][0]["value"]]
    return [x["id"] for x in ehr.versioned[ref][-1]["feeder_audit"]["originating_system_item_ids"]]


def _is_retracted_doc(item, fhir):
    if item[0] != "fhir":
        return False
    res = fhir.store[item[1]]
    vs = (res.get("verificationStatus") or {}).get("coding", [{}])[0].get("code")
    return res.get("status") == "entered-in-error" or vs == "entered-in-error"


def citation_audit(q, ans, alias, p, graph, fhir, ehr):
    """Classifies every citation and checks whether a positive answer is supported by the latent truth."""
    truth = {r.record_id: r for r in p.truth}
    cites = [(r, a) for r in ROLES for a in ans[r]]
    fabricated = [a for _, a in cites if a not in alias]
    stale = 0
    role_recs = {r: [] for r in ROLES}
    for r, a in cites:
        if a not in alias:
            continue
        sids = source_ids(alias[a], graph, fhir, ehr)
        if _is_retracted_doc(alias[a], fhir) or not any(s in truth for s in sids):
            stale += 1
        role_recs[r] += [C.view_record(truth[s]) for s in sids if s in truth]
    supported = False
    if ans["member"]:
        status = "provisional" if q.outcome_status == "suspected_only" else "confirmed"
        if q.unexposed:
            t0 = p.obs_start + q.lookback
            supported = any(C.is_outcome(q, v, t0, status=status) for v in role_recs["outcome"])
        for e in ([] if q.unexposed else role_recs["exposure"]):
            if not C.is_exposure(q, e):
                continue
            t0 = e.day
            if q.lab and not any(C.is_lab(q, v, t0) for v in role_recs["lab"]):
                continue
            if any(C.is_outcome(q, v, t0, status=status) for v in role_recs["outcome"]):
                supported = True
                break
    return {"n_cites": len(cites), "fabricated": len(fabricated), "stale": stale, "supported": supported}


def verify(q, ans, alias, p, graph) -> bool:
    """Deterministic claim check on the graph (not on the truth): every cited fact must exist in the retrieved
    sub-graph, be current, and satisfy its role; the index must be the graph's first administration; no exclusion
    fact may exist in the graph."""
    if any(a not in alias for r in ROLES for a in ans[r]):
        return False
    views = [C.view_fact(fid, f, graph.maps_to) for fid in graph.by_patient.get(p.patient_id, [])
             if (f := graph.facts[fid])["tx_to"] is None]
    cited = {r: [C.view_fact(alias[a][1], graph.facts[alias[a][1]], graph.maps_to) for a in ans[r]] for r in ROLES}
    gold = C.evaluate(q, views, p.obs_start, p.obs_end, mode="hybrid")
    ix = C.index_day(q, views, p.obs_start, p.obs_end, "hybrid")
    if ix is None:
        return False
    t0 = ix[0]
    if not q.unexposed and not any(C.is_exposure(q, v, "hybrid") and v.day == t0 for v in cited["exposure"]):
        return False
    if q.lab and not any(C.is_lab(q, v, t0, "hybrid") for v in cited["lab"]):
        return False
    status = "provisional" if q.outcome_status == "suspected_only" else "confirmed"
    if not any(C.is_outcome(q, v, t0, "hybrid", status=status) for v in cited["outcome"]):
        return False
    if q.outcome_status == "suspected_only" and any(C.is_outcome(q, v, t0, "hybrid") for v in views):
        return False
    if q.exclusion and any(C.is_exclusion(q, v, t0, "hybrid") for v in views):
        return False
    return gold.member


def graph_query(q, graph, p, mode):
    views = [C.view_fact(fid, f, graph.maps_to) for fid in graph.by_patient.get(p.patient_id, [])
             if (f := graph.facts[fid])["tx_to"] is None]
    return C.evaluate(q, views, p.obs_start, p.obs_end, mode=mode)


def run_arm(pats, questions, graph, fhir, ehr, llm, progress=None):
    """Returns per (question, method) {patient_id: record} for one mutation arm."""
    retr = DocRetriever(fhir, ehr, pats)
    jobs, meta = [], []
    for q in questions:
        for p in pats:
            gl, ga = graph_context(q, graph, p.patient_id)
            jobs.append(prompt(q, GRAPH_SCHEMA, p, gl)); meta.append((q, p, "GraphRAG", ga))
            dl, da = retr.context(q, p.patient_id)
            jobs.append(prompt(q, DOC_SCHEMA, p, dl)); meta.append((q, p, "VecRAG", da))
            fl, fa = fhir_context(q, fhir, p.patient_id)
            jobs.append(prompt(q, FHIR_SCHEMA, p, fl)); meta.append((q, p, "FhirRAG", fa))
    answers = llm.complete_many(jobs, progress)
    out = {}
    for (q, p, method, alias), text in zip(meta, answers):
        ans = parse(text)
        rec = {"error": text is None, "parse_fail": text is not None and ans is None}
        if ans is None:
            ans = {"member": False, **{r: [] for r in ROLES}}
        rec.update(member=ans["member"], **citation_audit(q, ans, alias, p, graph, fhir, ehr))
        out.setdefault((q.id, method), {})[p.patient_id] = rec
        if method == "GraphRAG":
            ok = ans["member"] and verify(q, ans, alias, p, graph)
            v = dict(rec, member=ok, supported=rec["supported"] and ok)
            out.setdefault((q.id, "GraphRAG+V"), {})[p.patient_id] = v
    for q in questions:
        for mode, name in (("std", "TKG-query-std"), ("hybrid", "TKG-query")):
            out[(q.id, name)] = {}
            for p in pats:
                d: Decision = graph_query(q, graph, p, mode)
                ans = {"member": d.member, **{r: [f"F{d.evidence[r]}"] if r in d.evidence else [] for r in ROLES}}
                alias = {f"F{fid}": ("graph", fid) for fid in d.evidence.values()}
                out[(q.id, name)][p.patient_id] = {"member": d.member, "error": False, "parse_fail": False,
                                                   **citation_audit(q, ans, alias, p, graph, fhir, ehr)}
    return out
