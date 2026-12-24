import pytest

from phenofidelity import mutations as M
from phenofidelity.adapters.fhir import FhirAdapter
from phenofidelity.adapters.graph import GraphAdapter
from phenofidelity.adapters.omop import OmopAdapter
from phenofidelity.adapters.openehr import OpenEhrAdapter
from phenofidelity.evaluate import holm, mcnemar_exact, wilson
from phenofidelity.generator import generate
from phenofidelity.model import Patient, Record
from phenofidelity.phenotypes import FAMILIES, oracle
from phenofidelity.runner import run_seed

ADAPTERS = [FhirAdapter, OpenEhrAdapter, OmopAdapter, lambda: GraphAdapter("TKG")]


@pytest.fixture(scope="module")
def run():
    return run_seed(7, 300, full=True)


def _patient(*records):
    p = Patient("P00000", 1960, "F", 0, 2921)
    p.truth = list(records)
    p.doc = [r.clone() for r in records]
    return p


def _t2dm(**kw):
    base = dict(record_id="P00000-R001", patient_id="P00000", kind="condition", system="ICD10GM",
                code="E11.90", onset_day=1000, recorded_day=1005)
    return Record(**{**base, **kw})


def test_generator_is_deterministic():
    a, b = generate(50, 3), generate(50, 3)
    assert [(r.record_id, r.code, r.onset_day, r.value) for p in a for r in p.truth] == \
           [(r.record_id, r.code, r.onset_day, r.value) for p in b for r in p.truth]


@pytest.mark.parametrize("rec,expected", [
    (_t2dm(), True),
    (_t2dm(verification="provisional"), False),
    (_t2dm(negated=True), False),
    (_t2dm(experiencer="family"), False),
    (_t2dm(clinical_status="resolved"), False),
    (_t2dm(abatement_day=2000), False),
])
def test_oracle_f3_semantics(rec, expected):
    assert oracle("F3", _patient(rec)).member is expected


@pytest.mark.parametrize("make", ADAPTERS)
@pytest.mark.parametrize("rec", [_t2dm(), _t2dm(verification="provisional"), _t2dm(negated=True),
                                 _t2dm(experiencer="family", onset_day=None)])
def test_adapters_agree_with_oracle_on_assertion_status(make, rec):
    p = _patient(rec)
    ad = make()
    ad.load([p], "canonical")
    assert ad.query("F3", [p])[p.patient_id].member == oracle("F3", p).member


def test_doc_and_mapping_mutations_do_not_change_truth():
    for mut in M.MUTATIONS:
        if mut.layer not in ("doc", "mapping"):
            continue
        pats = generate(200, 11)
        before = {f: [oracle(f, p).member for p in pats] for f in FAMILIES}
        M.apply(mut.id, pats, 11)
        assert {f: [oracle(f, p).member for p in pats] for f in FAMILIES} == before, mut.id


def test_main_adapters_exact_at_baseline(run):
    for r in run["rows"]:
        if r["arm"] == "M0" and r["rep"] in ("FHIR", "openEHR", "TKG"):
            assert r["cf"] == 1.0 and r["sf"] == pytest.approx(1.0, abs=0.01) and r["ef"] == 1.0, r


def test_expected_robustness_signatures(run):
    pisl = {(r["arm"], r["family"], r["rep"]): r["pisl"] for r in run["rows"]}
    assert all(pisl[("M7", f, "FHIR")] == 0 for f in FAMILIES)  # UCUM-aware comparison
    assert all(pisl[("M9", f, rep)] == 0 for f in FAMILIES for rep in ("FHIR", "TKG"))  # identifier dedup
    assert all(pisl[("M10", f, rep)] == 0 for f in FAMILIES for rep in ("FHIR", "openEHR"))  # source codes
    assert sum(pisl[("M10", f, "OMOP")] for f in FAMILIES) > 0


def test_pisl_zero_at_baseline(run):
    assert all(r["pisl"] == 0 for r in run["rows"] if r["arm"] == "M0")


def test_terminology_server_variant_depends_on_conceptmap(run):
    pisl = {(r["arm"], r["family"], r["rep"]): r["pisl"] for r in run["rows"]}
    assert all(r["cf"] == 1.0 for r in run["rows"] if r["arm"] == "M0" and r["rep"] == "FHIR-TS")
    assert sum(pisl[("M10", f, "FHIR-TS")] for f in FAMILIES) > 0


def test_undocumented_verification_uses_representation_default():
    p = _patient(_t2dm())
    p.doc = [p.doc[0].clone(verification=None)]
    assert oracle("F3", p).member
    for make, expected in ((FhirAdapter, False), (OpenEhrAdapter, False), (OmopAdapter, False),
                           (lambda: GraphAdapter("TKG"), True)):
        ad = make()
        ad.load([p], "canonical")
        assert ad.query("F3", [p])[p.patient_id].member is expected


def test_stats():
    lo, hi = wilson(0, 100)
    assert lo == 0.0 and 0.03 < hi < 0.04
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 2 ** 10)
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


# ---------------- RQ6: cohort questions, GraphRAG harness ----------------
from phenofidelity import cohorts as C  # noqa: E402
from phenofidelity import graphrag as G  # noqa: E402
from phenofidelity.llm import MockLLM  # noqa: E402
from phenofidelity.llm_experiment import run_one  # noqa: E402

_ALL_TRUE_NO_CITES = '{"member": true, "exposure": [], "lab": [], "outcome": [], "exclusion": []}'


def test_extended_cohort_keeps_base_and_f1_question_equals_f1_oracle():
    a, b = generate(300, 5), generate(300, 5, extended=True)
    assert all([(r.record_id, r.code, r.onset_day, r.value) for r in pa.truth] ==
               [(r.record_id, r.code, r.onset_day, r.value) for r in pb.truth[:len(pa.truth)]] for pa, pb in zip(a, b))
    assert all(C.oracle(C.BY_ID["F1-formal"], p).member == oracle("F1", p).member for p in b)
    assert sum(C.oracle(C.BY_ID["NSAID-AKI"], p).member for p in b) > 0
    assert not any(C.oracle(C.BY_ID["TRICK-AMOX"], p).member for p in b)


def test_uncited_positive_is_unsupported_and_rejected_by_verifier():
    res = run_one(3, "M0", 120, MockLLM(lambda _: _ALL_TRUE_NO_CITES), [C.BY_ID["PL-6m"]])["cells"]
    for m in ("GraphRAG", "VecRAG"):
        assert res[f"PL-6m|{m}"]["pos"] == 120 and res[f"PL-6m|{m}"]["supported"] == 0
    assert res["PL-6m|GraphRAG+V"]["pos"] == 0


def test_fabricated_citations_are_counted():
    fake = '{"member": true, "exposure": ["F999999"], "lab": [], "outcome": ["D99"], "exclusion": []}'
    res = run_one(3, "M0", 50, MockLLM(lambda _: fake), [C.BY_ID["PL-6m"]])["cells"]
    assert res["PL-6m|GraphRAG"]["fabricated"] == 100 and res["PL-6m|GraphRAG+V"]["pos"] == 0


def test_deterministic_graph_query_exact_and_hybrid_match_survives_degraded_map():
    qs = C.QUESTIONS
    m0 = run_one(2, "M0", 300, MockLLM(lambda _: "{}"), qs)["cells"]
    m10 = run_one(2, "M10", 300, MockLLM(lambda _: "{}"), qs)["cells"]
    for q in qs:
        assert m0[f"{q.id}|TKG-query"]["err_ids"] == [], q.id
        assert m0[f"{q.id}|TKG-query"]["supported"] == m0[f"{q.id}|TKG-query"]["pos"]
        assert m10[f"{q.id}|TKG-query"]["err_ids"] == [], q.id
    assert sum(len(m10[f"{q.id}|TKG-query-std"]["err_ids"]) for q in qs) > 0


def test_graph_context_hides_retracted_facts_while_fhir_search_returns_them():
    pats = generate(200, 4, extended=True)
    M.apply("M12", pats, 4, codes=M.PHENO_CODES | C.EXT_CODES)
    p = next(p for p in pats if any(ch.kind == "delete" and ch.before.kind == "medication" for ch in p.changes))
    gone = next(ch.record_id for ch in p.changes if ch.kind == "delete" and ch.before.kind == "medication")
    g, f, e = GraphAdapter("TKG"), FhirAdapter(), OpenEhrAdapter()
    for ad in (g, f, e):
        ad.load([p], "canonical"); ad.run_lifecycle([p])
    q = C.BY_ID["PL-6m"] if ("ATC", "N02BE01") in {(c.before.system, c.before.code) for c in p.changes} \
        else C.BY_ID["NSAID-AKI"] if any(c.before.code in ("M01AE01", "M01AB05") for c in p.changes) \
        else C.BY_ID["STATIN-MYO"]
    lines, _ = G.graph_context(q, g, p.patient_id)
    assert not any(f"source_id={gone}" in ln for ln in lines)
    assert any(gone in t and "entered-in-error" in t for _, t in G.patient_docs(f, e, p.patient_id))


def test_parse_answer():
    assert G.parse('text {"member": false, "exposure": "F1"} tail') == {
        "member": False, "exposure": ["F1"], "lab": [], "outcome": [], "exclusion": []}
    assert G.parse("not json") is None and G.parse('{"member": "yes"}') is None


def test_fhir_context_uses_same_anchoring_and_keeps_retracted_and_family_resources():
    pats = generate(300, 2, extended=True)
    q = C.BY_ID["PL-6m"]
    f, g = FhirAdapter(), GraphAdapter("TKG")
    f.load(pats, "degraded"); g.load(pats, "degraded")
    fam = next(p for p in pats if any(r.experiencer == "family" and (r.system, r.code) in q.outcome for r in p.doc))
    lines, alias = G.fhir_context(q, f, fam.patient_id)
    assert any('"FamilyMemberHistory"' in ln for ln in lines)  # source code anchoring survives the degraded map
    assert {f"R{i}" for i in range(1, len(lines) + 1)} <= set(alias)
    assert all(a.startswith("R") or f'"id":"{a}"' in "".join(lines) for a in alias)  # raw ids only if shown
    assert all(f.store[k]["resourceType"] != "Patient" for _, k in alias.values())


def test_unexposed_comparator_semantics():
    q = C.BY_ID["PL-6m-UNEXP"]
    pats = generate(1000, 1, extended=True)
    exposed = C.BY_ID["PL-6m"]
    for p in pats:
        m = C.oracle(q, p).member
        if m:  # members never received paracetamol and are at risk
            assert C.oracle_at_risk(q, p) and not C.oracle_at_risk(exposed, p)
            assert not any(r.kind == "medication" and r.med_event == "administered" and (r.system, r.code)
                           in q.exposure for r in p.truth)
    assert sum(C.oracle(q, p).member for p in pats) > 10
    g = GraphAdapter("TKG")
    g.load(pats, "canonical")
    p = next(p for p in pats if C.oracle(q, p).member)
    d = G.graph_query(q, g, p, "hybrid")
    ans = {"member": True, "exposure": [], "lab": [], "outcome": [f"F{d.evidence['outcome']}"], "exclusion": []}
    alias = {a: ("graph", int(a[1:])) for a in ans["outcome"]}
    assert G.verify(q, ans, alias, p, g)


def test_risk_ratio_katz():
    from phenofidelity.llm_experiment import _rr
    r = _rr(40, 100, 10, 100)
    assert abs(r["rr"] - 4.0) < 1e-9 and r["lo"] < 4.0 < r["hi"]
    assert _rr(5, 100, 0, 100)["rr"] != _rr(5, 100, 0, 100)["rr"]  # undefined without unexposed cases -> NaN


def test_bootstrap_ci_does_not_depend_on_cluster_order():
    from phenofidelity.experiment import boot_ci
    per = {f"p{i}": (i % 3) for i in range(200)}
    assert boot_ci(per, 500, 3) == boot_ci(dict(reversed(list(per.items()))), 500, 3)


def test_analyse_keeps_mutation_arms_with_fewer_seeds_than_baseline(tmp_path, monkeypatch):
    import json

    import phenofidelity.llm_experiment as LE
    monkeypatch.setattr(LE, "OUT", tmp_path)
    monkeypatch.setattr(LE, "TEX", tmp_path)
    (tmp_path / "arms").mkdir()
    qs = C.QUESTIONS
    for s, arm in [(1, "M0"), (1, "M12"), (2, "M0")]:
        res = run_one(s, arm, 40, MockLLM(lambda _: "{}"), qs)
        (tmp_path / "arms" / f"mock_s{s}_n40_{arm}.json").write_text(json.dumps(res))
    LE.analyse("mock", 40)
    d = json.loads((tmp_path / "summary_mock.json").read_text())
    assert d["arms"] == ["M0", "M12"] and d["arm_seeds"] == {"M0": [1, 2], "M12": [1]}
    m0, m12 = d["summary"]["M0|TKG-query"], d["summary"]["M12|TKG-query"]
    assert sum(m0[k] for k in ("tp", "fp", "fn", "tn")) == 2 * sum(m12[k] for k in ("tp", "fp", "fn", "tn"))
