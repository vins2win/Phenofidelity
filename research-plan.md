# PhenoFidelity – Research Plan (v1)

Working definition (from [idea.md](idea.md)):
> PhenoFidelity measures whether phenotype **classification**, clinical **meaning**, source **evidence** and **lifecycle changes** remain faithful when the same patient history is represented in FHIR, openEHR, OMOP and a temporal knowledge graph (TKG).

Fidelity vector per phenotype `q` and representation `r`: `PF(q,r) = (CF, SF, EF, XF)` plus the headline metric **PISLR** (Phenotype-Impacting Semantic Loss Rate).

---

## 1. What ey-forge already gives us

| Asset | Where | Use in PhenoFidelity |
|---|---|---|
| Neo4j 5 Community (bolt 7687) | `docker-compose.yml`, `forge-engine/.../config/Neo4jConfig.java` | Hosts the TKG representation and the evidence graph |
| Bitemporal reified-fact model `(:CanonicalNode)-[:SUBJECT]->(:Fact{rel,valid_from,valid_to,tx_from,tx_to,confidence,source_id,ingest_id})-[:OBJECT]->(:Concept)` + `:SUPERSEDES` correction chains + `as_of(valid_at, tx_at)` reads | `forge-ai/src/services/knowledge_graph.py` | Core of the TKG representation; `tx_*` + `SUPERSEDES` directly support **change fidelity (XF)** |
| Concept nodes keyed `(system, code)` with `MAPS_TO` | `forge-ai/src/services/ontology.py` | Terminology layer; mapping-configuration experiments |
| FHIR / HL7v2 → CanonicalGraph handlers, mapping-driven ingestion | `forge-ai/src/services/ingestion/` | Reuse as the TKG renderer (FHIR → TKG path) |
| Field-level lineage `lineage_node` / `lineage_edge` (transformation_type, expr) + runtime lineage instances (EHR id, composition UID) | V3/V9/V10 migrations, `lineage/LineageService.java`, `NifiCallbackService` | Template for the **evidence chain** (criterion → assertion → mapping → rule → source path → source record) |
| Versioned, immutable terminology (`terminology_asset_version`, `terminology_concept`) | V11/V12/V21, `TerminologyController` | Terminology-version pinning; "terminology release changed" mutation |
| openEHR template store, AQL saved queries, OPT parsing | V20/V22/V33/V34, `openehr/`, `lineage/TemplateParser.java` | openEHR renderer + AQL target |
| Paracetamol → liver ≤6 months Cypher demo | `~/dev/demo/neo4j-graph-ai-demo.md` | Seed of phenotype family 1 |

### Gaps found (must be closed for the benchmark)

1. **No assertion semantics on `Fact`.** No verification status, clinical status, negation, experiencer, prescription-vs-administration. These are exactly the features most mutations target. → extend the Fact model (WP3).
2. **Two incompatible graph schemas in the same Neo4j DB.** `PatientGraphService.java` seeds a flat, non-temporal `Patient/Encounter/Diagnosis/LabResult` model; forge-ai uses `CanonicalNode/Fact/Concept`. The benchmark must use only the bitemporal model and must not mix with demo data.
3. **Neo4j Community has a single user database.** Isolation needs either a dedicated Neo4j container for the benchmark (recommended) or a strict label namespace (`:PF_*`).
4. **No OMOP CDM anywhere.** Needs a new renderer and a separate Postgres database (not the `forge` schema, so no Flyway changes in forge-engine).
5. **No FHIR server / CQL engine, no openEHR CDR in the stack.** Add HAPI FHIR (with CQL/CR module) and EHRbase as benchmark-only containers.
6. **No phenotype definition, no ground-truth evaluator, no synthetic history generator** beyond the demo seeders.

---

## 2. Architecture

```mermaid
flowchart LR
  G[Latent history generator<br/>seeded, YAML scenarios] --> L[(Latent histories<br/>ground truth, JSONL)]
  L --> M[Mutation engine<br/>12 operators]
  M --> RF[FHIR renderer] --> FHIR[(HAPI FHIR)]
  M --> RO[openEHR renderer] --> EHR[(EHRbase)]
  M --> RM[OMOP renderer] --> OMOP[(Postgres OMOP CDM)]
  M --> RT[TKG renderer] --> NEO[(Neo4j PF instance)]
  P[Phenotype IR<br/>q = I,X,T,C,O] --> C[Compiler]
  C --> CQL[CQL] --> FHIR
  C --> AQL[AQL] --> EHR
  C --> SQL[OMOP SQL] --> OMOP
  C --> CY[Cypher] --> NEO
  L --> O[Ground-truth evaluator<br/>pure Python on latent history]
  FHIR & EHR & OMOP & NEO --> E[Fidelity evaluator<br/>CF SF EF XF PISLR]
  O --> E
  E --> R[Results store + report]
```

**Design rule – the graph must not judge itself.** Ground truth comes from an evaluator running directly on latent histories (pure Python, no DB). Neo4j is one representation *under test*; it is also used to *store* evidence chains for analysis, but every evidence chain is validated against the latent history, not against the graph.

### Role of the graph DB (two distinct uses)

1. **Representation under test (TKG):** patient facts as bitemporal reified `Fact` nodes; phenotype compiled to Cypher with temporal windows (`duration()`), assertion filters and `as_of` semantics.
2. **Evidence & lineage graph (analysis layer):** per run, per patient, per criterion:
   `(:PF_Run)-[:EVALUATED]->(:PF_Decision{patient, member})-[:SATISFIED_BY]->(:PF_CriterionHit)-[:USES]->(:Fact)-[:DERIVED_FROM {rule, rule_version}]->(:PF_SourceRecord{repr, path})`
   This makes EF a graph query ("criteria with a complete path to a source record") and lets us compare evidence paths across representations for the same patient.

### Proposed TKG schema extension (WP3)

Add to `Fact` (all optional, default = asserted/confirmed/patient):
`verification_status` (confirmed|provisional|refuted|entered_in_error), `clinical_status` (active|resolved|inactive), `negated` (bool), `experiencer` (patient|family|other), `event_kind` (prescribed|dispensed|administered), `onset_time`, `recorded_time`, `value`, `unit`, `ref_low`, `ref_high`, `terminology_version`, `mapping_version`.
Index: `(rel, verification_status)`, `onset_time`. Keep backward compatible with `knowledge_graph.py` writer; every new property needs a unit test (repo rule).

---

## 3. Phenotype IR and compiler

Abstract spec `q = (I, X, T, C, O)` – inclusion, exclusion, temporal constraints, context constraints (assertion/experiencer/status), observation window – written in YAML, versioned.

Example (family 1):
```yaml
id: pf.liver.drug_induced.v1
index_event: {kind: medication, event_kind: administered, codes: {ATC: [N02BE01]}}
inclusion:
  - {id: I1, kind: lab, codes: {LOINC: ["1742-6"]}, value: {gt: ref_high}, window: {after_index: [0d, 90d]}}
  - {id: I2, kind: condition, codes: {ICD-10-GM: ["K71.*"]}, verification: confirmed, experiencer: patient, negated: false, window: {after_index: [0d, 180d]}}
exclusion:
  - {id: X1, kind: condition, codes: {ICD-10-GM: ["K70.*", "B15-B19"]}, window: {before_index: [365d, 0d]}}
observation: {min_lookback: 365d, min_followup: 180d}
```

Compiler targets: CQL (FHIR), AQL (openEHR), SQL (OMOP), Cypher (TKG). Each compiled query must also emit **evidence identifiers** (resource id / composition uid + path / OMOP row id / Fact id) per criterion, otherwise EF cannot be computed.

Expected research finding to document rather than hide: some constructs are not natively expressible in a target (e.g. cross-composition temporal joins in AQL, experiencer in OMOP). Record these as **expressivity gaps** with a fallback strategy (post-processing in the harness) and report them separately from data-model loss.

---

## 4. Phenotype families (v1)

| Family | Stresses | Key mutations |
|---|---|---|
| F1 Medication-associated liver event | prescription vs administration, lab timing, units/ref ranges, confirmed diagnosis | M5, M7, M8, M6 |
| F2 CKD progression | repeated eGFR, >90 day chronicity, threshold, ordering | M6, M7, M9, M15 |
| F3 Diagnosis assertion | confirmed/suspected, active/resolved, patient/family, negation | M1–M4 |

---

## 5. Mutation catalogue (v1 = 12 operators)

| ID | Mutation | Expected to affect | Fidelity dims |
|---|---|---|---|
| M1 | confirmed → suspected | F1, F3 | CF, SF |
| M2 | active → resolved | F3 | CF, SF |
| M3 | patient → family member | F3 | CF, SF |
| M4 | positive → negated | F1, F3 | CF, SF |
| M5 | administration → prescription only | F1 | CF, SF |
| M6 | onset date → recorded date | F1, F2 | CF, SF |
| M7 | unit conversion error (e.g. µmol/L vs mg/dL) | F1, F2 | CF, SF |
| M8 | reference range removed | F1 | SF |
| M9 | event duplicated | F2 | CF |
| M10 | ConceptMap changed | all | CF, EF |
| M11 | source event corrected (post-load) | all | XF |
| M12 | source event deleted / entered-in-error (post-load) | all | XF |

v2 adds: terminology hierarchy change, insufficient follow-up, encounter context lost, consent withdrawal.

Each mutation has: a precise operator on the latent history, a per-representation rendering rule (or "not representable" → that is itself a result), and an expected effect computed on the ground truth.

---

## 6. Metrics and statistics

- **CF**: accuracy, precision, recall, F1, Jaccard, FPR, FNR vs ground truth.
- **SF**: weighted feature agreement over `R_q(a)`; weights from the phenotype logic (features referenced by any criterion = weight 1, others 0) as primary; expert-elicited weights as sensitivity analysis.
- **EF**: share of required criteria with a complete, validated evidence chain to the original latent record.
- **XF**: correctly reflected changes / expected changes; **StaleAssertionRate**; plus propagation lag (number of pipeline cycles) – lag is secondary.
- **PISLR**: patients whose membership flipped *because of* an injected mutation / evaluated patients. Attribution via paired design: same patient with and without the mutation.
- Stats: paired design per patient → McNemar for CF differences between representations; bootstrap 95% CIs (patient-level resampling) for all ratios; mutation × representation interaction via mixed-effects logistic regression (patient random effect). Report the vector; composite score only with weight sensitivity analysis.

---

## 7. Experimental design

Factors: 3 phenotype families × 13 mutation conditions (none + 12) × 4 representations × 2 mapping configurations (canonical vs degraded ConceptMap).
Population: 1,000 latent patients per family, seeded, with controlled prevalence (≈30% members) and stratified borderline cases (near thresholds/window edges) so mutations actually matter.
Mutation application: each mutation applied at a fixed rate (e.g. 20% of eligible assertions) in separate arms – not combined in v1 – to keep attribution clean.

Answers RQ1 (CF across reps), RQ2 (PISLR by mutation), RQ3 (ablation: drop one semantic feature at a time from the renderer → minimum sufficient semantics), RQ4 (EF), RQ5 (XF via M11/M12 replayed after initial load).

### RQ6 – Knowledge graph as grounding layer for LLM cohort adjudication (added)

Question: does a TKG placed *on top of* FHIR/openEHR/OMOP reduce the semantic errors and hallucinations of LLM answers to cohort questions, and under which mutations?

- **Questions (11):** F1 formal + lay paraphrase; paracetamol → toxic liver disease within 3/6/12 months; NSAID → AKI ≤90 d; statin → myopathy ≤180 d; trick questions (amoxicillin never given, outcome *before* first dose, suspected-only); unexposed comparator (never administered paracetamol, same look-back/exclusion/6-month follow-up from a fixed reference date). Exposed + unexposed give a population-level risk ratio. Extended generator; base cohort unchanged.
- **Methods:** TKG-query-std (standard codes), TKG-query (hybrid source-or-standard), VecRAG (TF-IDF top-12 over current FHIR resources incl. entered-in-error + latest openEHR compositions), FhirRAG (FHIR resources with the *same* concept anchoring as the graph, date-ordered, FHIR-semantics note — separates "graph" from "precise retrieval"), GraphRAG (current, concept-anchored graph facts), GraphRAG+V (deterministic verifier re-derives every cited claim on the graph; can only reject positives).
- **Metrics:** accuracy/precision/recall, paired PISLR, fabricated citations, stale citations, false positives split into *unsupported* (hallucinated/misread evidence) vs *protocol* (real evidence, wrong index/window/exclusion). McNemar + Holm. Population: case counts and risk ratio (Katz CI) per method, ground-truth at-risk denominators, relative count error. Second model family (gpt-5.6-sol) via `--model`; `tab_llm_models.tex`.
- **Run:** `python -m phenofidelity.llm_experiment --seeds 5 --n 1000 --model claude-sonnet-5` (LiteLLM gateway, `PF_LLM_URL`); resumable via `results/llm/cache.sqlite` and per-(seed, arm) checkpoints; writes `paper/generated/tab_llm_*.tex` and `numbers_llm.tex`. Paper section: `paper/sections/llm.tex`.
- **Pilot (1 seed × 100 patients × 4 arms):** precision VecRAG 0.55, GraphRAG 0.74, GraphRAG+V 1.00; unsupported FPs 26 vs 2 vs 0; VecRAG 2.5% stale citations under M12, graph 0; hybrid TKG-query recall 1.00 vs 0.59 (std-only) under M10.
- **Pilot v2 (same scale, with FhirRAG + comparator):** claude-sonnet-5 precision VecRAG 0.57, FhirRAG 0.73, GraphRAG 0.72, GraphRAG+V 1.00; GraphRAG vs FhirRAG not significant in any arm, GraphRAG+V beats FhirRAG in 4/4; FhirRAG still 4.3% stale citations (M12). True RR 7.50; count error VecRAG 79%, GraphRAG 56%, FhirRAG 36%, GraphRAG+V 6%. gpt-5.6-sol is near ceiling with every method (precision ≥0.98) — the graph's advantage is model-dependent; currency and verifiability are not.
- **Still open:** embedding retrieval (none on the gateway); a FHIR-side verifier as an ablation.

---

## 8. Work packages

| WP | Content | Exit criterion |
|---|---|---|
| WP0 Literature & novelty | Systematic search (PubMed, ACM, arXiv, OHDSI/HL7/openEHR forums, GitHub/Zenodo) on phenotype portability, FHIR↔OMOP, openEHR↔OMOP, data-quality frameworks, high-fidelity phenotyping, PhEval; name/trademark check | Search protocol + gap table; go/no-go on name |
| WP1 Benchmark infra | `phenofidelity/` module (Python), docker-compose overlay: dedicated Neo4j PF instance, HAPI FHIR + CQL, EHRbase, Postgres OMOP CDM 5.4 | All four stores up locally; smoke load of 10 patients |
| WP2 Latent history + ground truth | Scenario DSL, seeded generator, ground-truth evaluator, unit tests per criterion | Ground-truth evaluator reproduces hand-computed membership on 50 crafted patients |
| WP3 Renderers | FHIR R4, openEHR (templates from template store), OMOP, TKG (extended Fact model); per-renderer provenance ids | Round-trip check: zero-mutation arm gives CF=1.0 or a documented expressivity gap |
| WP4 Phenotype IR + compiler | YAML IR, 4 back-ends emitting evidence ids | Compiled queries for F1–F3 run on all stores |
| WP5 Mutation engine | 12 operators, per-representation rendering rules | Each operator has a test with expected ground-truth effect |
| WP6 Evaluator + evidence graph | CF/SF/EF/XF/PISLR, evidence graph in Neo4j, stats | Metrics reproducible from a fixed seed |
| WP7 Experiments | Full design matrix, ablations (RQ3), change replay (RQ5) | Results tables + figures, frozen run manifest |
| WP8 Paper + open release | Manuscript, open reference implementation, Zenodo DOI | Submission-ready draft |
| WP9 LLM grounding (RQ6) | Cohort questions, GraphRAG / GraphRAG+V / VecRAG harness, citation audit, full run | `tab_llm_*` + `numbers_llm.tex` from a frozen cache |

Critical path: WP2 → WP3/WP4 (parallel) → WP5 → WP6 → WP7. WP0 runs in parallel and can still reshape the RQs.

---

## 9. Threats to validity (and mitigations)

- **Renderer bias** – our own renderers decide what is lost. Mitigate: follow published IGs (HL7 FHIR-to-OMOP IG, openEHR CKM archetypes, OMOP conventions); have each renderer reviewed by a second modeller; publish renderers.
- **Compiler bias** – a loss could come from the query, not the model. Mitigate: zero-mutation arm must be perfect or explained; separate "expressivity gap" from "representation loss".
- **Synthetic realism** – controlled histories are not real EHR distributions. Mitigate: state as a deliberate design choice (attribution); v2 adds governed real/anonymised data only after FORGE_ALLOW_REAL_DATA governance allows it.
- **Graph self-evaluation** – avoided by the rule that ground truth is computed only from latent histories.
- **Terminology licensing** – SNOMED CT / LOINC / ICD-10-GM content must not be redistributed; use code lists by reference and synthetic concept subsets where licensing is unclear.
- **RQ6 retrieval asymmetry** – GraphRAG gets concept-anchored context, VecRAG lexical top-k chunks; part of the gap is retrieval precision. Mitigated: FhirRAG comparator with identical anchoring, reported separately.
- **RQ6 verifier circularity** – the verifier is the graph query in another form, so GraphRAG+V cannot beat TKG-query. Frame the LLM's value as natural-language access + explanation, the graph's as grounding + verifiability.
- **RQ6 single model / synthetic data** – one LLM (claude-sonnet-5), synthetic cohort. Mitigated: second model family (gpt-5.6-sol); temperature 0 + cached responses for exact reproducibility.

---

## 10. Governance (aligned with repo rules)

- Synthetic data only; FORGE_ALLOW_REAL_DATA stays false.
- No terminology release files copied into the repo; reference by version id from the terminology registry.
- Benchmark stores run in their own containers/DBs; no changes to existing forge Flyway migrations. If forge-engine integration is needed later, it gets a new migration (next free: V35).
- Generated datasets and run outputs go to a temp/output directory outside the repo; only the generator, seeds and manifests are versioned.
- Every new rule (mutation operator, metric, Fact property) gets an automated test.

---

## 11. Open decisions

1. Benchmark harness language: Python in `phenofidelity/` (reuses forge-ai graph writer) vs Java in forge-engine. Recommendation: Python.
2. Dedicated Neo4j container vs label namespace in the shared one. Recommendation: dedicated container.
3. openEHR CDR: EHRbase (open source, already used in openehr-explorer local testing) – confirm.
4. FHIR phenotype language: CQL (standard) vs FHIR search + harness post-processing. Recommendation: CQL, with search fallback recorded as expressivity gap.
5. Target venue (JAMIA / JBI / AMIA Annual Symposium) – drives scope of WP7.
6. Clinical expert(s) for SF weight elicitation and phenotype review.
