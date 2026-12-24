"""Synthetic terminology bundle.

Source codes are real public code identifiers used by reference only (no release content is copied).
Standard concepts use OMOP's local concept-id range (>= 2,000,000,000) so no licensed vocabulary is redistributed.
"""
from __future__ import annotations

# ---- source code sets (used by FHIR/openEHR queries and the oracle) ----
PARACETAMOL = {("ATC", "N02BE01")}
ALT = {("LOINC", "1742-6")}
EGFR = {("LOINC", "33914-3"), ("LOINC", "62238-1")}
TOXIC_LIVER = {("ICD10GM", c) for c in ("K71.1", "K71.2", "K71.6", "K71.9")}
LIVER_EXCLUSION = {("ICD10GM", c) for c in ("K70.3", "K70.9", "B16.9", "B17.1", "B18.2")}
AKI = {("ICD10GM", c) for c in ("N17.0", "N17.9")}
T2DM = {("ICD10GM", c) for c in ("E11.90", "E11.20", "E11.40")}
NOISE_CONDITIONS = [("ICD10GM", "I10.90"), ("ICD10GM", "J45.9")]
NOISE_MEDS = [("ATC", "M01AE01")]
NOISE_LABS = [("LOINC", "2345-7")]

# ---- extension codes for the drug -> adverse-event cohort questions (GraphRAG experiment) ----
NSAID = {("ATC", "M01AE01"), ("ATC", "M01AB05")}  # ibuprofen, diclofenac
STATIN = {("ATC", "C10AA05"), ("ATC", "C10AA01")}  # atorvastatin, simvastatin
MYOPATHY = {("ICD10GM", "G72.0"), ("ICD10GM", "M62.82")}  # drug-induced myopathy, rhabdomyolysis
AMOXICILLIN = {("ATC", "J01CA04")}  # never generated: empty-cohort control

_BASE_SOURCE = sorted(
    PARACETAMOL | ALT | EGFR | TOXIC_LIVER | LIVER_EXCLUSION | AKI | T2DM
    | set(NOISE_CONDITIONS) | set(NOISE_MEDS) | set(NOISE_LABS)
)
# extension codes are appended so that the concept ids of the v1 benchmark are unchanged
ALL_SOURCE = _BASE_SOURCE + sorted((NSAID | STATIN | MYOPATHY | AMOXICILLIN) - set(_BASE_SOURCE))

LABELS = {
    ("ATC", "N02BE01"): "Paracetamol", ("ATC", "M01AE01"): "Ibuprofen", ("ATC", "M01AB05"): "Diclofenac",
    ("ATC", "C10AA05"): "Atorvastatin", ("ATC", "C10AA01"): "Simvastatin", ("ATC", "J01CA04"): "Amoxicillin",
    ("LOINC", "1742-6"): "Alanine aminotransferase (ALT) [Enzymatic activity/volume] in Serum or Plasma",
    ("LOINC", "33914-3"): "Glomerular filtration rate/1.73 sq M.predicted (MDRD)",
    ("LOINC", "62238-1"): "Glomerular filtration rate/1.73 sq M.predicted (CKD-EPI)",
    ("LOINC", "2345-7"): "Glucose [Mass/volume] in Serum or Plasma",
    ("ICD10GM", "K71.1"): "Toxic liver disease with hepatic necrosis",
    ("ICD10GM", "K71.2"): "Toxic liver disease with acute hepatitis",
    ("ICD10GM", "K71.6"): "Toxic liver disease with hepatitis, not elsewhere classified",
    ("ICD10GM", "K71.9"): "Toxic liver disease, unspecified",
    ("ICD10GM", "K70.3"): "Alcoholic cirrhosis of liver", ("ICD10GM", "K70.9"): "Alcoholic liver disease, unspecified",
    ("ICD10GM", "B16.9"): "Acute hepatitis B", ("ICD10GM", "B17.1"): "Acute hepatitis C",
    ("ICD10GM", "B18.2"): "Chronic viral hepatitis C",
    ("ICD10GM", "N17.0"): "Acute kidney failure with tubular necrosis",
    ("ICD10GM", "N17.9"): "Acute kidney failure, unspecified",
    ("ICD10GM", "E11.90"): "Type 2 diabetes mellitus without complications",
    ("ICD10GM", "E11.20"): "Type 2 diabetes mellitus with kidney complications",
    ("ICD10GM", "E11.40"): "Type 2 diabetes mellitus with neurological complications",
    ("ICD10GM", "I10.90"): "Essential hypertension", ("ICD10GM", "J45.9"): "Asthma, unspecified",
    ("ICD10GM", "G72.0"): "Drug-induced myopathy", ("ICD10GM", "M62.82"): "Rhabdomyolysis",
}

# ---- standard concepts (1:1 canonical ConceptMap) ----
_BASE = 2_000_100_000
CANONICAL_MAP: dict[tuple[str, str], int] = {sc: _BASE + i + 1 for i, sc in enumerate(ALL_SOURCE)}

BROADER_LIVER = 2_000_199_001  # "Disorder of liver" (not in any phenotype concept set)
BROADER_KIDNEY = 2_000_199_002
BROADER_DIABETES = 2_000_199_003
BROADER_MUSCLE = 2_000_199_004
STD_LABELS = {BROADER_LIVER: "Disorder of liver", BROADER_KIDNEY: "Disorder of kidney",
              BROADER_DIABETES: "Diabetes mellitus", BROADER_MUSCLE: "Disorder of muscle"}

# Degraded ConceptMap (mutation M10): fixed, documented subset of phenotype codes is unmapped or mapped too broadly.
DEGRADED_OVERRIDES: dict[tuple[str, str], int] = {
    ("ICD10GM", "K71.1"): BROADER_LIVER,
    ("ICD10GM", "K71.9"): 0,
    ("ICD10GM", "B18.2"): 0,
    ("ICD10GM", "N17.9"): BROADER_KIDNEY,
    ("LOINC", "62238-1"): 0,
    ("ICD10GM", "E11.90"): BROADER_DIABETES,
    # extension codes (only present in the extended cohort of the GraphRAG experiment)
    ("ICD10GM", "M62.82"): BROADER_MUSCLE,
    ("ATC", "M01AB05"): 0,
}
DEGRADED_MAP = {**CANONICAL_MAP, **DEGRADED_OVERRIDES}

MAPPING_VERSIONS = {"canonical": "pf-map-1.0", "degraded": "pf-map-1.0-degraded"}


def mapping(name: str) -> dict[tuple[str, str], int]:
    return CANONICAL_MAP if name == "canonical" else DEGRADED_MAP


def std_set(source_set) -> set[int]:
    """Phenotype concept set in standard space, authored against the canonical map."""
    return {CANONICAL_MAP[sc] for sc in source_set}


# OMOP local type / status / unit concepts
DRUG_TYPE_PRESCRIPTION = 2_000_800_001
DRUG_TYPE_ADMINISTRATION = 2_000_800_002
COND_TYPE_EHR = 2_000_800_010
COND_STATUS_CONFIRMED = 2_000_810_001
COND_STATUS_PRELIMINARY = 2_000_810_002
OBS_FAMILY_HISTORY = 2_000_900_001
UNIT_CONCEPTS = {
    "U/L": 2_000_300_001,
    "ukat/L": 2_000_300_002,
    "mL/min/{1.73_m2}": 2_000_300_003,
    "mL/s/{1.73_m2}": 2_000_300_004,
    "mmol/L": 2_000_300_005,
}

# ---- units ----
CANONICAL_UNIT = {"1742-6": "U/L", "33914-3": "mL/min/{1.73_m2}", "62238-1": "mL/min/{1.73_m2}", "2345-7": "mmol/L"}
ALT_UNIT = {"1742-6": "ukat/L", "33914-3": "mL/s/{1.73_m2}", "62238-1": "mL/s/{1.73_m2}"}
# factor to multiply a value in the key unit to obtain the canonical unit (UCUM-consistent)
UCUM_TO_CANONICAL = {"U/L": 1.0, "ukat/L": 60.0, "mL/min/{1.73_m2}": 1.0, "mL/s/{1.73_m2}": 60.0, "mmol/L": 1.0}

DEFAULT_ALT_ULN = 40.0  # phenotype-specified fallback when no reference interval is documented


def in_set(system: str, code: str, source_set) -> bool:
    return (system, code) in source_set
