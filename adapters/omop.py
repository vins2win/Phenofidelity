"""OMOP CDM v5.4 adapter (SQLite): convention-following ETL plus phenotype cohorts written in SQL.

ETL conventions: negated findings are not loaded; family history goes to OBSERVATION; suspected diagnoses
carry a preliminary condition_status; condition_start_date = onset if documented else recorded date; there is
no clinical-status column, so resolution is only expressible through condition_end_date. CDM rows carry no
source-record identifier, so updates and evidence are resolved through natural keys.
"""
from __future__ import annotations

import sqlite3

from .. import terminology as T
from ..model import day_to_iso, iso_to_day
from ..phenotypes import F3_REF_DAY, Decision
from .base import Adapter, Assertion, Resolution

DDL = """
CREATE TABLE person (person_id INTEGER PRIMARY KEY, gender_concept_id INTEGER, year_of_birth INTEGER,
  person_source_value TEXT);
CREATE TABLE observation_period (observation_period_id INTEGER PRIMARY KEY, person_id INTEGER,
  observation_period_start_date TEXT, observation_period_end_date TEXT, period_type_concept_id INTEGER);
CREATE TABLE condition_occurrence (condition_occurrence_id INTEGER PRIMARY KEY, person_id INTEGER,
  condition_concept_id INTEGER, condition_start_date TEXT, condition_end_date TEXT,
  condition_type_concept_id INTEGER, condition_status_concept_id INTEGER, condition_source_value TEXT,
  condition_source_concept_id INTEGER);
CREATE TABLE drug_exposure (drug_exposure_id INTEGER PRIMARY KEY, person_id INTEGER, drug_concept_id INTEGER,
  drug_exposure_start_date TEXT, drug_exposure_end_date TEXT, drug_type_concept_id INTEGER,
  drug_source_value TEXT);
CREATE TABLE measurement (measurement_id INTEGER PRIMARY KEY, person_id INTEGER, measurement_concept_id INTEGER,
  measurement_date TEXT, measurement_type_concept_id INTEGER, value_as_number REAL, unit_concept_id INTEGER,
  range_low REAL, range_high REAL, measurement_source_value TEXT, unit_source_value TEXT);
CREATE TABLE observation (observation_id INTEGER PRIMARY KEY, person_id INTEGER, observation_concept_id INTEGER,
  observation_date TEXT, observation_type_concept_id INTEGER, value_as_concept_id INTEGER,
  observation_source_value TEXT);
CREATE TABLE codeset (name TEXT, concept_id INTEGER);
CREATE INDEX ix_co ON condition_occurrence(person_id, condition_concept_id);
CREATE INDEX ix_de ON drug_exposure(person_id, drug_concept_id);
CREATE INDEX ix_m ON measurement(person_id, measurement_concept_id);
"""

CODE_SYSTEM = {code: sys_ for sys_, code in T.ALL_SOURCE}
UNIT_REV = {v: k for k, v in T.UNIT_CONCEPTS.items()}
STATUS = {"confirmed": T.COND_STATUS_CONFIRMED, "provisional": T.COND_STATUS_PRELIMINARY, None: None}
STATUS_REV = {v: k for k, v in STATUS.items()}

SQL_F1 = """
WITH idx AS (
  SELECT de.person_id, MIN(de.drug_exposure_start_date) AS t0
  FROM drug_exposure de JOIN observation_period op ON op.person_id = de.person_id
  WHERE de.drug_concept_id IN (SELECT concept_id FROM codeset WHERE name = 'PARACETAMOL')
    AND de.drug_type_concept_id = :admin
    AND de.drug_exposure_start_date BETWEEN op.observation_period_start_date AND op.observation_period_end_date
  GROUP BY de.person_id),
elig AS (
  SELECT idx.person_id, idx.t0,
         (SELECT MIN(drug_exposure_id) FROM drug_exposure d2 WHERE d2.person_id = idx.person_id
            AND d2.drug_exposure_start_date = idx.t0 AND d2.drug_type_concept_id = :admin
            AND d2.drug_concept_id IN (SELECT concept_id FROM codeset WHERE name = 'PARACETAMOL')) AS idx_id
  FROM idx JOIN observation_period op ON op.person_id = idx.person_id
  WHERE julianday(idx.t0) - julianday(op.observation_period_start_date) >= 365
    AND julianday(op.observation_period_end_date) - julianday(idx.t0) >= 180),
i1 AS (
  SELECT e.person_id, MIN(m.measurement_id) AS ev FROM elig e JOIN measurement m ON m.person_id = e.person_id
  WHERE m.measurement_concept_id IN (SELECT concept_id FROM codeset WHERE name = 'ALT')
    AND m.unit_concept_id = :ul
    AND julianday(m.measurement_date) - julianday(e.t0) BETWEEN 0 AND 90
    AND m.value_as_number > 3 * COALESCE(m.range_high, :default_uln)
  GROUP BY e.person_id),
i2 AS (
  SELECT e.person_id, MIN(co.condition_occurrence_id) AS ev
  FROM elig e JOIN condition_occurrence co ON co.person_id = e.person_id
  WHERE co.condition_concept_id IN (SELECT concept_id FROM codeset WHERE name = 'TOXIC_LIVER')
    AND co.condition_status_concept_id = :confirmed
    AND julianday(co.condition_start_date) - julianday(e.t0) BETWEEN 0 AND 180
  GROUP BY e.person_id)
SELECT e.person_id, e.idx_id, i1.ev, i2.ev
FROM elig e JOIN i1 ON i1.person_id = e.person_id JOIN i2 ON i2.person_id = e.person_id
WHERE NOT EXISTS (
  SELECT 1 FROM condition_occurrence x
  WHERE x.person_id = e.person_id
    AND x.condition_concept_id IN (SELECT concept_id FROM codeset WHERE name = 'LIVER_EXCLUSION')
    AND x.condition_status_concept_id = :confirmed
    AND julianday(e.t0) - julianday(x.condition_start_date) BETWEEN 0 AND 365)
"""

SQL_F2 = """
WITH labs AS (
  SELECT m.measurement_id AS id, m.person_id, m.measurement_date AS d, m.value_as_number AS v
  FROM measurement m JOIN observation_period op ON op.person_id = m.person_id
  WHERE m.measurement_concept_id IN (SELECT concept_id FROM codeset WHERE name = 'EGFR')
    AND m.unit_concept_id = :mlmin
    AND m.measurement_date BETWEEN op.observation_period_start_date AND op.observation_period_end_date),
aki AS (
  SELECT person_id, condition_start_date AS d FROM condition_occurrence
  WHERE condition_concept_id IN (SELECT concept_id FROM codeset WHERE name = 'AKI')
    AND condition_status_concept_id = :confirmed)
SELECT a.person_id, a.id, b.id
FROM labs a JOIN labs b ON b.person_id = a.person_id
WHERE a.v < 60 AND b.v < 60 AND julianday(b.d) - julianday(a.d) >= 90
  AND NOT EXISTS (SELECT 1 FROM labs c WHERE c.person_id = a.person_id AND c.d BETWEEN a.d AND b.d AND c.v >= 60)
  AND NOT EXISTS (SELECT 1 FROM aki k WHERE k.person_id = a.person_id
                  AND (abs(julianday(k.d) - julianday(a.d)) <= 14 OR abs(julianday(k.d) - julianday(b.d)) <= 14))
ORDER BY a.person_id, a.d, a.v, b.d, b.v
"""

SQL_F3 = """
SELECT co.person_id, MIN(co.condition_occurrence_id)
FROM condition_occurrence co
WHERE co.condition_concept_id IN (SELECT concept_id FROM codeset WHERE name = 'T2DM')
  AND co.condition_status_concept_id = :confirmed
  AND co.condition_start_date <= :ref
  AND (co.condition_end_date IS NULL OR co.condition_end_date > :ref)
GROUP BY co.person_id
"""

SQL = {"F1": SQL_F1, "F2": SQL_F2, "F3": SQL_F3}
PARAMS = {"admin": T.DRUG_TYPE_ADMINISTRATION, "ul": T.UNIT_CONCEPTS["U/L"], "default_uln": T.DEFAULT_ALT_ULN,
          "confirmed": T.COND_STATUS_CONFIRMED, "mlmin": T.UNIT_CONCEPTS["mL/min/{1.73_m2}"],
          "ref": day_to_iso(F3_REF_DAY)}
CODESETS = {"PARACETAMOL": T.PARACETAMOL, "ALT": T.ALT, "TOXIC_LIVER": T.TOXIC_LIVER,
            "LIVER_EXCLUSION": T.LIVER_EXCLUSION, "EGFR": T.EGFR, "AKI": T.AKI, "T2DM": T.T2DM}


def _pid(person_id: int) -> str:
    return f"P{person_id:05d}"


class OmopAdapter(Adapter):
    name = "OMOP"
    carries_source_id = False

    def __init__(self):
        self.db = sqlite3.connect(":memory:")
        self.db.executescript(DDL)
        for name, s in CODESETS.items():  # concept sets authored in standard space (canonical map)
            self.db.executemany("INSERT INTO codeset VALUES (?, ?)", [(name, c) for c in T.std_set(s)])
        self.map = T.CANONICAL_MAP

    def _insert(self, pnum, r):
        c = self.db
        if r.kind == "condition":
            if r.negated:
                return  # negative assertions are not represented in CONDITION_OCCURRENCE
            if r.experiencer == "family":
                c.execute("INSERT INTO observation (person_id, observation_concept_id, observation_date, "
                          "observation_type_concept_id, value_as_concept_id, observation_source_value) "
                          "VALUES (?,?,?,?,?,?)", (pnum, T.OBS_FAMILY_HISTORY, day_to_iso(r.key_day), T.COND_TYPE_EHR,
                                                   self.map.get((r.system, r.code), 0), r.code))
                return
            status = STATUS[r.verification]
            c.execute("INSERT INTO condition_occurrence (person_id, condition_concept_id, condition_start_date, "
                      "condition_end_date, condition_type_concept_id, condition_status_concept_id, "
                      "condition_source_value, condition_source_concept_id) VALUES (?,?,?,?,?,?,?,?)",
                      (pnum, self.map.get((r.system, r.code), 0), day_to_iso(r.key_day), day_to_iso(r.abatement_day),
                       T.COND_TYPE_EHR, status, r.code, 0))
        elif r.kind == "medication":
            typ = T.DRUG_TYPE_ADMINISTRATION if r.med_event == "administered" else T.DRUG_TYPE_PRESCRIPTION
            c.execute("INSERT INTO drug_exposure (person_id, drug_concept_id, drug_exposure_start_date, "
                      "drug_exposure_end_date, drug_type_concept_id, drug_source_value) VALUES (?,?,?,?,?,?)",
                      (pnum, self.map.get((r.system, r.code), 0), day_to_iso(r.onset_day), day_to_iso(r.onset_day),
                       typ, r.code))
        else:
            c.execute("INSERT INTO measurement (person_id, measurement_concept_id, measurement_date, "
                      "measurement_type_concept_id, value_as_number, unit_concept_id, range_low, range_high, "
                      "measurement_source_value, unit_source_value) VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (pnum, self.map.get((r.system, r.code), 0), day_to_iso(r.onset_day), T.COND_TYPE_EHR, r.value,
                       T.UNIT_CONCEPTS.get(r.unit, 0), r.ref_low, r.ref_high, r.code, r.unit))

    def load(self, patients, mapping_name):
        self.map = T.mapping(mapping_name)
        for p in patients:
            pnum = int(p.patient_id[1:])
            self.db.execute("INSERT INTO person VALUES (?,?,?,?)", (pnum, 8532 if p.sex == "F" else 8507,
                                                                     p.birth_year, p.patient_id))
            self.db.execute("INSERT INTO observation_period (person_id, observation_period_start_date, "
                            "observation_period_end_date, period_type_concept_id) VALUES (?,?,?,?)",
                            (pnum, day_to_iso(p.obs_start), day_to_iso(p.obs_end), T.COND_TYPE_EHR))
            for r in p.doc:  # no source identifier -> re-sent messages are inserted again
                self._insert(pnum, r)
        self.db.commit()

    def _locate(self, r):
        """Incremental ETL: locate the CDM row of a source record by natural key (person, source code, date)."""
        pnum = int(r.patient_id[1:])
        if r.kind == "condition" and r.negated:
            return None, []
        if r.kind == "condition" and r.experiencer == "family":
            t, idc, q = "observation", "observation_id", ("observation_source_value", "observation_date")
        elif r.kind == "condition":
            t, idc, q = "condition_occurrence", "condition_occurrence_id", ("condition_source_value",
                                                                            "condition_start_date")
        elif r.kind == "medication":
            t, idc, q = "drug_exposure", "drug_exposure_id", ("drug_source_value", "drug_exposure_start_date")
        else:
            t, idc, q = "measurement", "measurement_id", ("measurement_source_value", "measurement_date")
        rows = self.db.execute(f"SELECT {idc} FROM {t} WHERE person_id = ? AND {q[0]} = ? AND {q[1]} = ?",
                               (pnum, r.code, day_to_iso(r.key_day))).fetchall()
        return (t, idc), [x[0] for x in rows]

    def apply_change(self, ch):
        tbl, ids = self._locate(ch.before)
        if tbl is None or len(ids) != 1:
            return  # not locatable or ambiguous: the change cannot be applied safely
        t, idc = tbl
        if ch.kind == "delete":
            self.db.execute(f"DELETE FROM {t} WHERE {idc} = ?", (ids[0],))
        elif t == "measurement":
            self.db.execute("UPDATE measurement SET value_as_number = ? WHERE measurement_id = ?",
                            (ch.after.value, ids[0]))
        elif t == "condition_occurrence":
            status = STATUS[ch.after.verification]
            self.db.execute("UPDATE condition_occurrence SET condition_status_concept_id = ? "
                            "WHERE condition_occurrence_id = ?", (status, ids[0]))
        self.db.commit()

    def query(self, family, patients):
        out = {p.patient_id: Decision(False) for p in patients}
        for row in self.db.execute(SQL[family], PARAMS):
            pid = _pid(row[0])
            if out[pid].member:
                continue  # keep earliest pair (ORDER BY) for F2
            if family == "F1":
                ev = {"INDEX": f"drug_exposure/{row[1]}", "I1": f"measurement/{row[2]}",
                      "I2": f"condition_occurrence/{row[3]}"}
            elif family == "F2":
                ev = {"C1": f"measurement/{row[1]}", "C2": f"measurement/{row[2]}"}
            else:
                ev = {"I1": f"condition_occurrence/{row[1]}"}
            out[pid] = Decision(True, ev)
        return out

    # ---------- read-back, evidence ----------
    def _assertions(self, where_table=None, where_id=None):
        out = []
        cond = (lambda t: (f" WHERE {t}_id = ?" if where_table == t else " WHERE 0") if where_table else "")
        args = (lambda t: (where_id,) if where_table == t else ())
        for row in self.db.execute("SELECT condition_occurrence_id, person_id, condition_concept_id, "
                                   "condition_start_date, condition_end_date, condition_status_concept_id, "
                                   "condition_source_value FROM condition_occurrence"
                                   + cond("condition_occurrence"), args("condition_occurrence")):
            day = iso_to_day(row[3])
            f = {"concept": row[2], "onset_day": day, "abatement_day": iso_to_day(row[4]),
                 "clinical_status": "resolved" if row[4] else "active", "negated": False, "experiencer": "patient",
                 "verification": STATUS_REV[row[5]]}
            out.append(Assertion(_pid(row[1]), "condition", CODE_SYSTEM[row[6]], row[6], day, f, None,
                                 f"condition_occurrence/{row[0]}"))
        for row in self.db.execute("SELECT observation_id, person_id, value_as_concept_id, observation_date, "
                                   "observation_source_value FROM observation" + cond("observation"),
                                   args("observation")):
            day = iso_to_day(row[3])
            # observation_date is the recording date; OMOP has no slot for the relative's onset
            f = {"concept": row[2], "onset_day": None, "abatement_day": None, "clinical_status": "active",
                 "negated": False, "experiencer": "family", "verification": "confirmed"}
            out.append(Assertion(_pid(row[1]), "condition", CODE_SYSTEM[row[4]], row[4], day, f, None,
                                 f"observation/{row[0]}"))
        for row in self.db.execute("SELECT drug_exposure_id, person_id, drug_concept_id, drug_exposure_start_date, "
                                   "drug_type_concept_id, drug_source_value FROM drug_exposure"
                                   + cond("drug_exposure"), args("drug_exposure")):
            day = iso_to_day(row[3])
            f = {"concept": row[2], "onset_day": day,
                 "med_event": "administered" if row[4] == T.DRUG_TYPE_ADMINISTRATION else "prescribed"}
            out.append(Assertion(_pid(row[1]), "medication", CODE_SYSTEM[row[5]], row[5], day, f, None,
                                 f"drug_exposure/{row[0]}"))
        for row in self.db.execute("SELECT measurement_id, person_id, measurement_concept_id, measurement_date, "
                                   "value_as_number, unit_concept_id, range_high, measurement_source_value "
                                   "FROM measurement" + cond("measurement"), args("measurement")):
            day = iso_to_day(row[3])
            f = {"concept": row[2], "onset_day": day, "value": row[4], "unit": UNIT_REV.get(row[5]),
                 "ref_high": row[6]}
            out.append(Assertion(_pid(row[1]), "lab", CODE_SYSTEM[row[7]], row[7], day, f, None,
                                 f"measurement/{row[0]}"))
        return out

    def readback(self):
        return self._assertions()

    def resolve(self, ref):
        t, rid = ref.split("/")
        a = self._assertions(t, int(rid))
        if not a:
            return Resolution([], None, None, None)
        a = a[0]
        match = {"kind": a.kind, **({"med_event": a.features["med_event"]} if a.kind == "medication" else {})}
        return Resolution(None, a.code, a.day, a.features.get("value"), a.patient_id, match)
