"""Isolated local persistence for KLH Business Reality records."""
from contextlib import contextmanager
from datetime import datetime, timezone
import os
import sqlite3
from typing import Any, Iterator

from business_reality import METHODOLOGY_VERSION
from business_reality.methodology import QUESTIONS

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "business_reality.db")

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS businesses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    trading_name TEXT NOT NULL DEFAULT '',
    business_type TEXT NOT NULL DEFAULT 'Restaurant',
    location TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    business_id INTEGER NOT NULL REFERENCES businesses(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    assessment_date TEXT NOT NULL,
    period_start TEXT NOT NULL DEFAULT '',
    period_end TEXT NOT NULL DEFAULT '',
    scope_notes TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'Draft' CHECK(status IN ('Draft','In progress','Ready for review','Issued')),
    methodology_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS assessment_responses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    assessment_id INTEGER NOT NULL REFERENCES assessments(id) ON DELETE CASCADE,
    question_id TEXT NOT NULL,
    dimension_key TEXT NOT NULL,
    question_text TEXT NOT NULL,
    score INTEGER CHECK(score IS NULL OR score BETWEEN 1 AND 5),
    evaluation_status TEXT NOT NULL DEFAULT 'not_evaluated'
        CHECK(evaluation_status IN ('scored','not_evaluated','not_applicable')),
    evidence_type TEXT NOT NULL DEFAULT 'Not assessed',
    confidence TEXT NOT NULL DEFAULT 'Insufficient',
    evidence_source TEXT NOT NULL DEFAULT '',
    evidence_date TEXT NOT NULL DEFAULT '',
    period_covered TEXT NOT NULL DEFAULT '',
    limitation TEXT NOT NULL DEFAULT '',
    follow_up TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    UNIQUE(assessment_id, question_id)
);
CREATE TABLE IF NOT EXISTS critical_risks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    assessment_id INTEGER NOT NULL REFERENCES assessments(id) ON DELETE CASCADE,
    category TEXT NOT NULL,
    severity TEXT NOT NULL,
    description TEXT NOT NULL,
    evidence_type TEXT NOT NULL DEFAULT 'Not assessed',
    evidence_source TEXT NOT NULL DEFAULT '',
    immediate_action TEXT NOT NULL DEFAULT '',
    owner TEXT NOT NULL DEFAULT '',
    due_date TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'Open' CHECK(status IN ('Open','Monitoring','Resolved')),
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS financial_inputs (
    assessment_id INTEGER PRIMARY KEY REFERENCES assessments(id) ON DELETE CASCADE,
    net_sales REAL,
    opening_stock REAL,
    purchases REAL,
    closing_stock REAL,
    cost_adjustments REAL,
    labour_cost REAL,
    waste_value REAL,
    waste_denominator REAL,
    waste_denominator_label TEXT NOT NULL DEFAULT '',
    currency TEXT NOT NULL DEFAULT 'ZAR',
    period_covered TEXT NOT NULL DEFAULT '',
    evidence_type TEXT NOT NULL DEFAULT 'Not assessed',
    confidence TEXT NOT NULL DEFAULT 'Insufficient',
    evidence_source TEXT NOT NULL DEFAULT '',
    limitations TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS findings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    assessment_id INTEGER NOT NULL REFERENCES assessments(id) ON DELETE CASCADE,
    dimension_key TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL,
    problem TEXT NOT NULL DEFAULT '',
    evidence TEXT NOT NULL DEFAULT '',
    evidence_type TEXT NOT NULL DEFAULT 'Not assessed',
    confidence TEXT NOT NULL DEFAULT 'Insufficient',
    impact TEXT NOT NULL DEFAULT '',
    root_cause_to_investigate TEXT NOT NULL DEFAULT '',
    recommendation TEXT NOT NULL DEFAULT '',
    priority TEXT NOT NULL DEFAULT 'Important' CHECK(priority IN ('Urgent','Important','Opportunity')),
    owner TEXT NOT NULL DEFAULT '',
    timeframe TEXT NOT NULL DEFAULT '',
    success_measure TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS action_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    assessment_id INTEGER NOT NULL REFERENCES assessments(id) ON DELETE CASCADE,
    finding_id INTEGER REFERENCES findings(id) ON DELETE SET NULL,
    phase TEXT NOT NULL DEFAULT 'First 30 days' CHECK(phase IN ('First 30 days','Days 31-60','Days 61-90','Later')),
    action TEXT NOT NULL,
    owner TEXT NOT NULL DEFAULT '',
    due_date TEXT NOT NULL DEFAULT '',
    measure TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'Not started' CHECK(status IN ('Not started','In progress','Complete','Blocked')),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_assessments_business_date ON assessments(business_id, assessment_date DESC);
CREATE INDEX IF NOT EXISTS idx_responses_assessment_dimension ON assessment_responses(assessment_id, dimension_key);
CREATE INDEX IF NOT EXISTS idx_risks_assessment_status ON critical_risks(assessment_id, status);
CREATE INDEX IF NOT EXISTS idx_findings_assessment ON findings(assessment_id);
CREATE INDEX IF NOT EXISTS idx_actions_assessment_phase ON action_items(assessment_id, phase);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def initialize_database() -> None:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with sqlite3.connect(DB_PATH, timeout=15) as connection:
        connection.executescript(SCHEMA)


@contextmanager
def _connection() -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(DB_PATH, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def list_businesses() -> list[dict[str, Any]]:
    with _connection() as connection:
        rows = connection.execute("SELECT * FROM businesses ORDER BY name COLLATE NOCASE").fetchall()
        return [dict(row) for row in rows]


def create_business(name: str, trading_name: str = "", business_type: str = "Restaurant", location: str = "", notes: str = "") -> int:
    now = _now()
    with _connection() as connection:
        cursor = connection.execute(
            "INSERT INTO businesses(name,trading_name,business_type,location,notes,created_at,updated_at) VALUES(?,?,?,?,?,?,?)",
            (name.strip(), trading_name.strip(), business_type, location.strip(), notes.strip(), now, now),
        )
        return int(cursor.lastrowid)


def create_assessment(business_id: int, title: str, assessment_date: str, period_start: str = "", period_end: str = "", scope_notes: str = "") -> int:
    now = _now()
    with _connection() as connection:
        cursor = connection.execute(
            "INSERT INTO assessments(business_id,title,assessment_date,period_start,period_end,scope_notes,status,methodology_version,created_at,updated_at) VALUES(?,?,?,?,?,?,'Draft',?,?,?)",
            (business_id, title.strip(), assessment_date, period_start, period_end, scope_notes.strip(), METHODOLOGY_VERSION, now, now),
        )
        assessment_id = int(cursor.lastrowid)
        connection.executemany(
            "INSERT INTO assessment_responses(assessment_id,question_id,dimension_key,question_text) VALUES(?,?,?,?)",
            [(assessment_id, question.id, question.dimension, question.text) for question in QUESTIONS],
        )
        return assessment_id


def list_assessments() -> list[dict[str, Any]]:
    with _connection() as connection:
        rows = connection.execute(
            "SELECT a.*, b.name AS business_name FROM assessments a JOIN businesses b ON b.id=a.business_id ORDER BY a.assessment_date DESC,a.id DESC"
        ).fetchall()
        return [dict(row) for row in rows]


def get_assessment(assessment_id: int) -> dict[str, Any] | None:
    with _connection() as connection:
        row = connection.execute(
            "SELECT a.*,b.name AS business_name,b.trading_name,b.business_type,b.location FROM assessments a JOIN businesses b ON b.id=a.business_id WHERE a.id=?",
            (assessment_id,),
        ).fetchone()
        if row is None:
            return None
        result = dict(row)
        for key, sql in {
            "responses": "SELECT * FROM assessment_responses WHERE assessment_id=? ORDER BY dimension_key,question_id",
            "risks": "SELECT * FROM critical_risks WHERE assessment_id=? ORDER BY CASE severity WHEN 'Critical' THEN 1 WHEN 'High' THEN 2 WHEN 'Moderate' THEN 3 ELSE 4 END,id DESC",
            "findings": "SELECT * FROM findings WHERE assessment_id=? ORDER BY CASE priority WHEN 'Urgent' THEN 1 WHEN 'Important' THEN 2 ELSE 3 END,id DESC",
            "actions": "SELECT * FROM action_items WHERE assessment_id=? ORDER BY CASE phase WHEN 'First 30 days' THEN 1 WHEN 'Days 31-60' THEN 2 WHEN 'Days 61-90' THEN 3 ELSE 4 END,due_date,id",
        }.items():
            result[key] = [dict(item) for item in connection.execute(sql, (assessment_id,)).fetchall()]
        financial = connection.execute("SELECT * FROM financial_inputs WHERE assessment_id=?", (assessment_id,)).fetchone()
        result["financial_inputs"] = dict(financial) if financial else {}
        return result


def save_response(assessment_id: int, question_id: str, score: int | None, evaluation_status: str, evidence_type: str, confidence: str, evidence_source: str = "", evidence_date: str = "", period_covered: str = "", limitation: str = "", follow_up: str = "", notes: str = "") -> None:
    if evaluation_status == "scored" and score not in (1, 2, 3, 4, 5):
        raise ValueError("A scored response must have a score from 1 to 5.")
    if evaluation_status != "scored":
        score = None
    with _connection() as connection:
        connection.execute(
            "UPDATE assessment_responses SET score=?,evaluation_status=?,evidence_type=?,confidence=?,evidence_source=?,evidence_date=?,period_covered=?,limitation=?,follow_up=?,notes=? WHERE assessment_id=? AND question_id=?",
            (score, evaluation_status, evidence_type, confidence, evidence_source.strip(), evidence_date, period_covered.strip(), limitation.strip(), follow_up.strip(), notes.strip(), assessment_id, question_id),
        )
        connection.execute("UPDATE assessments SET updated_at=? WHERE id=?", (_now(), assessment_id))


def set_assessment_status(assessment_id: int, status: str) -> None:
    if status not in ("Draft", "In progress", "Ready for review"):
        raise ValueError("Unknown assessment status.")
    with _connection() as connection:
        connection.execute("UPDATE assessments SET status=?,updated_at=? WHERE id=?", (status, _now(), assessment_id))


def save_financial_inputs(assessment_id: int, data: dict[str, Any]) -> None:
    columns = ("net_sales", "opening_stock", "purchases", "closing_stock", "cost_adjustments", "labour_cost", "waste_value", "waste_denominator", "waste_denominator_label", "currency", "period_covered", "evidence_type", "confidence", "evidence_source", "limitations")
    values = [data.get(column) for column in columns]
    values[-1] = (values[-1] or "").strip()
    names = ",".join(columns)
    placeholders = ",".join("?" for _ in columns)
    updates = ",".join(f"{column}=excluded.{column}" for column in columns)
    with _connection() as connection:
        connection.execute(
            f"INSERT INTO financial_inputs(assessment_id,{names},updated_at) VALUES(?,{placeholders},?) ON CONFLICT(assessment_id) DO UPDATE SET {updates},updated_at=excluded.updated_at",
            [assessment_id, *values, _now()],
        )


def create_risk(assessment_id: int, data: dict[str, Any]) -> int:
    with _connection() as connection:
        cursor = connection.execute(
            "INSERT INTO critical_risks(assessment_id,category,severity,description,evidence_type,evidence_source,immediate_action,owner,due_date,status,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (assessment_id, data["category"], data["severity"], data["description"].strip(), data.get("evidence_type", "Not assessed"), data.get("evidence_source", "").strip(), data.get("immediate_action", "").strip(), data.get("owner", "").strip(), data.get("due_date", ""), data.get("status", "Open"), _now()),
        )
        return int(cursor.lastrowid)


def update_risk_status(risk_id: int, status: str) -> None:
    if status not in ("Open", "Monitoring", "Resolved"):
        raise ValueError("Unknown risk status.")
    with _connection() as connection:
        connection.execute("UPDATE critical_risks SET status=? WHERE id=?", (status, risk_id))


def create_finding(assessment_id: int, data: dict[str, Any]) -> int:
    columns = ("dimension_key", "title", "problem", "evidence", "evidence_type", "confidence", "impact", "root_cause_to_investigate", "recommendation", "priority", "owner", "timeframe", "success_measure")
    with _connection() as connection:
        cursor = connection.execute(
            f"INSERT INTO findings(assessment_id,{','.join(columns)},created_at) VALUES({','.join('?' for _ in range(len(columns)+2))})",
            [assessment_id, *[data.get(column, "") for column in columns], _now()],
        )
        return int(cursor.lastrowid)


def create_action(assessment_id: int, data: dict[str, Any]) -> int:
    with _connection() as connection:
        cursor = connection.execute(
            "INSERT INTO action_items(assessment_id,finding_id,phase,action,owner,due_date,measure,status,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (assessment_id, data.get("finding_id") or None, data["phase"], data["action"].strip(), data.get("owner", "").strip(), data.get("due_date", ""), data.get("measure", "").strip(), data.get("status", "Not started"), _now()),
        )
        return int(cursor.lastrowid)


def update_action_status(action_id: int, status: str) -> None:
    if status not in ("Not started", "In progress", "Complete", "Blocked"):
        raise ValueError("Unknown action status.")
    with _connection() as connection:
        connection.execute("UPDATE action_items SET status=? WHERE id=?", (status, action_id))
