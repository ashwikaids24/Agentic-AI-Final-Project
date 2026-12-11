"""
SQLite Database Manager for Campus Policy Helpdesk.
Stores queries, feedback, review history, document metadata, and agent activity logs.
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from config import SQLITE_DB_PATH


class DatabaseManager:
    """Thread-safe SQLite manager for queries, reviews, feedback, and documents."""

    def __init__(self, db_path: Path = SQLITE_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self):
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    num_pages INTEGER DEFAULT 0,
                    num_chunks INTEGER DEFAULT 0,
                    doc_date TEXT DEFAULT '',
                    uploaded_at TEXT NOT NULL,
                    status TEXT DEFAULT 'INDEXED'
                );

                CREATE TABLE IF NOT EXISTS queries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    category TEXT DEFAULT 'Other',
                    keywords_json TEXT DEFAULT '[]',
                    entities_json TEXT DEFAULT '[]',
                    intent TEXT DEFAULT '',
                    original_answer TEXT DEFAULT '',
                    final_answer TEXT DEFAULT '',
                    citations_json TEXT DEFAULT '[]',
                    evidence_json TEXT DEFAULT '[]',
                    verification_status TEXT DEFAULT 'NEEDS HUMAN REVIEW',
                    verification_reason TEXT DEFAULT '',
                    conflicts_json TEXT DEFAULT '[]',
                    unsupported_claims_json TEXT DEFAULT '[]',
                    needs_human_review INTEGER DEFAULT 0,
                    reviewer_comments TEXT DEFAULT '',
                    reviewed_at TEXT DEFAULT '',
                    student_feedback TEXT DEFAULT '',
                    agent_trace_json TEXT DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS review_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id INTEGER NOT NULL,
                    original_response TEXT NOT NULL,
                    corrected_response TEXT NOT NULL,
                    reviewer_comments TEXT DEFAULT '',
                    action TEXT NOT NULL,
                    final_status TEXT NOT NULL,
                    reviewed_at TEXT NOT NULL,
                    FOREIGN KEY (query_id) REFERENCES queries(id)
                );

                CREATE TABLE IF NOT EXISTS agent_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id INTEGER,
                    agent_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    summary TEXT DEFAULT '',
                    duration_ms REAL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )

    # ── Document Operations ──────────────────────────────────────────────────
    def upsert_document(
        self,
        doc_id: str,
        filename: str,
        file_path: str,
        num_pages: int,
        num_chunks: int,
        doc_date: str = "",
        status: str = "INDEXED",
    ):
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (doc_id, filename, file_path, num_pages, num_chunks, doc_date, uploaded_at, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    filename=excluded.filename,
                    file_path=excluded.file_path,
                    num_pages=excluded.num_pages,
                    num_chunks=excluded.num_chunks,
                    doc_date=excluded.doc_date,
                    uploaded_at=excluded.uploaded_at,
                    status=excluded.status
                """,
                (doc_id, filename, file_path, num_pages, num_chunks, doc_date, now, status),
            )

    def list_documents(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY uploaded_at DESC").fetchall()
            return [dict(r) for r in rows]

    def delete_document(self, doc_id: str):
        with self._connect() as conn:
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))

    # ── Query Operations ─────────────────────────────────────────────────────
    def save_query(self, state: Dict[str, Any]) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        status = state.get("verification_status", "NEEDS HUMAN REVIEW")
        needs_review = 1 if status in ("NEEDS HUMAN REVIEW", "REJECTED") else 0
        answer = state.get("draft_answer", "")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO queries (
                    question, category, keywords_json, entities_json, intent,
                    original_answer, final_answer, citations_json, evidence_json,
                    verification_status, verification_reason, conflicts_json,
                    unsupported_claims_json, needs_human_review, agent_trace_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    state.get("question", ""),
                    state.get("category", "Other"),
                    json.dumps(state.get("keywords", [])),
                    json.dumps(state.get("entities", [])),
                    state.get("intent", ""),
                    answer,
                    answer,
                    json.dumps(state.get("citations", [])),
                    json.dumps(state.get("retrieved_evidence", [])),
                    status,
                    state.get("verification_reason", ""),
                    json.dumps(state.get("conflicts", [])),
                    json.dumps(state.get("unsupported_claims", [])),
                    needs_review,
                    json.dumps(state.get("agent_trace", [])),
                    now,
                ),
            )
            query_id = cur.lastrowid

            for trace in state.get("agent_trace", []):
                conn.execute(
                    """
                    INSERT INTO agent_logs (query_id, agent_name, status, summary, duration_ms, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        query_id,
                        trace.get("agent", "Unknown"),
                        trace.get("status", "DONE"),
                        trace.get("summary", ""),
                        float(trace.get("duration_ms", 0)),
                        now,
                    ),
                )
            return query_id

    def _hydrate_query(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        for field, key in [
            ("keywords_json", "keywords"),
            ("entities_json", "entities"),
            ("citations_json", "citations"),
            ("evidence_json", "evidence"),
            ("conflicts_json", "conflicts"),
            ("unsupported_claims_json", "unsupported_claims"),
            ("agent_trace_json", "agent_trace"),
        ]:
            try:
                d[key] = json.loads(d.get(field) or "[]")
            except json.JSONDecodeError:
                d[key] = []
        return d

    def get_queries(self, limit: int = 100, status_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if status_filter:
                rows = conn.execute(
                    "SELECT * FROM queries WHERE verification_status = ? ORDER BY id DESC LIMIT ?",
                    (status_filter, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM queries ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            return [self._hydrate_query(r) for r in rows]

    def get_pending_reviews(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM queries
                WHERE needs_human_review = 1
                ORDER BY id DESC
                """
            ).fetchall()
            return [self._hydrate_query(r) for r in rows]

    def submit_human_review(
        self,
        query_id: int,
        action: str,
        corrected_response: str,
        reviewer_comments: str,
    ) -> str:
        """
        Apply human review decision and log to review_history.
        action: 'APPROVE' | 'EDIT_AND_APPROVE' | 'REJECT' | 'ESCALATE'
        """
        status_map = {
            "APPROVE": "APPROVED",
            "EDIT_AND_APPROVE": "APPROVED",
            "REJECT": "REJECTED",
            "ESCALATE": "ESCALATED",
        }
        if action not in status_map:
            raise ValueError(f"Unsupported review action: {action}")
        if action == "EDIT_AND_APPROVE" and not corrected_response.strip():
            raise ValueError("A corrected answer is required to approve an edited response.")
        final_status = status_map[action]
        needs_review = 0 if final_status in ("APPROVED", "ESCALATED", "REJECTED") else 1
        now = datetime.now().isoformat(timespec="seconds")

        with self._connect() as conn:
            row = conn.execute("SELECT original_answer FROM queries WHERE id = ?", (query_id,)).fetchone()
            if row is None:
                raise ValueError(f"Query #{query_id} was not found.")
            original_response = row["original_answer"]

            conn.execute(
                """
                UPDATE queries
                SET final_answer = ?,
                    verification_status = ?,
                    reviewer_comments = ?,
                    needs_human_review = ?,
                    reviewed_at = ?
                WHERE id = ?
                """,
                (corrected_response, final_status, reviewer_comments, needs_review, now, query_id),
            )

            conn.execute(
                """
                INSERT INTO review_history (
                    query_id, original_response, corrected_response,
                    reviewer_comments, action, final_status, reviewed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    query_id,
                    original_response,
                    corrected_response,
                    reviewer_comments,
                    action,
                    final_status,
                    now,
                ),
            )
        return final_status

    def get_review_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT rh.*, q.question, q.category
                FROM review_history rh
                LEFT JOIN queries q ON rh.query_id = q.id
                ORDER BY rh.id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_feedback(self, query_id: int, feedback: str):
        with self._connect() as conn:
            conn.execute(
                "UPDATE queries SET student_feedback = ? WHERE id = ?",
                (feedback, query_id),
            )

    def get_agent_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM agent_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    # ── Analytics Queries ────────────────────────────────────────────────────
    def get_analytics(self) -> Dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM queries").fetchone()[0]
            cat_rows = conn.execute(
                "SELECT category, COUNT(*) as cnt FROM queries GROUP BY category ORDER BY cnt DESC"
            ).fetchall()
            status_rows = conn.execute(
                "SELECT verification_status, COUNT(*) as cnt FROM queries GROUP BY verification_status"
            ).fetchall()
            faq_rows = conn.execute(
                "SELECT question, category, COUNT(*) as cnt FROM queries GROUP BY LOWER(TRIM(question)) ORDER BY cnt DESC LIMIT 10"
            ).fetchall()
            agent_rows = conn.execute(
                """
                SELECT agent_name,
                       COUNT(*) as runs,
                       ROUND(AVG(duration_ms), 1) as avg_ms,
                       SUM(CASE WHEN status='FLAGGED' OR status='WARN' THEN 1 ELSE 0 END) as flagged_count
                FROM agent_logs
                GROUP BY agent_name
                """
            ).fetchall()
            feedback_rows = conn.execute(
                "SELECT student_feedback, COUNT(*) as cnt FROM queries WHERE student_feedback != '' GROUP BY student_feedback"
            ).fetchall()

        return {
            "total_queries": total,
            "category_distribution": [dict(r) for r in cat_rows],
            "status_distribution": [dict(r) for r in status_rows],
            "top_faqs": [dict(r) for r in faq_rows],
            "agent_stats": [dict(r) for r in agent_rows],
            "feedback_distribution": [dict(r) for r in feedback_rows],
        }
