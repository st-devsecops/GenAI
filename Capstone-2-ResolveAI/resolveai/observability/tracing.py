"""Per-node execution traces (free, local alternative to hosted agent tracing).

Every graph node is wrapped by `TraceStore.wrap`: one row per node execution with timing,
outcome and a short summary of what it produced. LangSmith can be enabled on top for free
(set LANGSMITH_TRACING=true and LANGSMITH_API_KEY) - LangGraph reports to it automatically.
"""

from __future__ import annotations

import functools
import json
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path

from resolveai.observability import agent_counters as M

_SCHEMA = """CREATE TABLE IF NOT EXISTS traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT, thread_id TEXT, turn INTEGER, node TEXT, started_at TEXT,
    duration_ms INTEGER, status TEXT, summary TEXT)"""


class TraceStore:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(db_path), check_same_thread=False)
        self._db.execute(_SCHEMA)
        self._db.commit()
        self._lock = threading.Lock()

    def record(self, thread_id: str, turn: int, node: str, started: float, status: str, summary: dict) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO traces (thread_id, turn, node, started_at, duration_ms, status, summary) VALUES (?,?,?,?,?,?,?)",
                (
                    thread_id,
                    turn,
                    node,
                    datetime.fromtimestamp(started).isoformat(timespec="milliseconds"),
                    int((time.time() - started) * 1000),
                    status,
                    json.dumps(summary, default=str)[:2000],
                ),
            )
            self._db.commit()

    def for_thread(self, thread_id: str) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT turn, node, started_at, duration_ms, status, summary FROM traces WHERE thread_id = ? ORDER BY id",
                (thread_id,),
            ).fetchall()
        return [
            {"turn": r[0], "node": r[1], "started_at": r[2], "duration_ms": r[3], "status": r[4], "summary": json.loads(r[5])}
            for r in rows
        ]

    def wrap(self, name: str, fn):
        """Decorate a LangGraph node: record timing/outcome, never swallow the exception."""

        @functools.wraps(fn)
        def node(state: dict):
            started = time.time()
            perf = time.perf_counter()
            try:
                out = fn(state)
            except Exception as exc:
                # GraphInterrupt (human approval) is control flow, not a failure.
                status = "interrupted" if type(exc).__name__ == "GraphInterrupt" else "error"
                self.record(state.get("thread_id", "?"), state.get("turn", 0), name, started, status, {"error": str(exc)[:300]})
                raise
            finally:
                M.NODE_LATENCY.labels(name).observe(time.perf_counter() - perf)
            summary = {
                k: v for k, v in (out or {}).items() if k in {"intent", "route", "status", "agents_used", "offer", "verification"}
            }
            self.record(state.get("thread_id", "?"), state.get("turn", 0), name, started, "ok", summary)
            return out

        return node
