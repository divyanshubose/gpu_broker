"""Durable state for restart safety (requirement 7).

What must survive a restart: every job (including finished ones — they are the
cost history), every node (alive ones are *still billing* at the provider), the
fake provider's own records, idempotency keys, and the virtual clock's "now".

Design choices:

* **SQLite, standard library only.** One file, no server to run, nothing to
  install. It fits a single-instance service (see the runbook for why this
  service runs as exactly one replica, and what would change to scale it).
* **Rows hold JSON documents** keyed by id. The schema is three tiny tables, so
  adding a field to a dataclass never needs a migration; unknown fields in old
  rows are ignored and missing ones take their defaults.
* **Each save is one transaction** (WAL mode). A crash mid-save leaves the
  previous consistent snapshot, never half of one.
* **We persist facts, not timers.** Callbacks cannot be serialised, so the
  broker stores the timestamps a timer was derived from (``expected_end_at``,
  ``idle_since``, a node's scheduled ready time) and re-arms timers on load.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import fields
from typing import Any, Dict, Iterable, Optional

from .models import Job, JobState, Node, NodeState, Priority

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs  (id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS nodes (id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS kv    (key TEXT PRIMARY KEY, data TEXT NOT NULL);
"""


# --------------------------------------------------------------------------
# Serialisation of the dataclasses
# --------------------------------------------------------------------------
def job_to_record(job: Job) -> Dict[str, Any]:
    rec = {f.name: getattr(job, f.name) for f in fields(job) if not f.name.startswith("_")}
    rec["priority"] = job.priority.value
    rec["state"] = job.state.value
    rec["sim_outcome"] = job.sim_outcome.value if job.sim_outcome else None
    return rec


def job_from_record(rec: Dict[str, Any]) -> Job:
    known = {f.name for f in fields(Job) if not f.name.startswith("_")}
    data = {k: v for k, v in rec.items() if k in known}
    data["priority"] = Priority(data["priority"])
    data["state"] = JobState(data["state"])
    if data.get("sim_outcome"):
        data["sim_outcome"] = JobState(data["sim_outcome"])
    return Job(**data)


def node_to_record(node: Node) -> Dict[str, Any]:
    rec = {f.name: getattr(node, f.name) for f in fields(node)}
    rec["state"] = node.state.value
    rec["running_job_ids"] = sorted(node.running_job_ids)
    rec["reserved_job_ids"] = sorted(node.reserved_job_ids)
    return rec


def node_from_record(rec: Dict[str, Any]) -> Node:
    known = {f.name for f in fields(Node)}
    data = {k: v for k, v in rec.items() if k in known}
    data["state"] = NodeState(data["state"])
    data["running_job_ids"] = set(data.get("running_job_ids", []))
    data["reserved_job_ids"] = set(data.get("reserved_job_ids", []))
    return Node(**data)


# --------------------------------------------------------------------------
# Stores
# --------------------------------------------------------------------------
class SqliteStore:
    """Persists broker state to a single SQLite file."""

    def __init__(self, path: str) -> None:
        self.path = path
        # The broker serialises access with its own lock; check_same_thread is
        # off so the API's ticker thread and request threads can share this.
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._lock = threading.Lock()
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(SCHEMA)

    def save(
        self,
        jobs: Iterable[Job],
        nodes: Iterable[Node],
        kv: Dict[str, Any],
    ) -> None:
        """Upsert the given jobs/nodes and key-values in one transaction."""
        job_rows = [(j.id, json.dumps(job_to_record(j))) for j in jobs]
        node_rows = [(n.id, json.dumps(node_to_record(n))) for n in nodes]
        kv_rows = [(k, json.dumps(v)) for k, v in kv.items()]
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN")
            try:
                cur.executemany("INSERT OR REPLACE INTO jobs VALUES (?, ?)", job_rows)
                cur.executemany("INSERT OR REPLACE INTO nodes VALUES (?, ?)", node_rows)
                cur.executemany("INSERT OR REPLACE INTO kv VALUES (?, ?)", kv_rows)
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def load(self) -> Optional[Dict[str, Any]]:
        """Return the saved state, or ``None`` if this is a fresh database."""
        with self._lock:
            kv = {k: json.loads(v) for k, v in self._conn.execute("SELECT key, data FROM kv")}
            if "clock_now" not in kv:
                return None
            jobs = [job_from_record(json.loads(d)) for (d,) in self._conn.execute("SELECT data FROM jobs")]
            nodes = [node_from_record(json.loads(d)) for (d,) in self._conn.execute("SELECT data FROM nodes")]
        return {"kv": kv, "jobs": jobs, "nodes": nodes}

    def ping(self) -> bool:
        """Cheap liveness check for the readiness probe."""
        with self._lock:
            self._conn.execute("SELECT 1").fetchone()
        return True

    def close(self) -> None:
        with self._lock:
            self._conn.close()
