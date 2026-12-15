"""Core data types: jobs, nodes, and their state machines.

These are plain dataclasses holding simulation state. Timestamps are all virtual
seconds (see :mod:`gpu_broker.clock`) or ``None`` when the event has not happened
yet. Keeping the state on the objects (rather than in a side event queue) is what
makes restart-safety easy later: persist these fields and the schedule can be
rebuilt from them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Set

from .clock import EventHandle


class Priority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


# Lower rank == scheduled earlier. Used to order the queue.
PRIORITY_RANK = {Priority.HIGH: 0, Priority.NORMAL: 1, Priority.LOW: 2}


class JobState(str, Enum):
    QUEUED = "queued"        # accepted, waiting for a GPU slot
    RUNNING = "running"      # placed on a ready node, occupying GPUs
    SUCCEEDED = "succeeded"  # finished cleanly
    FAILED = "failed"        # finished with an error
    CANCELLED = "cancelled"  # cancelled by a user (while queued or running)


TERMINAL_JOB_STATES = {JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED}


class NodeState(str, Enum):
    LAUNCHING = "launching"    # asked for, not yet ready (but already billing!)
    READY = "ready"            # usable; jobs can run on it
    TERMINATED = "terminated"  # given back to the provider; billing stopped
    FAILED = "failed"          # launch never completed (timed out)


ALIVE_NODE_STATES = {NodeState.LAUNCHING, NodeState.READY}


@dataclass
class Job:
    id: str
    team: str
    gpus: int
    estimated_sec: float
    priority: Priority
    client_key: Optional[str] = None

    state: JobState = JobState.QUEUED
    submitted_at: float = 0.0
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    node_id: Optional[str] = None            # node it runs (or is assigned to run) on
    assigned_node_id: Optional[str] = None   # a LAUNCHING node reserved for this job
    outcome: Optional[str] = None            # human-readable final note
    # When the clock will end the running job. Stored (not just scheduled) so the
    # completion timer can be re-armed after a restart.
    expected_end_at: Optional[float] = None

    # --- simulation-only hooks (ignored by the live API) ---
    # The simulator/replay sets a planned duration + outcome so the clock can end
    # the job deterministically. Live jobs instead complete via an API call.
    sim_duration_sec: Optional[float] = None
    sim_outcome: Optional[JobState] = None
    # Clock handle for the scheduled completion, so cancelling can revoke it.
    _completion_handle: Optional[EventHandle] = field(default=None, repr=False)

    @property
    def is_terminal(self) -> bool:
        return self.state in TERMINAL_JOB_STATES

    @property
    def wait_sec(self) -> Optional[float]:
        """Time from submission to start, or ``None`` if it never started."""
        if self.started_at is None:
            return None
        return self.started_at - self.submitted_at

    def to_public(self) -> dict:
        """JSON-friendly view for the HTTP API (no private/sim fields)."""
        return {
            "id": self.id,
            "team": self.team,
            "gpus": self.gpus,
            "estimated_minutes": round(self.estimated_sec / 60.0, 3),
            "priority": self.priority.value,
            "state": self.state.value,
            "submitted_at": self.submitted_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "node_id": self.node_id,
            "outcome": self.outcome,
            "wait_seconds": self.wait_sec,
        }


@dataclass
class Node:
    """A broker-side view of a rented machine.

    The *provider* owns the authoritative lifecycle + billing for a node id (it
    mimics the real cloud API, which only hands you an id). This object holds the
    *scheduling* facts the broker needs: which team owns it and which jobs occupy
    it. The split mirrors reality and keeps the security rule — never mix teams on
    a machine — a pure broker policy.
    """

    id: str
    node_type: str
    team: str                       # a node belongs to exactly one team (isolation)
    gpus_total: int
    interruptible: bool = False

    state: NodeState = NodeState.LAUNCHING
    launched_at: float = 0.0
    became_ready_at: Optional[float] = None
    terminated_at: Optional[float] = None

    running_job_ids: Set[str] = field(default_factory=set)
    # Queued jobs reserved to start here the moment it is ready. Reserving avoids
    # launching a second node for work the first node will be able to hold.
    reserved_job_ids: Set[str] = field(default_factory=set)
    idle_since: Optional[float] = None  # when it last went empty (for the reaper)
    # Set when the fairness policy asks this node to drain so another team can
    # have its slot: no new jobs are placed here, running ones finish normally.
    draining_for: Optional[str] = None

    def gpus_used(self, jobs_by_id) -> int:
        running = sum(jobs_by_id[j].gpus for j in self.running_job_ids)
        reserved = sum(jobs_by_id[j].gpus for j in self.reserved_job_ids)
        return running + reserved

    def gpus_free(self, jobs_by_id) -> int:
        return self.gpus_total - self.gpus_used(jobs_by_id)

    @property
    def is_alive(self) -> bool:
        return self.state in ALIVE_NODE_STATES

    def to_public(self) -> dict:
        return {
            "id": self.id,
            "type": self.node_type,
            "team": self.team,
            "gpus_total": self.gpus_total,
            "interruptible": self.interruptible,
            "state": self.state.value,
            "launched_at": self.launched_at,
            "became_ready_at": self.became_ready_at,
            "terminated_at": self.terminated_at,
            "running_jobs": sorted(self.running_job_ids),
            "reserved_jobs": sorted(self.reserved_job_ids),
            "idle_since": self.idle_since,
            "draining_for": self.draining_for,
        }
