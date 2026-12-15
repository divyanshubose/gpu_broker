"""The Broker: the service core that accepts jobs, places them, and manages nodes.

It owns the in-memory state (jobs, nodes, idempotency keys) and reacts to three
kinds of stimulus:

1. **API calls** — ``submit_job``, ``cancel_job``, ``complete_job``.
2. **Provider events** — a node became ready, a launch failed, a spot node was
   reclaimed (delivered as callbacks scheduled on the clock).
3. **Timers** — a job's simulated completion, a node's idle timeout, a retry
   after a capacity failure.

Every stimulus ends with a scheduling pass (:meth:`_schedule`) that tries to
place as many queued jobs as possible. Policy decisions are delegated to the
pure functions in :mod:`gpu_broker.scheduler`; this class only *applies* them.

Design notes worth knowing before reading the code:

* **Reservations prevent launch storms.** When we launch a node for a job we
  *reserve* the job onto it. Later queued jobs of the same team can reserve the
  remaining capacity of that LAUNCHING node too, so ten 1-GPU jobs from one team
  don't trigger ten launches if a single node can hold them.
* **The reaper is per-node and event-driven**, not a polling loop: when a node
  goes empty we schedule a check for ``idle_since + N``. No infinite timer means
  replay can simply drain the clock and stop.
* **At the 10-node cap we evict an idle node** (of any team) to make room rather
  than leave a team waiting behind another team's empty machine.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional

from .clock import EventHandle, SimClock
from .config import (
    MAX_GPUS_PER_JOB,
    SECONDS_PER_MINUTE,
    VALID_GPU_SIZES,
    Config,
    smallest_node_type_for,
)
from .models import Job, JobState, Node, NodeState, Priority
from .provider import CapacityUnavailable, FakeProvider
from .scheduler import choose_node, is_schedulable, is_spot_eligible, pick_next_job


class JobNotFound(KeyError):
    pass


class InvalidTransition(Exception):
    """The requested lifecycle change is not allowed from the job's current state."""


class Broker:
    def __init__(
        self,
        config: Optional[Config] = None,
        clock: Optional[SimClock] = None,
        provider: Optional[FakeProvider] = None,
    ) -> None:
        self.config = config or Config()
        self.clock = clock or SimClock()
        self.provider = provider or FakeProvider(self.clock, self.config)
        # Route provider events back into the broker.
        self.provider.on_ready = self._on_node_ready
        self.provider.on_launch_failed = self._on_launch_failed
        self.provider.on_reclaim = self._on_reclaim

        self.jobs: Dict[str, Job] = {}
        self.nodes: Dict[str, Node] = {}
        self._by_client_key: Dict[str, str] = {}
        self._job_counter = 0

        self._idle_timers: Dict[str, EventHandle] = {}
        self._retry_handle: Optional[EventHandle] = None
        self._in_schedule = False

        # Operational counters (exposed as metrics later).
        self.stats: Counter = Counter()

    # ==================================================================
    # Public API
    # ==================================================================
    def submit_job(
        self,
        team: str,
        gpus: int,
        estimated_minutes: float,
        priority: str | Priority = Priority.NORMAL,
        client_key: Optional[str] = None,
        *,
        sim_duration_sec: Optional[float] = None,
        sim_outcome: Optional[JobState] = None,
    ) -> Job:
        """Accept a job. Idempotent on ``client_key``.

        Submitting the same ``client_key`` twice returns the original job rather
        than creating a second one — so a client that retries after a timeout
        cannot double-book GPUs.
        """
        if client_key is not None and client_key in self._by_client_key:
            self.stats["submit_deduplicated"] += 1
            return self.jobs[self._by_client_key[client_key]]

        team = (team or "").strip()
        if not team:
            raise ValueError("team is required")
        if gpus not in VALID_GPU_SIZES:
            raise ValueError(
                f"gpus must be one of {VALID_GPU_SIZES} (max {MAX_GPUS_PER_JOB}); got {gpus}"
            )
        if estimated_minutes is None or estimated_minutes <= 0:
            raise ValueError("estimated_minutes must be > 0")
        priority = Priority(priority)

        self._job_counter += 1
        job = Job(
            id=f"job-{self._job_counter:05d}",
            team=team,
            gpus=gpus,
            estimated_sec=float(estimated_minutes) * SECONDS_PER_MINUTE,
            priority=priority,
            client_key=client_key,
            submitted_at=self.clock.now,
            sim_duration_sec=sim_duration_sec,
            sim_outcome=sim_outcome,
        )
        self.jobs[job.id] = job
        if client_key is not None:
            self._by_client_key[client_key] = job.id
        self.stats["jobs_submitted"] += 1

        self._schedule()
        return job

    def get_job(self, job_id: str) -> Job:
        try:
            return self.jobs[job_id]
        except KeyError:
            raise JobNotFound(job_id) from None

    def cancel_job(self, job_id: str) -> Job:
        """Cancel a queued or running job. Cancelling a finished job is an error."""
        job = self.get_job(job_id)
        if job.is_terminal:
            raise InvalidTransition(f"{job_id} is already {job.state.value}")

        if job.state == JobState.QUEUED:
            self._release_reservation(job)
        elif job.state == JobState.RUNNING:
            self._release_running(job)

        job.state = JobState.CANCELLED
        job.finished_at = self.clock.now
        job.outcome = "cancelled by user"
        self.stats["jobs_cancelled"] += 1
        self._schedule()
        return job

    def complete_job(self, job_id: str, outcome: JobState = JobState.SUCCEEDED) -> Job:
        """Mark a running job finished (succeeded or failed).

        In the live service the workload calls this; in simulation the clock
        calls it when the job's planned duration elapses.
        """
        if outcome not in (JobState.SUCCEEDED, JobState.FAILED):
            raise ValueError("outcome must be succeeded or failed")
        job = self.get_job(job_id)
        if job.state != JobState.RUNNING:
            raise InvalidTransition(f"{job_id} is {job.state.value}, not running")

        self._release_running(job)
        job.state = outcome
        job.finished_at = self.clock.now
        self.stats[f"jobs_{outcome.value}"] += 1
        self._schedule()
        return job

    # -- read-only views --------------------------------------------------
    def queued_jobs(self) -> List[Job]:
        return [j for j in self.jobs.values() if j.state == JobState.QUEUED]

    def alive_nodes(self) -> List[Node]:
        return [n for n in self.nodes.values() if n.is_alive]

    # ==================================================================
    # Scheduling
    # ==================================================================
    def _schedule(self) -> None:
        """Place as many queued jobs as current capacity allows."""
        if self._in_schedule:  # a callback re-entered; the outer pass will finish
            return
        self._in_schedule = True
        try:
            self._schedule_pass()
        finally:
            self._in_schedule = False

    def _schedule_pass(self) -> None:
        usage = self._team_gpus_in_use()
        blocked: set = set()          # jobs we could not place this pass
        launches_allowed = True       # flips off after a capacity failure

        while True:
            candidates = [
                j for j in self.jobs.values() if is_schedulable(j) and j.id not in blocked
            ]
            job = pick_next_job(candidates, usage, self.config.fairness_policy)
            if job is None:
                return

            node = choose_node(job, self.nodes.values(), self.jobs, self.config)
            if node is None and launches_allowed:
                node, launches_allowed = self._try_launch_for(job)

            if node is None:
                blocked.add(job.id)
                continue

            self._assign(job, node)
            usage[job.team] = usage.get(job.team, 0) + job.gpus

    def _try_launch_for(self, job: Job):
        """Launch a node sized for ``job``. Returns ``(node_or_None, launches_allowed)``."""
        if len(self.alive_nodes()) >= self.config.max_nodes:
            if not self._evict_one_idle_node():
                self.stats["blocked_at_node_cap"] += 1
                return None, True

        node_type = smallest_node_type_for(job.gpus)
        interruptible = is_spot_eligible(job, self.config)
        try:
            node_id = self.provider.launch_node(node_type.name, interruptible=interruptible)
        except CapacityUnavailable:
            # Keep working: the job stays queued and we retry shortly. Stop
            # launching for the rest of this pass — failures come in bursts, so
            # hammering the provider right now would just fail again.
            self.stats["capacity_unavailable"] += 1
            self._arm_retry()
            return None, False

        node = Node(
            id=node_id,
            node_type=node_type.name,
            team=job.team,
            gpus_total=node_type.gpus,
            interruptible=interruptible,
            state=NodeState.LAUNCHING,
            launched_at=self.clock.now,
        )
        self.nodes[node_id] = node
        self.stats["nodes_launched"] += 1
        return node, True

    def _assign(self, job: Job, node: Node) -> None:
        """Start the job now if the node is ready, otherwise reserve it there."""
        if node.state == NodeState.READY:
            self._start(job, node)
        else:
            job.assigned_node_id = node.id
            node.reserved_job_ids.add(job.id)

    def _start(self, job: Job, node: Node) -> None:
        job.state = JobState.RUNNING
        job.started_at = self.clock.now
        job.node_id = node.id
        job.assigned_node_id = None
        node.reserved_job_ids.discard(job.id)
        node.running_job_ids.add(job.id)
        self._mark_busy(node)

        # Schedule the job's end. Simulated jobs use their planned duration and
        # outcome; anything else is assumed to finish at its estimate.
        duration = job.sim_duration_sec if job.sim_duration_sec is not None else job.estimated_sec
        outcome = job.sim_outcome or JobState.SUCCEEDED
        job_id = job.id

        def _finish() -> None:
            j = self.jobs.get(job_id)
            if j is None or j.state != JobState.RUNNING:
                return
            if outcome == JobState.CANCELLED:
                self.cancel_job(job_id)
            else:
                self.complete_job(job_id, outcome)

        job._completion_handle = self.clock.after(duration, _finish)

    def _team_gpus_in_use(self) -> Dict[str, int]:
        usage: Dict[str, int] = {}
        for node in self.alive_nodes():
            used = node.gpus_used(self.jobs)
            if used:
                usage[node.team] = usage.get(node.team, 0) + used
        return usage

    def _arm_retry(self) -> None:
        if self._retry_handle is not None:
            return

        def _retry() -> None:
            self._retry_handle = None
            self._schedule()

        self._retry_handle = self.clock.after(self.config.capacity_retry_sec, _retry)

    # ==================================================================
    # Releasing capacity
    # ==================================================================
    def _release_reservation(self, job: Job) -> None:
        if job.assigned_node_id is None:
            return
        node = self.nodes.get(job.assigned_node_id)
        job.assigned_node_id = None
        if node is not None:
            node.reserved_job_ids.discard(job.id)
            if node.state == NodeState.READY:
                self._maybe_mark_idle(node)

    def _release_running(self, job: Job) -> None:
        self.clock.cancel(job._completion_handle)
        job._completion_handle = None
        node = self.nodes.get(job.node_id) if job.node_id else None
        if node is not None:
            node.running_job_ids.discard(job.id)
            self._maybe_mark_idle(node)

    # ==================================================================
    # Provider events
    # ==================================================================
    def _on_node_ready(self, node_id: str) -> None:
        node = self.nodes.get(node_id)
        if node is None or node.state != NodeState.LAUNCHING:
            return
        node.state = NodeState.READY
        node.became_ready_at = self.clock.now
        for job_id in sorted(node.reserved_job_ids):
            self._start(self.jobs[job_id], node)
        self._maybe_mark_idle(node)  # e.g. its reserved jobs were cancelled meanwhile
        self._schedule()

    def _on_launch_failed(self, node_id: str) -> None:
        """A launch never came up. Put its reserved jobs back in the queue."""
        node = self.nodes.get(node_id)
        if node is None:
            return
        node.state = NodeState.FAILED
        node.terminated_at = self.clock.now
        for job_id in list(node.reserved_job_ids):
            self.jobs[job_id].assigned_node_id = None
        node.reserved_job_ids.clear()
        self.stats["launch_failed"] += 1
        self._schedule()

    def _on_reclaim(self, node_id: str) -> None:
        """A spot node was taken back. Its running jobs restart from the queue."""
        node = self.nodes.get(node_id)
        if node is None or not node.is_alive:
            return
        for job_id in list(node.running_job_ids):
            job = self.jobs[job_id]
            self.clock.cancel(job._completion_handle)
            job._completion_handle = None
            job.state = JobState.QUEUED
            job.node_id = None
            job.started_at = None  # its wait now runs until it restarts
            job.outcome = "requeued after spot reclaim"
            self.stats["jobs_requeued_reclaim"] += 1
        for job_id in list(node.reserved_job_ids):
            self.jobs[job_id].assigned_node_id = None
        node.running_job_ids.clear()
        node.reserved_job_ids.clear()
        node.state = NodeState.TERMINATED
        node.terminated_at = self.clock.now
        self._cancel_idle_timer(node_id)
        self.stats["nodes_reclaimed"] += 1
        self._schedule()

    # ==================================================================
    # Idle reaper
    # ==================================================================
    def _mark_busy(self, node: Node) -> None:
        node.idle_since = None
        self._cancel_idle_timer(node.id)

    def _maybe_mark_idle(self, node: Node) -> None:
        """If a ready node has nothing running or reserved, start its idle timer."""
        if node.state != NodeState.READY:
            return
        if node.running_job_ids or node.reserved_job_ids:
            return
        if node.idle_since is not None:
            return  # timer already running
        node.idle_since = self.clock.now
        idle_since = node.idle_since
        node_id = node.id

        def _reap() -> None:
            self._idle_timers.pop(node_id, None)
            n = self.nodes.get(node_id)
            # Only reap if it has stayed idle the whole time.
            if n is not None and n.state == NodeState.READY and n.idle_since == idle_since:
                self._terminate(n, reason="idle")

        self._idle_timers[node_id] = self.clock.after(self.config.idle_reaper_sec, _reap)

    def _cancel_idle_timer(self, node_id: str) -> None:
        self.clock.cancel(self._idle_timers.pop(node_id, None))

    def _evict_one_idle_node(self) -> bool:
        """At the node cap, free a slot by terminating the longest-idle node."""
        idle = [
            n for n in self.nodes.values()
            if n.state == NodeState.READY and n.idle_since is not None
        ]
        if not idle:
            return False
        victim = min(idle, key=lambda n: (n.idle_since, n.id))
        self._terminate(victim, reason="evicted at node cap")
        return True

    def _terminate(self, node: Node, reason: str) -> None:
        self.provider.terminate_node(node.id)
        node.state = NodeState.TERMINATED
        node.terminated_at = self.clock.now
        self._cancel_idle_timer(node.id)
        self.stats[f"nodes_terminated_{reason.split()[0]}"] += 1
