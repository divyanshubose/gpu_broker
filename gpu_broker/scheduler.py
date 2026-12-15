"""Scheduling *policy*: which job goes next, and onto which node.

This module is deliberately pure — no clock, no provider, no side effects. It
takes a snapshot of state and returns decisions. That keeps the interesting
judgement calls (fairness, packing, isolation) easy to read, reason about and
unit-test in isolation, and lets us swap policies for the replay comparison.

Policy summary (the "why" is in the README):

* **Isolation (hard rule).** A node only ever runs jobs from one team. This
  satisfies Security's "one team's data must never sit on a machine at the same
  time as another team's job". It costs some packing efficiency; we accept that
  because a data-mixing incident is far worse than a slightly higher bill.

* **Ordering.** Priority first (high > normal > low) because it is an explicit
  signal from the user. Within a priority tier:

  - ``fair``  — max-min fair across teams: the team currently holding the
    fewest GPUs goes next, then FIFO. This stops one heavy team (in the trace,
    ``vision`` submits over half of all jobs) from starving the small ones.
  - ``fifo``  — strict submission order. The baseline we compare against.

* **Fair drain at the node cap** (``fair`` only). See :func:`choose_drain_victim`:
  the heaviest team gives up a node by letting it empty — no job is killed.

* **Placement.** Best-fit onto an existing node of the same team, preferring a
  node that is already READY (the job starts now) over one still LAUNCHING (it
  waits). Best-fit = the fitting node with the *fewest* spare GPUs, which packs
  tightly and keeps larger free blocks available for larger jobs.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

from .config import Config
from .models import PRIORITY_RANK, Job, JobState, Node, NodeState, Priority


def is_spot_eligible(job: Job, config: Config) -> bool:
    """Only low-priority jobs may run on interruptible (spot) nodes.

    A reclaim kills the work in progress, so we never put high or normal
    priority work there. Low-priority work is the natural place to save ~65%.
    """
    return config.interruptible_enabled and job.priority == Priority.LOW


def job_can_use_node(job: Job, node: Node, jobs_by_id: Dict[str, Job], config: Config) -> bool:
    """Can ``job`` be placed (or reserved) on ``node`` right now?"""
    if not node.is_alive:
        return False
    if node.team != job.team:  # the isolation rule
        return False
    if node.draining_for is not None:  # being emptied to hand its slot to another team
        return False
    if node.interruptible and not is_spot_eligible(job, config):
        return False
    return node.gpus_free(jobs_by_id) >= job.gpus


def choose_node(
    job: Job,
    nodes: Iterable[Node],
    jobs_by_id: Dict[str, Job],
    config: Config,
) -> Optional[Node]:
    """Pick the best existing node for ``job``, or ``None`` if none fits.

    Preference order: READY before LAUNCHING (start now, not later), then
    best-fit (fewest spare GPUs), then node id for a stable tie-break.
    """
    fitting = [n for n in nodes if job_can_use_node(job, n, jobs_by_id, config)]
    if not fitting:
        return None
    fitting.sort(
        key=lambda n: (
            0 if n.state == NodeState.READY else 1,
            n.gpus_free(jobs_by_id),
            n.id,
        )
    )
    return fitting[0]


def _fifo_key(job: Job):
    return (PRIORITY_RANK[job.priority], job.submitted_at, job.id)


def pick_next_job(
    queued: List[Job],
    team_gpus_in_use: Dict[str, int],
    policy: str,
) -> Optional[Job]:
    """Choose the single next job to try to place.

    Called repeatedly inside one scheduling pass. For the ``fair`` policy we
    recompute after each placement because placing a job changes that team's
    usage — which is what makes it genuinely max-min fair rather than a static
    sort.
    """
    if not queued:
        return None
    if policy == "fifo":
        return min(queued, key=_fifo_key)
    if policy == "fair":
        return min(
            queued,
            key=lambda j: (
                PRIORITY_RANK[j.priority],
                team_gpus_in_use.get(j.team, 0),
                j.submitted_at,
                j.id,
            ),
        )
    raise ValueError(f"unknown fairness policy: {policy!r}")


def choose_drain_victim(
    waiting_team: str,
    needed_gpus: int,
    nodes: Iterable[Node],
    jobs_by_id: Dict[str, Job],
    team_gpus_in_use: Dict[str, int],
) -> Optional[Node]:
    """Fair-share at the node cap: which node should drain for ``waiting_team``?

    Isolation means a team can only use its own nodes, so once the 10-node cap
    is reached, fair *ordering* alone cannot help a small team — the big team
    just keeps refilling its own GPUs. So when ``waiting_team`` is blocked at
    the cap we pick one node from the team holding the most GPUs and stop
    placing new work on it. Its running jobs finish normally (nothing is
    killed); when it empties, its slot goes to the waiting team.

    We only drain a team that would *still* hold more than the waiting team
    after the hand-over, so two teams cannot ping-pong a node between them.
    Among that team's nodes we pick the one expected to empty soonest, judged by
    the estimates (the only thing the scheduler knows).
    """
    waiting_usage = team_gpus_in_use.get(waiting_team, 0) + needed_gpus
    donors = [
        (usage, team) for team, usage in team_gpus_in_use.items()
        if team != waiting_team and usage > waiting_usage
    ]
    if not donors:
        return None
    _, donor_team = max(donors)

    def expected_empty_at(node: Node) -> float:
        ends = []
        for jid in node.running_job_ids:
            j = jobs_by_id[jid]
            started = j.started_at if j.started_at is not None else 0.0
            ends.append(started + j.estimated_sec)
        return max(ends) if ends else 0.0

    candidates = [
        n for n in nodes
        if n.is_alive and n.team == donor_team and n.state == NodeState.READY
        and n.draining_for is None and not n.reserved_job_ids
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda n: (expected_empty_at(n), n.id))


def is_schedulable(job: Job) -> bool:
    """A job is a candidate for placement only while queued and not yet reserved."""
    return job.state == JobState.QUEUED and job.assigned_node_id is None
