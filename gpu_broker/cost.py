"""Cost report: GPU-hours and dollars per team for a time window (requirement 6).

Attribution policy
------------------
Every dollar billed in the window lands on exactly one team. Because of the
isolation rule each node belongs to one team for its whole life, so its whole
bill — busy or idle — has an unambiguous owner: the team that caused it to
exist. That answers Finance's "who is accountable for the idle third?" directly,
and it gives each team a lever (fewer, better-sized, better-estimated jobs).

But "accountable" is not the same as "at fault", so each team's bill is split by
*cause*, letting Finance and the platform team see what is fixable by whom:

* ``busy``     — GPUs a job was actually running on. Pay for what you use.
* ``startup``  — the node was launching (4–8 min, billed by the provider).
                 Cause: the provider; lever: keeping warm nodes, which costs idle.
* ``idle``     — the node was up but GPUs were unused: spare GPUs next to a
                 small job, and the reaper's tail after the last job ended.
                 Cause: packing + the reaper setting (a platform knob).
* ``minimum``  — the provider's 10-minute minimum on short-lived nodes.
* ``failed_launch`` — launches that never became ready (still billed).

Alternatives we rejected: spreading idle across all teams pro rata (hides who
causes it, and the small teams end up subsidising the bursty one), or charging
idle to the platform team (true for the reaper tail, but then no team has any
reason to care about over-asking).

Window semantics: billed seconds are clipped to ``[start, end)``. A node's
minimum-billing top-up is a lump that falls in the window containing the
moment the node stopped billing (or "now" for a live node). GPU-hours follow the
brief's definition: GPUs requested × hours run, also clipped to the window.
"""

from __future__ import annotations

from typing import Dict, Optional

from .config import NODE_TYPES, SECONDS_PER_HOUR
from .models import NodeState

CAUSES = ("busy", "startup", "idle", "minimum", "failed_launch")


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def cost_report(broker, start: Optional[float] = None, end: Optional[float] = None) -> dict:
    """Build the per-team cost report for ``[start, end)`` (defaults: all time → now)."""
    now = broker.clock.now
    start = float("-inf") if start is None else start
    end = now if end is None else min(end, now)
    cfg = broker.config

    teams: Dict[str, dict] = {}

    def team_row(team: str) -> dict:
        if team not in teams:
            teams[team] = {
                "team": team,
                "gpu_hours": 0.0,
                "jobs_run": 0,
                "cost": {c: 0.0 for c in CAUSES},
            }
        return teams[team]

    # --- usage: GPU-seconds each job spent running, clipped to the window ---
    busy_gpu_sec_by_node: Dict[str, float] = {}
    for job in broker.jobs.values():
        if job.started_at is None or job.node_id is None:
            continue
        job_end = job.finished_at if job.finished_at is not None else now
        secs = _overlap(job.started_at, job_end, start, end)
        if secs <= 0:
            continue
        row = team_row(job.team)
        row["gpu_hours"] += job.gpus * secs / SECONDS_PER_HOUR
        row["jobs_run"] += 1
        busy_gpu_sec_by_node[job.node_id] = busy_gpu_sec_by_node.get(job.node_id, 0.0) + job.gpus * secs

    # --- billing: each node's bill in the window, split by cause ---
    for node in broker.nodes.values():
        rate = NODE_TYPES[node.node_type].price_per_sec  # $/sec for the whole node
        if node.interruptible:
            rate *= cfg.interruptible_discount
        per_gpu = rate / node.gpus_total
        billed_until = node.terminated_at if node.terminated_at is not None else now
        row = team_row(node.team)
        cost = row["cost"]

        if node.state == NodeState.FAILED or node.became_ready_at is None:
            # Never came up: its whole life was paying for nothing.
            secs = _overlap(node.launched_at, billed_until, start, end)
            bucket = "failed_launch" if node.state == NodeState.FAILED else "startup"
            cost[bucket] += secs * rate
        else:
            cost["startup"] += _overlap(node.launched_at, node.became_ready_at, start, end) * rate
            up_secs = _overlap(node.became_ready_at, billed_until, start, end)
            busy = busy_gpu_sec_by_node.get(node.id, 0.0) * per_gpu
            cost["busy"] += busy
            cost["idle"] += max(0.0, up_secs * rate - busy)

        # The provider's 10-minute minimum, as a lump when billing stopped.
        lived = billed_until - node.launched_at
        if lived < cfg.min_billing_sec and start <= billed_until < end + 1e-9:
            cost["minimum"] += (cfg.min_billing_sec - lived) * rate

    # --- totals ---
    for row in teams.values():
        row["gpu_hours"] = round(row["gpu_hours"], 3)
        row["total_cost"] = round(sum(row["cost"].values()), 2)
        row["idle_cost"] = round(row["total_cost"] - row["cost"]["busy"], 2)
        row["cost"] = {k: round(v, 2) for k, v in row["cost"].items()}

    total = round(sum(r["total_cost"] for r in teams.values()), 2)
    busy_total = round(sum(r["cost"]["busy"] for r in teams.values()), 2)
    by_cause = {c: round(sum(r["cost"][c] for r in teams.values()), 2) for c in CAUSES}
    return {
        "window": {
            "start": None if start == float("-inf") else start,
            "end": end,
        },
        "total_cost": total,
        "idle_cost": round(total - busy_total, 2),
        "utilisation": round(busy_total / total, 4) if total else None,
        "by_cause": by_cause,
        "teams": sorted(teams.values(), key=lambda r: -r["total_cost"]),
    }


def wait_stats(jobs) -> dict:
    """Wait-time summary (minutes) for jobs that started. Used by API and replay."""
    waits = sorted(j.wait_sec / 60.0 for j in jobs if j.wait_sec is not None)
    if not waits:
        return {"count": 0}
    return {
        "count": len(waits),
        "p50": round(percentile(waits, 50), 1),
        "p90": round(percentile(waits, 90), 1),
        "p95": round(percentile(waits, 95), 1),
        "p99": round(percentile(waits, 99), 1),
        "max": round(waits[-1], 1),
        "within_10_min": round(sum(w <= 10 for w in waits) / len(waits), 3),
    }


def percentile(sorted_values, p: float) -> float:
    """Linear-interpolation percentile (same as numpy's default) on sorted data."""
    if not sorted_values:
        raise ValueError("empty")
    k = (len(sorted_values) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


__all__ = ["cost_report", "wait_stats", "percentile", "CAUSES"]
