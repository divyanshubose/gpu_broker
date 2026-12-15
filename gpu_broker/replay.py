"""Replay a trace of submissions through the simulator (requirement 8).

Usage::

    python -m gpu_broker.replay                       # fair vs fifo on 01a_trace.csv
    python -m gpu_broker.replay --experiments         # plus reaper/sizing/spot sweeps
    python -m gpu_broker.replay --out results/        # also write markdown + JSON

The scheduler only ever sees each job's *estimate*; the simulator ends the job
at its ``actual_minutes`` with the recorded outcome. Failed and cancelled rows
run for their actual minutes too, so they count for cost and wait time.

Data cleaning (the trace is deliberately imperfect; every decision is counted
and printed so nothing disappears silently):

* **Timestamps with a UTC offset** (e.g. ``+01:00``, ``-07:00``) are converted
  to UTC; the brief says times are UTC *unless stated*, and these state it.
* **Rows are not in time order**, so they are sorted after conversion.
* **Exact duplicate rows** (same second, team, size, durations and outcome) look
  like client retries. Each row's content becomes its idempotency key, so the
  broker's own dedupe (requirement 1) drops the copies.
* **gpus=3** is not a size a job may ask for. We round *up* to 4: the job still
  runs and gets at least what it asked for. **gpus=16** cannot fit any node
  (max 8), so it is rejected, as the API would reject it.
* Rows that cannot be parsed at all are skipped and counted.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import statistics
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from .broker import Broker
from .clock import SimClock
from .config import MAX_GPUS_PER_JOB, VALID_GPU_SIZES, Config
from .cost import cost_report, wait_stats
from .models import JobState
from .provider import FakeProvider

DEFAULT_TRACE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "01a_trace.csv")
OUTCOMES = {"succeeded": JobState.SUCCEEDED, "failed": JobState.FAILED, "cancelled": JobState.CANCELLED}


@dataclass(frozen=True)
class TraceRow:
    submitted_at: float       # epoch seconds, UTC
    team: str
    gpus: int
    estimated_minutes: float
    actual_minutes: float
    priority: str
    outcome: JobState
    key: str                  # idempotency key = hash of the raw row


def parse_time(raw: str) -> float:
    """ISO-8601 with ``Z`` or an explicit offset -> epoch seconds (UTC)."""
    dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)  # brief: UTC unless stated
    return dt.timestamp()


def load_trace(path: str) -> Tuple[List[TraceRow], Dict[str, int]]:
    """Read and clean the trace. Returns the usable rows and a cleaning log."""
    rows: List[TraceRow] = []
    notes: Dict[str, int] = {"rows_read": 0}

    def note(k: str) -> None:
        notes[k] = notes.get(k, 0) + 1

    with open(path, newline="") as fh:
        for raw in csv.DictReader(fh):
            notes["rows_read"] += 1
            try:
                ts_raw = raw["submitted_at"].strip()
                ts = parse_time(ts_raw)
                if not ts_raw.endswith("Z"):
                    note("timestamp_offset_converted_to_utc")
                gpus = int(raw["gpus"])
                est = float(raw["estimated_minutes"])
                act = float(raw["actual_minutes"])
                priority = raw["priority"].strip().lower()
                outcome = OUTCOMES[raw["outcome"].strip().lower()]
                team = raw["team"].strip().lower()
            except (KeyError, ValueError, AttributeError):
                note("skipped_unparseable")
                continue
            if priority not in ("low", "normal", "high") or not team or est <= 0 or act <= 0:
                note("skipped_invalid_field")
                continue
            if gpus > MAX_GPUS_PER_JOB:
                note(f"rejected_gpus_{gpus}_exceeds_largest_node")
                continue
            if gpus not in VALID_GPU_SIZES:
                rounded = min(s for s in VALID_GPU_SIZES if s >= gpus)
                note(f"gpus_{gpus}_rounded_up_to_{rounded}")
                gpus = rounded
            key = hashlib.sha1(
                ",".join(raw[k] for k in sorted(raw)).encode()
            ).hexdigest()[:16]
            rows.append(TraceRow(ts, team, gpus, est, act, priority, outcome, key))

    rows.sort(key=lambda r: (r.submitted_at, r.key))
    return rows, notes


def run_replay(rows: List[TraceRow], config: Config) -> dict:
    """Push every row through a fresh broker and collect the results."""
    clock = SimClock(start=rows[0].submitted_at if rows else 0.0)
    broker = Broker(config=config, clock=clock, provider=FakeProvider(clock, config))
    for row in rows:
        clock.advance_to(row.submitted_at)
        broker.submit_job(
            row.team,
            row.gpus,
            row.estimated_minutes,
            row.priority,
            client_key=row.key,
            sim_duration_sec=row.actual_minutes * 60.0,
            sim_outcome=row.outcome,
        )
    clock.run_until_idle()

    jobs = list(broker.jobs.values())
    teams = sorted({j.team for j in jobs})
    by_team = {t: wait_stats([j for j in jobs if j.team == t]) for t in teams}
    by_priority = {
        p: wait_stats([j for j in jobs if j.priority.value == p]) for p in ("high", "normal", "low")
    }
    report = cost_report(broker)
    return {
        "config": {"fairness_policy": config.fairness_policy, "node_sizing": config.node_sizing,
                   "idle_reaper_minutes": config.idle_reaper_minutes,
                   "interruptible_enabled": config.interruptible_enabled, "seed": config.seed},
        "jobs": len(jobs),
        "unfinished": sum(not j.is_terminal for j in jobs),
        "wait_minutes_overall": wait_stats(jobs),
        "wait_minutes_by_team": by_team,
        "wait_minutes_by_priority": by_priority,
        "total_cost": round(broker.provider.total_cost(), 2),
        "cost_report": report,
        "stats": dict(broker.stats),
        "sim_hours": round((clock.now - rows[0].submitted_at) / 3600.0, 1) if rows else 0,
    }


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def _wait_table(results: Dict[str, dict]) -> str:
    names = list(results)
    teams = sorted({t for r in results.values() for t in r["wait_minutes_by_team"]})
    lines = ["| team | jobs | " + " | ".join(f"{n} p50 / p95 / p99 / max" for n in names) + " |",
             "|---|---:|" + "---:|" * len(names)]
    for t in teams + ["ALL"]:
        cells = []
        count = None
        for n in names:
            w = results[n]["wait_minutes_overall"] if t == "ALL" else results[n]["wait_minutes_by_team"][t]
            count = w["count"]
            cells.append(f"{w['p50']} / {w['p95']} / {w['p99']} / {w['max']}")
        label = f"**{t}**" if t == "ALL" else t
        lines.append(f"| {label} | {count} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _summary_table(results: Dict[str, dict]) -> str:
    lines = ["| run | total cost | idle cost | utilisation | started ≤10 min | high-pri p95 | launches | capacity fails | never-ready | drains |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in results.items():
        cr, st = r["cost_report"], r["stats"]
        lines.append(
            f"| {name} | ${r['total_cost']:,.2f} | ${cr['idle_cost']:,.2f} | {cr['utilisation']:.0%} "
            f"| {r['wait_minutes_overall']['within_10_min']:.0%} "
            f"| {r['wait_minutes_by_priority']['high']['p95']} min "
            f"| {st.get('nodes_launched', 0)} | {st.get('capacity_unavailable', 0)} "
            f"| {st.get('launch_failed', 0)} | {st.get('fair_drains', 0)} |"
        )
    return "\n".join(lines)


def _team_cost_table(result: dict) -> str:
    lines = ["| team | GPU-hours | busy | startup | idle | minimum | failed launch | total |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in result["cost_report"]["teams"]:
        c = row["cost"]
        lines.append(
            f"| {row['team']} | {row['gpu_hours']:.1f} | ${c['busy']:.2f} | ${c['startup']:.2f} "
            f"| ${c['idle']:.2f} | ${c['minimum']:.2f} | ${c['failed_launch']:.2f} | **${row['total_cost']:.2f}** |"
        )
    return "\n".join(lines)


def _seed_table(seed_runs: Dict[str, List[dict]]) -> str:
    teams = sorted({t for runs in seed_runs.values() for t in runs[0]["wait_minutes_by_team"]})
    lines = ["| metric | " + " | ".join(seed_runs) + " |", "|---|" + "---:|" * len(seed_runs)]

    def fmt(vals):
        return f"{statistics.mean(vals):.1f} ({min(vals):.1f}–{max(vals):.1f})"

    lines.append("| total cost $ | " + " | ".join(fmt([r["total_cost"] for r in runs]) for runs in seed_runs.values()) + " |")
    for t in teams:
        lines.append(f"| {t} p95 wait (min) | " + " | ".join(
            fmt([r["wait_minutes_by_team"][t]["p95"] for r in runs]) for runs in seed_runs.values()) + " |")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Replay a submission trace through the GPU broker simulator.")
    ap.add_argument("--trace", default=DEFAULT_TRACE)
    ap.add_argument("--seed", type=int, default=Config().seed)
    ap.add_argument("--seeds", type=int, default=5, help="seeds for the robustness check (0 to skip)")
    ap.add_argument("--experiments", action="store_true", help="also run reaper/sizing/spot variants")
    ap.add_argument("--out", help="directory to write replay.md and replay.json")
    args = ap.parse_args(argv)
    # Thousands of simulated launches: per-event logs would drown the report.
    logging.getLogger("gpu_broker").setLevel(logging.ERROR)

    t0 = time.perf_counter()
    rows, notes = load_trace(args.trace)
    base = Config(seed=args.seed)

    runs = {
        "fair": replace(base, fairness_policy="fair"),
        "fifo": replace(base, fairness_policy="fifo"),
    }
    if args.experiments:
        runs.update({
            "fair, smallest-node sizing": replace(base, node_sizing="smallest"),
            "fair, reaper 10 min": replace(base, idle_reaper_minutes=10),
            "fair, reaper 30 min": replace(base, idle_reaper_minutes=30),
            "fair, spot for low priority": replace(base, interruptible_enabled=True),
        })
    results = {name: run_replay(rows, cfg) for name, cfg in runs.items()}

    seed_runs: Dict[str, List[dict]] = {}
    if args.seeds:
        for name in ("fair", "fifo"):
            seed_runs[name] = [
                run_replay(rows, replace(runs[name], seed=s)) for s in range(1, args.seeds + 1)
            ]
    elapsed = time.perf_counter() - t0

    md = [
        "# Trace replay results",
        "",
        f"Trace: `{os.path.basename(args.trace)}` — {len(rows)} usable rows, "
        f"{results['fair']['jobs']} jobs after idempotent dedupe, "
        f"simulated {results['fair']['sim_hours']} h in {elapsed:.1f} s of real time (seed {args.seed}).",
        "",
        "## Data cleaning",
        "",
        *[f"- {k.replace('_', ' ')}: {v}" for k, v in notes.items()],
        f"- exact duplicate rows dropped by idempotency key: {results['fair']['stats'].get('submit_deduplicated', 0)}",
        "",
        "## Summary",
        "",
        _summary_table(results),
        "",
        "## Wait time per team (minutes from submit to start)",
        "",
        _wait_table({k: results[k] for k in ("fair", "fifo")}),
        "",
        "## Cost per team, fair policy (whole run)",
        "",
        _team_cost_table(results["fair"]),
    ]
    if seed_runs:
        md += ["", f"## Robustness across {args.seeds} provider seeds — mean (min–max)", "",
               _seed_table(seed_runs)]
    text = "\n".join(md) + "\n"
    print(text)

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "replay.md"), "w") as fh:
            fh.write(text)
        with open(os.path.join(args.out, "replay.json"), "w") as fh:
            json.dump({"cleaning": notes, "runs": results}, fh, indent=2, default=str)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
