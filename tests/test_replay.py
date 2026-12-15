"""Tests for trace loading/cleaning and a full end-to-end replay."""

from __future__ import annotations

from gpu_broker.config import Config
from gpu_broker.replay import DEFAULT_TRACE, load_trace, parse_time, run_replay


def test_offsets_are_converted_to_utc():
    assert parse_time("2025-03-03T06:29:00+01:00") == parse_time("2025-03-03T05:29:00Z")


def test_trace_cleaning_decisions_are_applied_and_counted():
    rows, notes = load_trace(DEFAULT_TRACE)
    assert notes["rows_read"] == 494
    assert notes["rejected_gpus_16_exceeds_largest_node"] == 1
    assert notes["gpus_3_rounded_up_to_4"] == 1
    assert notes["timestamp_offset_converted_to_utc"] == 15
    assert len(rows) == 493
    assert all(r.gpus in (1, 2, 4, 8) for r in rows)
    times = [r.submitted_at for r in rows]
    assert times == sorted(times)


def test_replay_runs_every_job_to_completion_and_dedupes_copies():
    rows, _ = load_trace(DEFAULT_TRACE)
    result = run_replay(rows, Config())
    assert result["unfinished"] == 0
    assert result["jobs"] == 480                     # 493 rows - 13 exact duplicates
    assert result["stats"]["submit_deduplicated"] == 13
    # Every billed dollar is attributed to a team.
    assert abs(result["cost_report"]["total_cost"] - result["total_cost"]) < 0.05
