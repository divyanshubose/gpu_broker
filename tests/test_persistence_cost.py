"""Tests for restart safety (requirement 7) and the cost report (requirement 6)."""

from __future__ import annotations

import pytest

from gpu_broker.broker import Broker
from gpu_broker.config import Config
from gpu_broker.cost import cost_report, percentile
from gpu_broker.models import JobState, NodeState
from gpu_broker.store import SqliteStore

MIN = 60.0


def _deterministic_config(**overrides) -> Config:
    """A real FakeProvider with its randomness switched off: ready in 5 min."""
    base = dict(
        node_ready_min_minutes=5,
        node_ready_max_minutes=5,
        never_ready_prob=0.0,
        capacity_burst_prob=0.0,
        idle_reaper_minutes=10,
    )
    base.update(overrides)
    return Config(**base)


# --- Requirement 7: restart safety ------------------------------------------

def test_restart_keeps_jobs_nodes_clock_and_billing(tmp_path):
    db = str(tmp_path / "broker.db")
    cfg = _deterministic_config()

    b = Broker.open(SqliteStore(db), cfg)
    running = b.submit_job("speech", 4, 60, client_key="run-1")
    b.clock.advance_to(5 * MIN)                      # node ready, job running
    queued = b.submit_job("speech", 8, 30)           # needs a new gpu-l: launching
    b.clock.advance_to(7 * MIN)
    cost_before = b.provider.total_cost()
    b.checkpoint()
    b.store.close()
    del b                                            # the "crash"

    b2 = Broker.open(SqliteStore(db), cfg)
    assert b2.clock.now == 7 * MIN                    # time resumes where it stopped
    assert b2.jobs[running.id].state == JobState.RUNNING
    assert b2.jobs[queued.id].state == JobState.QUEUED
    assert {n.state for n in b2.nodes.values()} == {NodeState.READY, NodeState.LAUNCHING}
    assert b2.provider.total_cost() == pytest.approx(cost_before)

    # Nodes kept billing, and the re-armed timers fire at the original times.
    b2.clock.advance_to(12 * MIN)                     # gpu-l launched at 5 -> ready at 10
    assert b2.jobs[queued.id].state == JobState.RUNNING
    assert b2.provider.total_cost() > cost_before
    b2.clock.advance_to(65 * MIN)                     # 60-min job started at 5
    assert b2.jobs[running.id].state == JobState.SUCCEEDED

    # Idempotency keys survive, and new ids don't collide with old ones.
    assert b2.submit_job("speech", 4, 60, client_key="run-1").id == running.id
    assert b2.submit_job("speech", 1, 10).id not in (running.id, queued.id)


def test_finished_jobs_and_dead_nodes_survive_restart(tmp_path):
    """Cost history must not be lost: finished work is still billed history."""
    db = str(tmp_path / "broker.db")
    cfg = _deterministic_config()
    b = Broker.open(SqliteStore(db), cfg)
    b.submit_job("vision", 1, 20)
    b.clock.run_until_idle()                          # job done, node reaped
    report_before = cost_report(b)
    b.store.close()

    b2 = Broker.open(SqliteStore(db), cfg)
    assert cost_report(b2) == report_before
    assert report_before["total_cost"] > 0


# --- Requirement 6: cost report ---------------------------------------------

def test_cost_is_split_by_cause_and_adds_up_to_the_bill():
    b = Broker(config=_deterministic_config())
    b.submit_job("nlp", 2, 60)                        # 2 of a gpu-m's 4 GPUs
    b.clock.run_until_idle()  # ready at 5, runs to 65, reaped at 75

    report = cost_report(b)
    (nlp,) = report["teams"]
    rate = 4.50 / 60                                  # gpu-m, $ per minute
    assert nlp["gpu_hours"] == pytest.approx(2.0)
    assert nlp["cost"]["startup"] == pytest.approx(5 * rate, abs=0.01)
    assert nlp["cost"]["busy"] == pytest.approx(60 * rate / 2, abs=0.01)
    assert nlp["cost"]["idle"] == pytest.approx(70 * rate - 60 * rate / 2, abs=0.01)
    # Every billed dollar is attributed to someone.
    assert report["total_cost"] == pytest.approx(b.provider.total_cost(), abs=0.01)


def test_short_lived_node_pays_the_ten_minute_minimum():
    b = Broker(config=_deterministic_config(idle_reaper_minutes=1))
    b.submit_job("vision", 1, 1)                      # node lives 5 + 1 + 1 = 7 min
    b.clock.run_until_idle()
    (row,) = cost_report(b)["teams"]
    assert row["cost"]["minimum"] == pytest.approx(3 / 60 * 1.00, abs=0.001)
    assert row["total_cost"] == pytest.approx(10 / 60 * 1.00, abs=0.01)


def test_report_window_clips_usage():
    b = Broker(config=_deterministic_config())
    b.submit_job("nlp", 2, 60)
    b.clock.run_until_idle()
    window = cost_report(b, start=15 * MIN, end=45 * MIN)
    (nlp,) = window["teams"]
    assert nlp["gpu_hours"] == pytest.approx(2 * 0.5)  # 30 min of the run
    assert nlp["cost"]["startup"] == 0


def test_percentile_matches_linear_interpolation():
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert percentile(values, 50) == pytest.approx(5.5)
    assert percentile(values, 90) == pytest.approx(9.1)
    assert percentile([7], 99) == 7
