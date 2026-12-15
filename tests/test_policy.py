"""Tests for node sizing, fair drain, and idempotency conflicts."""

from __future__ import annotations

import pytest

from gpu_broker.broker import IdempotencyConflict
from gpu_broker.models import JobState

from .conftest import MIN


def test_footprint_sizing_packs_a_burst_onto_few_nodes(make_broker):
    """A burst of 1-GPU jobs must not burn one 10-node slot per job."""
    b = make_broker(node_sizing="footprint", footprint_min_alive_nodes=0)
    for _ in range(5):
        b.submit_job("vision", 1, 30)
    # job1 -> gpu-s; job2 sees the team already holds 1 GPU -> gpu-m, and
    # jobs 3-5 reserve the rest of that gpu-m while it launches.
    assert sorted(n.node_type for n in b.nodes.values()) == ["gpu-m", "gpu-s"]


def test_footprint_counts_running_work_only_once_slots_are_scarce(make_broker):
    """Below the threshold a busy team's next node is sized for waiting work only."""
    b = make_broker(footprint_min_alive_nodes=2)
    b.submit_job("vision", 1, 30)             # 0 alive -> sized for 1 GPU: gpu-s
    b.submit_job("vision", 1, 30)             # 1 alive -> still waiting-only: gpu-s
    b.submit_job("vision", 1, 30)             # 2 alive -> counts the 2 in use: gpu-m
    assert [n.node_type for n in b.nodes.values()] == ["gpu-s", "gpu-s", "gpu-m"]


def test_smallest_sizing_baseline_uses_a_node_per_job(make_broker):
    b = make_broker(node_sizing="smallest")
    for _ in range(5):
        b.submit_job("vision", 1, 30)
    assert len(b.nodes) == 5


def _cap_scenario(make_broker, policy):
    """Vision fills both node slots; then a small nlp job arrives."""
    b = make_broker(max_nodes=2, fairness_policy=policy)
    b.submit_job("vision", 8, 30)    # ends first -> the node to drain
    b.submit_job("vision", 8, 300)
    b.submit_job("vision", 8, 60)    # queued: no slot left
    b.clock.advance_to(1 * MIN)
    nlp = b.submit_job("nlp", 1, 10)
    b.clock.run_until_idle()
    return b, nlp


def test_fair_policy_drains_the_heavy_team_for_a_waiting_team(make_broker):
    b, nlp = _cap_scenario(make_broker, "fair")
    # vision's 30-min job ends at 35 min; that node is drained rather than
    # refilled with vision's third job, so nlp launches and starts at 40 min.
    assert nlp.started_at == pytest.approx(40 * MIN)
    assert b.stats["fair_drains"] == 1
    assert all(j.state == JobState.SUCCEEDED for j in b.jobs.values())


def test_fifo_baseline_lets_the_heavy_team_keep_its_slots(make_broker):
    b, nlp = _cap_scenario(make_broker, "fifo")
    # Under FIFO vision's third job takes the freed node at 35 min, and nlp
    # waits until that job ends at 95 min, then for a fresh node.
    assert nlp.started_at == pytest.approx(100 * MIN)
    assert b.stats["fair_drains"] == 0


def test_reusing_a_client_key_for_a_different_job_is_a_conflict(make_broker):
    b = make_broker()
    b.submit_job("vision", 1, 30, client_key="k1")
    with pytest.raises(IdempotencyConflict):
        b.submit_job("vision", 4, 30, client_key="k1")
    assert len(b.jobs) == 1
