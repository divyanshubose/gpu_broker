"""Tests for the simulation core: requirements 1-4, isolation, provider failures.

Every test drives the virtual clock explicitly, so nothing sleeps and the whole
file runs in well under a second.
"""

from __future__ import annotations

import pytest

from gpu_broker.broker import InvalidTransition
from gpu_broker.models import Job, JobState, NodeState, Priority
from gpu_broker.scheduler import pick_next_job

from .conftest import MIN, READY_DELAY


# --- Requirement 1: submit + idempotency -----------------------------------

def test_same_client_key_creates_one_job(make_broker):
    b = make_broker()
    first = b.submit_job("vision", 1, 30, "normal", client_key="abc-123")
    again = b.submit_job("vision", 1, 30, "normal", client_key="abc-123")
    assert first.id == again.id
    assert len(b.jobs) == 1
    assert len(b.nodes) == 1  # and only one node launched for it


@pytest.mark.parametrize("gpus", [0, 3, 16])
def test_invalid_gpu_counts_are_rejected(make_broker, gpus):
    b = make_broker()
    with pytest.raises(ValueError):
        b.submit_job("nlp", gpus, 60)
    assert b.jobs == {}


# --- Requirements 2-4: the happy-path lifecycle and the reaper --------------

def test_full_lifecycle_then_idle_reaper(make_broker):
    b = make_broker(idle_reaper_minutes=10)
    job = b.submit_job("speech", 4, estimated_minutes=30)

    # A node is launched for it, but it is not ready yet: the job waits.
    assert job.state == JobState.QUEUED
    (node,) = b.nodes.values()
    assert node.node_type == "gpu-m" and node.state == NodeState.LAUNCHING

    b.clock.advance_to(READY_DELAY)
    assert node.state == NodeState.READY
    assert job.state == JobState.RUNNING and job.wait_sec == READY_DELAY

    b.clock.advance_to(READY_DELAY + 30 * MIN)
    assert job.state == JobState.SUCCEEDED
    assert node.state == NodeState.READY and node.idle_since == job.finished_at

    # Not reaped before N minutes of idleness...
    b.clock.advance_to(job.finished_at + 9 * MIN)
    assert node.state == NodeState.READY
    # ...but reaped once it has been idle for N minutes.
    b.clock.advance_to(job.finished_at + 10 * MIN)
    assert node.state == NodeState.TERMINATED


def test_reuses_a_warm_node_instead_of_launching(make_broker):
    b = make_broker()
    first = b.submit_job("vision", 1, 10)
    b.clock.advance_to(READY_DELAY + 10 * MIN)  # first job done, node idle
    assert first.state == JobState.SUCCEEDED

    second = b.submit_job("vision", 1, 10)
    assert second.state == JobState.RUNNING     # started immediately
    assert len(b.nodes) == 1                     # no new launch


def test_same_team_jobs_pack_onto_one_node(make_broker):
    b = make_broker()
    a = b.submit_job("nlp", 2, 60)
    c = b.submit_job("nlp", 2, 60)
    # The second job reserves the spare half of the still-launching gpu-m.
    assert len(b.nodes) == 1
    b.clock.advance_to(READY_DELAY)
    assert a.state == c.state == JobState.RUNNING
    assert a.node_id == c.node_id


def test_teams_never_share_a_node(make_broker):
    """Security: one team's job never sits on another team's machine."""
    b = make_broker()
    for team in ("vision", "nlp", "vision", "nlp"):
        b.submit_job(team, 1, 60)
    b.clock.advance_to(READY_DELAY)
    for node in b.nodes.values():
        teams_on_node = {b.jobs[j].team for j in node.running_job_ids}
        assert teams_on_node <= {node.team}
    # A 2-GPU nlp job must not use spare GPUs on a vision node either.
    big = b.submit_job("forecast", 2, 60)
    assert big.assigned_node_id not in {n.id for n in b.nodes.values() if n.team != "forecast"}


# --- Requirement 4: cancellation -------------------------------------------

def test_cancel_queued_job_releases_its_reservation(make_broker):
    b = make_broker()
    job = b.submit_job("vision", 1, 60)
    (node,) = b.nodes.values()
    b.cancel_job(job.id)
    assert job.state == JobState.CANCELLED
    assert node.reserved_job_ids == set()
    # When the node comes up it has nothing to do, so it starts idling.
    b.clock.advance_to(READY_DELAY)
    assert node.idle_since == READY_DELAY


def test_cancel_running_job_frees_gpus_and_stops_its_timer(make_broker):
    b = make_broker()
    job = b.submit_job("vision", 1, 60)
    b.clock.advance_to(READY_DELAY + 5 * MIN)
    b.cancel_job(job.id)
    assert job.state == JobState.CANCELLED
    # The original completion timer must not resurrect the job later.
    b.clock.advance_to(READY_DELAY + 120 * MIN)
    assert job.state == JobState.CANCELLED


def test_cannot_cancel_a_finished_job(make_broker):
    b = make_broker()
    job = b.submit_job("vision", 1, 10)
    b.clock.advance_to(READY_DELAY + 10 * MIN)
    with pytest.raises(InvalidTransition):
        b.cancel_job(job.id)


# --- Requirement 2: provider failures don't stop the system -----------------

def test_capacity_failure_is_retried(make_broker):
    b = make_broker(capacity_retry_minutes=1)
    b.provider.fail_next_launches = 2
    job = b.submit_job("forecast", 8, 60)
    assert job.state == JobState.QUEUED and b.nodes == {}
    assert b.stats["capacity_unavailable"] == 1

    b.clock.advance_to(1 * MIN)            # retry #1 fails too
    assert b.nodes == {}
    b.clock.advance_to(2 * MIN)            # retry #2 succeeds
    assert len(b.nodes) == 1
    b.clock.advance_to(2 * MIN + READY_DELAY)
    assert job.state == JobState.RUNNING


def test_launch_that_never_becomes_ready_is_replaced(make_broker):
    b = make_broker(launch_timeout_minutes=15)
    b.provider.never_ready_next = 1
    job = b.submit_job("vision", 1, 30)
    (bad,) = b.nodes.values()

    b.clock.advance_to(15 * MIN)  # provider declares the launch failed
    assert bad.state == NodeState.FAILED
    assert len(b.nodes) == 2      # a replacement was launched straight away
    b.clock.advance_to(15 * MIN + READY_DELAY)
    assert job.state == JobState.RUNNING and job.node_id != bad.id


def test_node_cap_is_respected_and_idle_nodes_are_evicted(make_broker):
    b = make_broker(max_nodes=2)
    j1 = b.submit_job("vision", 1, 10)
    j2 = b.submit_job("nlp", 1, 10)
    j3 = b.submit_job("speech", 1, 10)
    assert len(b.alive_nodes()) == 2
    assert j3.state == JobState.QUEUED and j3.assigned_node_id is None

    # Once vision/nlp finish, their nodes go idle; speech evicts one and launches.
    b.clock.advance_to(READY_DELAY + 10 * MIN)
    assert j1.state == j2.state == JobState.SUCCEEDED
    assert len(b.alive_nodes()) <= 2
    b.clock.run_until_idle()
    assert j3.state == JobState.SUCCEEDED


# --- Billing ---------------------------------------------------------------

def test_billing_has_a_ten_minute_minimum(make_broker):
    b = make_broker()
    node_id = b.provider.launch_node("gpu-s")
    b.clock.advance_to(2 * MIN)
    b.provider.terminate_node(node_id)
    # 2 minutes used, but 10 are billed at $1.00/hour.
    assert b.provider.node_cost(node_id) == pytest.approx(10 / 60 * 1.00)


# --- Requirement 5: fairness policy ----------------------------------------

def _job(id, team, priority="normal", t=0.0):
    return Job(id=id, team=team, gpus=1, estimated_sec=60, priority=Priority(priority), submitted_at=t)


def test_fair_policy_favours_the_team_using_least():
    queue = [_job("j1", "vision", t=0), _job("j2", "platform", t=10)]
    usage = {"vision": 16, "platform": 0}
    assert pick_next_job(queue, usage, "fifo").id == "j1"   # strict order
    assert pick_next_job(queue, usage, "fair").id == "j2"   # starved team first


def test_priority_beats_fairness():
    queue = [_job("j1", "vision", "high", t=10), _job("j2", "platform", "normal", t=0)]
    usage = {"vision": 16, "platform": 0}
    assert pick_next_job(queue, usage, "fair").id == "j1"
