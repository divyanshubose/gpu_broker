"""A fake cloud provider that behaves like the real one described in the brief.

It models the parts that actually drive the broker's decisions and cost:

* ``launch_node`` returns a node id immediately but the node is **not ready** for
  4–8 minutes, and about 3% of launches never become ready (declared failed at
  15 minutes). You are billed from the moment of launch regardless.
* launches can fail with :class:`CapacityUnavailable`, and those failures come in
  **bursts** rather than as isolated blips (a two-state model).
* billing is per second with a 10-minute minimum per node.
* optional **interruptible** nodes cost 35% of on-demand and can be reclaimed on
  ~2 minutes' notice, modelled as roughly 5% of spot node-hours.

The provider owns the authoritative lifecycle + billing for each node id, exactly
like a real cloud API where all you get back is an id you then poll. It tells the
broker about asynchronous events (ready / launch-failed / reclaim) through
callbacks supplied at construction. All randomness goes through one seeded RNG so
every run is reproducible; the individual decisions live in small methods that
tests can override to force a specific scenario.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, Optional

from .clock import SimClock
from .config import NODE_TYPES, Config, NodeType


class CapacityUnavailable(Exception):
    """Raised by :meth:`FakeProvider.launch_node` when the provider has none to give."""


@dataclass
class _ProviderNode:
    """The provider's private, authoritative record for one node id."""

    id: str
    node_type: NodeType
    interruptible: bool
    launched_at: float
    ready: bool = False
    became_ready_at: Optional[float] = None
    terminated_at: Optional[float] = None
    failed: bool = False
    # The fate decided at launch, kept so the timers can be re-armed on restart.
    scheduled_ready_at: Optional[float] = None
    scheduled_fail_at: Optional[float] = None
    scheduled_reclaim_at: Optional[float] = None

    @property
    def alive(self) -> bool:
        return self.terminated_at is None and not self.failed


# A no-op default so the provider is usable on its own (e.g. in unit tests).
def _noop(_node_id: str) -> None:  # pragma: no cover - trivial
    pass


class FakeProvider:
    def __init__(
        self,
        clock: SimClock,
        config: Config,
        on_ready: Callable[[str], None] = _noop,
        on_launch_failed: Callable[[str], None] = _noop,
        on_reclaim: Callable[[str], None] = _noop,
    ) -> None:
        self.clock = clock
        self.config = config
        self.on_ready = on_ready
        self.on_launch_failed = on_launch_failed
        self.on_reclaim = on_reclaim

        self.rng = random.Random(config.seed)
        self._nodes: Dict[str, _ProviderNode] = {}
        self._counter = 0
        self._burst_until: float = float("-inf")  # capacity-failure burst window

    # ------------------------------------------------------------------
    # Public "cloud API"
    # ------------------------------------------------------------------
    def launch_node(self, node_type_name: str, interruptible: bool = False) -> str:
        """Ask for a node. Returns an id, or raises :class:`CapacityUnavailable`.

        The node starts billing immediately and becomes ready (or fails) later.
        """
        node_type = NODE_TYPES[node_type_name]
        if not self._capacity_available(node_type, interruptible):
            raise CapacityUnavailable(
                f"no {node_type_name} capacity"
                f"{' (interruptible)' if interruptible else ''}"
            )

        self._counter += 1
        node_id = f"node-{self._counter:04d}"
        pnode = _ProviderNode(
            id=node_id,
            node_type=node_type,
            interruptible=interruptible,
            launched_at=self.clock.now,
        )
        self._nodes[node_id] = pnode

        # Decide this node's fate now and schedule it on the clock.
        if self._decide_never_ready():
            # Stuck launch: declared failed after the launch timeout. Still billed.
            pnode.scheduled_fail_at = self.clock.now + self.config.launch_timeout_sec
        else:
            pnode.scheduled_ready_at = self.clock.now + self._ready_delay_sec()
        self._arm(pnode)
        return node_id

    def terminate_node(self, node_id: str) -> None:
        """Give a node back. Billing stops at the current instant. Idempotent."""
        pnode = self._nodes.get(node_id)
        if pnode is None or pnode.terminated_at is not None:
            return
        pnode.terminated_at = self.clock.now

    def status(self, node_id: str) -> str:
        pnode = self._nodes[node_id]
        if pnode.terminated_at is not None:
            return "terminated"
        if pnode.failed:
            return "failed"
        return "ready" if pnode.ready else "launching"

    # ------------------------------------------------------------------
    # Billing
    # ------------------------------------------------------------------
    def node_cost(self, node_id: str, upto: Optional[float] = None) -> float:
        """Dollar cost billed for a node up to ``upto`` (default: now).

        Per-second pricing with a 10-minute minimum; interruptible nodes are
        discounted. A node that has been terminated is billed only up to the
        moment it was given back.
        """
        pnode = self._nodes[node_id]
        now = self.clock.now if upto is None else upto
        end = pnode.terminated_at if pnode.terminated_at is not None else now
        elapsed = max(0.0, end - pnode.launched_at)
        billable = max(elapsed, self.config.min_billing_sec)
        rate = pnode.node_type.price_per_sec
        if pnode.interruptible:
            rate *= self.config.interruptible_discount
        return billable * rate

    def total_cost(self, upto: Optional[float] = None) -> float:
        return sum(self.node_cost(nid, upto) for nid in self._nodes)

    def billed_seconds(self, node_id: str, upto: Optional[float] = None) -> float:
        pnode = self._nodes[node_id]
        now = self.clock.now if upto is None else upto
        end = pnode.terminated_at if pnode.terminated_at is not None else now
        return max(max(0.0, end - pnode.launched_at), self.config.min_billing_sec)

    # ------------------------------------------------------------------
    # Internal transitions (scheduled on the clock)
    # ------------------------------------------------------------------
    def _become_ready(self, node_id: str) -> None:
        pnode = self._nodes.get(node_id)
        if pnode is None or pnode.terminated_at is not None or pnode.failed:
            return  # torn down before it ever came up
        pnode.ready = True
        pnode.became_ready_at = self.clock.now
        self._maybe_schedule_reclaim(pnode)
        self.on_ready(node_id)

    def _fail_launch(self, node_id: str) -> None:
        pnode = self._nodes.get(node_id)
        if pnode is None or pnode.terminated_at is not None or pnode.ready:
            return
        pnode.failed = True
        pnode.terminated_at = self.clock.now  # stop billing at the timeout
        self.on_launch_failed(node_id)

    def _reclaim(self, node_id: str) -> None:
        pnode = self._nodes.get(node_id)
        if pnode is None or pnode.terminated_at is not None:
            return
        pnode.terminated_at = self.clock.now
        self.on_reclaim(node_id)

    def _maybe_schedule_reclaim(self, pnode: _ProviderNode) -> None:
        if not pnode.interruptible:
            return
        delay = self._decide_reclaim_delay_sec()
        if delay is None:
            return
        # The provider warns 2 minutes ahead, then takes the node back.
        pnode.scheduled_reclaim_at = (
            self.clock.now + delay + self.config.interruptible_notice_sec
        )
        self._arm(pnode)

    def _arm(self, pnode: _ProviderNode) -> None:
        """Put this node's next pending transition on the clock."""
        node_id = pnode.id
        if pnode.terminated_at is not None or pnode.failed:
            return
        if not pnode.ready:
            if pnode.scheduled_fail_at is not None:
                self.clock.at(pnode.scheduled_fail_at, lambda: self._fail_launch(node_id))
            elif pnode.scheduled_ready_at is not None:
                self.clock.at(pnode.scheduled_ready_at, lambda: self._become_ready(node_id))
        elif pnode.scheduled_reclaim_at is not None:
            self.clock.at(pnode.scheduled_reclaim_at, lambda: self._reclaim(node_id))

    # ------------------------------------------------------------------
    # Persistence (restart safety)
    # ------------------------------------------------------------------
    def to_record(self) -> dict:
        """Everything needed to bring the fake cloud back exactly as it was."""
        version, internal, gauss = self.rng.getstate()
        return {
            "counter": self._counter,
            "burst_until": None if self._burst_until == float("-inf") else self._burst_until,
            "rng_state": [version, list(internal), gauss],
            "nodes": [
                {
                    "id": n.id,
                    "node_type": n.node_type.name,
                    "interruptible": n.interruptible,
                    "launched_at": n.launched_at,
                    "ready": n.ready,
                    "became_ready_at": n.became_ready_at,
                    "terminated_at": n.terminated_at,
                    "failed": n.failed,
                    "scheduled_ready_at": n.scheduled_ready_at,
                    "scheduled_fail_at": n.scheduled_fail_at,
                    "scheduled_reclaim_at": n.scheduled_reclaim_at,
                }
                for n in self._nodes.values()
            ],
        }

    def restore(self, record: dict) -> None:
        """Reload state saved by :meth:`to_record` and re-arm pending transitions.

        Nodes that were alive before the restart are still alive (and billing):
        the cloud does not stop because our service did.
        """
        self._counter = record["counter"]
        burst = record.get("burst_until")
        self._burst_until = float("-inf") if burst is None else burst
        version, internal, gauss = record["rng_state"]
        self.rng.setstate((version, tuple(internal), gauss))
        self._nodes = {}
        for r in record["nodes"]:
            pnode = _ProviderNode(
                id=r["id"],
                node_type=NODE_TYPES[r["node_type"]],
                interruptible=r["interruptible"],
                launched_at=r["launched_at"],
                ready=r["ready"],
                became_ready_at=r["became_ready_at"],
                terminated_at=r["terminated_at"],
                failed=r["failed"],
                scheduled_ready_at=r["scheduled_ready_at"],
                scheduled_fail_at=r["scheduled_fail_at"],
                scheduled_reclaim_at=r["scheduled_reclaim_at"],
            )
            self._nodes[pnode.id] = pnode
            self._arm(pnode)

    # ------------------------------------------------------------------
    # Random decisions — isolated so tests can force specific scenarios
    # ------------------------------------------------------------------
    def _capacity_available(self, node_type: NodeType, interruptible: bool) -> bool:
        now = self.clock.now
        if now < self._burst_until:
            return self.rng.random() >= self.config.capacity_fail_prob_in_burst
        # Occasionally tip into a burst of unavailability.
        if self.rng.random() < self.config.capacity_burst_prob:
            self._burst_until = now + self.config.capacity_burst_sec
            return self.rng.random() >= self.config.capacity_fail_prob_in_burst
        return True

    def _ready_delay_sec(self) -> float:
        lo = self.config.node_ready_min_minutes * 60.0
        hi = self.config.node_ready_max_minutes * 60.0
        return self.rng.uniform(lo, hi)

    def _decide_never_ready(self) -> bool:
        return self.rng.random() < self.config.never_ready_prob

    def _decide_reclaim_delay_sec(self) -> Optional[float]:
        """Return seconds-from-ready at which this spot node is reclaimed, or None.

        We approximate "~5% of spot node-hours are lost" by reclaiming that
        fraction of nodes, drawn to happen somewhere in a typical hour of use.
        """
        if self.rng.random() >= self.config.interruptible_reclaim_frac:
            return None
        return self.rng.uniform(0.0, 3600.0)
