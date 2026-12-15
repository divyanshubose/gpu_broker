"""Configuration: the cloud price list and every tunable knob.

All durations are stored here in **minutes** because that is how operators think
and how the brief states them; the code converts to seconds (the clock's unit)
at the point of use via the ``*_sec`` helpers. Keeping one source of truth for
the numbers makes the whole system easy to retune for the replay experiments.

In the live service these values are overridable from environment variables
(see :meth:`Config.from_env`), following 12-factor config — handy for the
delivery/ops track without touching code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from typing import Dict


SECONDS_PER_MINUTE = 60.0
SECONDS_PER_HOUR = 3600.0


@dataclass(frozen=True)
class NodeType:
    """A rentable machine type from the (fictional) cloud provider."""

    name: str
    gpus: int
    price_per_hour: float

    @property
    def price_per_sec(self) -> float:
        return self.price_per_hour / SECONDS_PER_HOUR


# The provider's on-demand price list (from the brief).
NODE_TYPES: Dict[str, NodeType] = {
    "gpu-s": NodeType("gpu-s", 1, 1.00),
    "gpu-m": NodeType("gpu-m", 4, 4.50),
    "gpu-l": NodeType("gpu-l", 8, 8.50),
}

# Valid GPU request sizes a job may ask for.
VALID_GPU_SIZES = (1, 2, 4, 8)

# The largest node has 8 GPUs, so no single job can use more than this.
MAX_GPUS_PER_JOB = max(nt.gpus for nt in NODE_TYPES.values())


def smallest_node_type_for(gpus: int) -> NodeType:
    """Return the cheapest node type that can hold a job needing ``gpus`` GPUs.

    We launch the *smallest* node that fits: it is the cheapest way to get the
    job running, and any spare GPUs on it can still be packed with more jobs
    from the same team later.
    """
    candidates = sorted(
        (nt for nt in NODE_TYPES.values() if nt.gpus >= gpus),
        key=lambda nt: (nt.gpus, nt.price_per_hour),
    )
    if not candidates:
        raise ValueError(f"no node type can hold a job needing {gpus} GPUs")
    return candidates[0]


def node_type_for_footprint(job_gpus: int, team_footprint_gpus: int) -> NodeType:
    """Size a new node to the team's current footprint, not just this one job.

    ``team_footprint_gpus`` is what the team is already running plus what it has
    waiting. A team with one occasional job gets the cheapest node that fits; a
    busy team gets a bigger node its next jobs can pack onto. This matters
    because nodes, not GPUs, are the scarce thing: with a 10-node cap, ten
    ``gpu-s`` nodes give the whole company 10 GPUs, ten ``gpu-l`` give 80.
    The per-GPU price premium for bigger nodes is small (at most 12.5%).
    """
    want = max(job_gpus, min(team_footprint_gpus, MAX_GPUS_PER_JOB))
    return smallest_node_type_for(want)


@dataclass
class Config:
    """All tunable behaviour in one place.

    Defaults are chosen to be reasonable for Northwind Labs and are revisited in
    the replay experiments; every one of them can be overridden per run.
    """

    # --- scheduling / fairness ---
    # "fair": priority first, then max-min fair across teams, then FIFO.
    # "fifo": priority first, then strict submit order (the comparison baseline).
    fairness_policy: str = "fair"
    # "footprint": size new nodes to the team's running + waiting GPUs (default).
    # "smallest":  always the smallest node that fits the one job (naive baseline).
    node_sizing: str = "footprint"
    # Below this many alive nodes, size only for waiting work (cheaper: fewer
    # idle spare GPUs). At or above it slots are scarce, so also count what the
    # team already runs. 0 = always count it. 5 (half the cap) was chosen from
    # the replay sweep: 6% cheaper than 0 with the same waits; 7+ hurt waits.
    footprint_min_alive_nodes: int = 5

    # --- idle reaper ---
    # A node with nothing running for longer than this is terminated. The reaper
    # is event-driven (a timer per idle node), so there is no polling interval.
    # 2 min was cheapest in the replay sweep (2/5/10 min x 3 seeds) with no worse
    # waits: warm nodes rarely got reused after more than a couple of minutes.
    idle_reaper_minutes: float = 2.0

    # --- provider realism ---
    max_nodes: int = 10                     # hard cap on simultaneously-alive nodes
    min_billing_minutes: float = 10.0       # you pay at least this per node
    node_ready_min_minutes: float = 4.0     # launch -> ready delay, lower bound
    node_ready_max_minutes: float = 8.0     # launch -> ready delay, upper bound
    launch_timeout_minutes: float = 15.0    # a stuck launch is declared failed here
    never_ready_prob: float = 0.03          # ~3% of launches never become ready

    # Capacity failures arrive in bursts, not as isolated blips. We model this as
    # a two-state process: in a burst, launches fail with high probability.
    capacity_burst_prob: float = 0.02       # chance per launch of entering a burst
    capacity_burst_minutes: float = 10.0    # how long a burst lasts
    capacity_fail_prob_in_burst: float = 0.9
    capacity_retry_minutes: float = 1.0     # how soon to retry after a failed launch

    # --- interruptible (spot) nodes: optional, off by default ---
    interruptible_enabled: bool = False     # allow low-priority jobs on spot nodes
    interruptible_discount: float = 0.35    # spot price = 35% of on-demand
    interruptible_reclaim_frac: float = 0.05  # ~5% of spot node-hours get reclaimed
    interruptible_notice_minutes: float = 2.0  # warning before reclaim

    # --- determinism ---
    seed: int = 1234                        # seeds the provider RNG for reproducible runs

    # -- seconds helpers (the clock works in seconds) --
    @property
    def idle_reaper_sec(self) -> float:
        return self.idle_reaper_minutes * SECONDS_PER_MINUTE

    @property
    def min_billing_sec(self) -> float:
        return self.min_billing_minutes * SECONDS_PER_MINUTE

    @property
    def launch_timeout_sec(self) -> float:
        return self.launch_timeout_minutes * SECONDS_PER_MINUTE

    @property
    def capacity_burst_sec(self) -> float:
        return self.capacity_burst_minutes * SECONDS_PER_MINUTE

    @property
    def capacity_retry_sec(self) -> float:
        return self.capacity_retry_minutes * SECONDS_PER_MINUTE

    @property
    def interruptible_notice_sec(self) -> float:
        return self.interruptible_notice_minutes * SECONDS_PER_MINUTE

    @classmethod
    def from_env(cls, environ: Dict[str, str] | None = None) -> "Config":
        """Build a Config from environment variables (12-factor).

        Each field ``foo_bar`` is read from ``BROKER_FOO_BAR`` if present, using
        the field's declared type. Unknown env vars are ignored.
        """
        environ = environ if environ is not None else dict(os.environ)
        kwargs: Dict[str, object] = {}
        for f in fields(cls):
            key = f"BROKER_{f.name.upper()}"
            if key not in environ:
                continue
            raw = environ[key]
            if f.type == "bool" or f.type is bool:
                kwargs[f.name] = raw.strip().lower() in ("1", "true", "yes", "on")
            elif f.type == "int" or f.type is int:
                kwargs[f.name] = int(raw)
            elif f.type == "float" or f.type is float:
                kwargs[f.name] = float(raw)
            else:
                kwargs[f.name] = raw
        return cls(**kwargs)  # type: ignore[arg-type]
