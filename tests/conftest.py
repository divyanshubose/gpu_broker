"""Shared test fixtures.

Tests use :class:`ScriptedProvider`, a FakeProvider whose random decisions are
replaced with fixed, scriptable ones. That makes every scenario explicit: a test
says "the next launch fails" instead of hunting for a lucky RNG seed.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gpu_broker.broker import Broker  # noqa: E402
from gpu_broker.clock import SimClock  # noqa: E402
from gpu_broker.config import Config  # noqa: E402
from gpu_broker.provider import FakeProvider  # noqa: E402

MIN = 60.0
READY_DELAY = 5 * MIN


class ScriptedProvider(FakeProvider):
    """Deterministic provider: nodes are ready after exactly 5 minutes.

    Knobs for tests:
      * ``fail_next_launches`` — the next N launches raise CapacityUnavailable.
      * ``never_ready_next``   — the next N launches never become ready.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fail_next_launches = 0
        self.never_ready_next = 0

    def _capacity_available(self, node_type, interruptible):
        if self.fail_next_launches > 0:
            self.fail_next_launches -= 1
            return False
        return True

    def _ready_delay_sec(self):
        return READY_DELAY

    def _decide_never_ready(self):
        if self.never_ready_next > 0:
            self.never_ready_next -= 1
            return True
        return False

    def _decide_reclaim_delay_sec(self):
        return None


@pytest.fixture
def make_broker():
    def _make(**config_overrides) -> Broker:
        config = Config(**config_overrides)
        clock = SimClock()
        provider = ScriptedProvider(clock, config)
        return Broker(config=config, clock=clock, provider=provider)

    return _make
