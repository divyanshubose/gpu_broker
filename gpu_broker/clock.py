"""A deterministic, event-driven virtual clock.

Why a virtual clock?
--------------------
The brief requires that the service never does real ``sleep`` calls and that a
week of traffic can be replayed "in seconds". The whole system therefore runs
on *simulated* time measured in **seconds since an arbitrary origin** (a plain
``float``). Code never reads the wall clock directly; it asks this object for
``now`` and schedules future work with :meth:`SimClock.after` / :meth:`SimClock.at`.

How it works
------------
Internally this is a classic discrete-event simulator: a min-heap of
``(time, seq, callback)`` entries. Advancing the clock means popping every entry
whose time has arrived (in time order, ties broken by insertion order so runs
are reproducible) and invoking its callback. Callbacks may schedule further
events, which is exactly how a node "becoming ready 5 minutes from now" or a job
"finishing in 42 minutes" is modelled.

The same clock backs both modes of operation:

* **Replay / tests** drain the queue as fast as the CPU allows
  (:meth:`run_until_idle`) — this is what makes a week collapse into seconds.
* **The live HTTP service** advances the clock in small steps from a background
  ticker (see the API layer), so demos progress on their own.

Cancellation is lazy: cancelled handles stay on the heap but are skipped when
popped. That keeps scheduling O(log n) and avoids re-heapifying.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Set, Tuple


@dataclass(order=True)
class _Event:
    time: float
    seq: int
    callback: Callable[[], None] = field(compare=False)


class EventHandle:
    """Opaque handle returned by :meth:`SimClock.at`; pass to :meth:`SimClock.cancel`."""

    __slots__ = ("seq",)

    def __init__(self, seq: int) -> None:
        self.seq = seq


class SimClock:
    """A virtual clock driven by a heap of scheduled callbacks."""

    def __init__(self, start: float = 0.0) -> None:
        self._now: float = float(start)
        self._heap: List[_Event] = []
        self._seq = itertools.count()
        self._cancelled: Set[int] = set()

    # -- reading time ----------------------------------------------------
    @property
    def now(self) -> float:
        """Current virtual time, in seconds since the origin."""
        return self._now

    # -- scheduling ------------------------------------------------------
    def at(self, time: float, callback: Callable[[], None]) -> EventHandle:
        """Schedule ``callback`` to run when virtual time reaches ``time``.

        Scheduling in the past is clamped to "now" so the callback still fires
        on the next advance rather than being silently lost.
        """
        if time < self._now:
            time = self._now
        seq = next(self._seq)
        heapq.heappush(self._heap, _Event(time, seq, callback))
        return EventHandle(seq)

    def after(self, delay: float, callback: Callable[[], None]) -> EventHandle:
        """Schedule ``callback`` ``delay`` seconds from now."""
        return self.at(self._now + max(0.0, delay), callback)

    def cancel(self, handle: Optional[EventHandle]) -> None:
        """Cancel a previously scheduled callback. Safe to call with ``None``."""
        if handle is not None:
            self._cancelled.add(handle.seq)

    # -- advancing -------------------------------------------------------
    def advance_to(self, time: float) -> None:
        """Run every event due at or before ``time``, then set ``now`` to ``time``.

        Events run in (time, insertion-order) order. A callback may enqueue new
        events; if they fall at or before ``time`` they run in this same call.
        """
        if time < self._now:
            return
        while self._heap and self._heap[0].time <= time:
            event = heapq.heappop(self._heap)
            if event.seq in self._cancelled:
                self._cancelled.discard(event.seq)
                continue
            self._now = event.time
            event.callback()
        self._now = time

    def advance(self, delta: float) -> None:
        """Advance the clock by ``delta`` seconds."""
        self.advance_to(self._now + max(0.0, delta))

    def run_until_idle(self, max_time: Optional[float] = None) -> None:
        """Drain the queue, running every pending event in order.

        This is the engine of replay: it fast-forwards through all scheduled
        work with no real waiting. ``max_time`` optionally caps how far the
        clock may run (events beyond it are left pending).
        """
        while self._heap:
            nxt = self._next_live_time()
            if nxt is None:
                break
            if max_time is not None and nxt > max_time:
                self._now = max_time
                return
            self.advance_to(nxt)

    def _next_live_time(self) -> Optional[float]:
        """Peek at the time of the next non-cancelled event, discarding dead ones."""
        while self._heap and self._heap[0].seq in self._cancelled:
            dead = heapq.heappop(self._heap)
            self._cancelled.discard(dead.seq)
        return self._heap[0].time if self._heap else None

    @property
    def pending(self) -> int:
        """Number of events still on the heap (includes not-yet-reaped cancellations)."""
        return len(self._heap)
