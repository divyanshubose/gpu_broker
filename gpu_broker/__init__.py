"""GPU Job Broker — a shared service that places ML jobs on rented GPU nodes.

The package is split into small, independently testable pieces:

* :mod:`gpu_broker.clock`      — a deterministic, event-driven virtual clock.
* :mod:`gpu_broker.models`     — the data types (jobs, nodes) and their states.
* :mod:`gpu_broker.config`     — all tunable knobs and the cloud price list.
* :mod:`gpu_broker.provider`   — a fake cloud provider (launch/terminate, delays,
                                 failures, billing) that mimics the real one.
* :mod:`gpu_broker.scheduler`  — placement + fairness *policy* (pure functions).
* :mod:`gpu_broker.broker`     — the service core that ties it all together.

Nothing here does real sleeps or real I/O: time is simulated, so a week of
traffic replays in seconds.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
