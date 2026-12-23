"""The core budget: how many processor cores breathlab may use (dev log R8).

One budget per installation, shared by the analyses that run at the same time. Every
place that computes in parallel takes its number from here:

- the worker gives each job ``budget // parallel_jobs`` cores (its *share*) through
  ``BREATHLAB_CPUS``;
- inside a job, ``n_jobs`` of a step maps to the share (:func:`n_jobs`), joblib workers
  get ``share // workers`` threads of the numeric libraries each (:func:`parallel`), and
  the job's main process at most the share (:func:`limit_main_threads`).

Technical values: they change how long a run takes, never its numbers.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from breathlab import settings_store

ENV_CPUS = "BREATHLAB_CPUS"
KEY_CPUS = "cpus"
KEY_JOBS = "parallel_jobs"
DEFAULT_PARALLEL_JOBS = 1


def machine_cores() -> int:
    """Cores this process may use (CPU affinity and container limits respected)."""
    from joblib import cpu_count

    return max(1, int(cpu_count() or 1))


def default_budget() -> int:
    # NEW: technical default, user decision 2026-11-30 (dev log R8): every core but one,
    # so the computer stays usable during a run
    return max(1, machine_cores() - 1)


def _whole(value: Any) -> int | None:
    """A whole number >= 1 from a setting or an environment variable, else None."""
    if isinstance(value, bool):
        return None
    try:
        n = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return n if n >= 1 else None


def _within(n: int) -> int:
    return max(1, min(n, machine_cores()))


def stored_budget() -> int | None:
    """The budget set for this installation (None: the default)."""
    return _whole(settings_store.read().get(KEY_CPUS))


def budget_and_source() -> tuple[int, str]:
    """The budget of this process and where it comes from: ``environment``
    (``BREATHLAB_CPUS``, set by the worker for a job or by hand), ``setting`` or
    ``default``."""
    wanted = _whole(os.environ.get(ENV_CPUS, ""))
    if wanted is not None:
        return _within(wanted), "environment"
    stored = stored_budget()
    if stored is not None:
        return _within(stored), "setting"
    return default_budget(), "default"


def budget() -> int:
    return budget_and_source()[0]


def stored_parallel_jobs() -> int | None:
    return _whole(settings_store.read().get(KEY_JOBS))


def parallel_jobs() -> int:
    """Analyses that may run at the same time (at most one per core of the budget)."""
    return max(1, min(stored_parallel_jobs() or DEFAULT_PARALLEL_JOBS, budget()))


def share(total: int | None = None, jobs: int | None = None) -> int:
    """Cores of one running analysis: the budget divided by the analyses at the same
    time, at least one."""
    total = budget() if total is None else total
    jobs = parallel_jobs() if jobs is None else jobs
    return max(1, total // max(1, jobs))


def set_budget(n: int | None) -> bool:
    """Store the budget of this installation (None: back to the default)."""
    return settings_store.write(KEY_CPUS, None if n is None else _within(n))


def set_parallel_jobs(n: int | None) -> bool:
    """Store the analyses at the same time (None: back to the default)."""
    return settings_store.write(KEY_JOBS, None if n is None else max(1, int(n)))


def n_jobs(requested: int) -> int:
    """Worker processes for a step's ``n_jobs``: negative or 0 (-1: "all cores") gives
    the budget of this process, a positive number at most the budget."""
    available = budget()
    return available if requested < 1 else min(requested, available)


def parallel(n_workers: int, **kwargs: Any) -> Any:
    """``joblib.Parallel`` with ``n_workers`` processes whose numeric libraries use at
    most ``budget // n_workers`` threads each, so workers times threads stay within the
    budget (joblib alone divides the cores of the computer)."""
    from joblib import Parallel, parallel_config

    n_workers = max(1, n_workers)
    with parallel_config(backend="loky", inner_max_num_threads=max(1, budget() // n_workers)):
        return Parallel(n_jobs=n_workers, **kwargs)  # the limit is taken over here


@contextmanager
def limit_main_threads() -> Iterator[None]:
    """Threads of the numeric libraries in this process at most the budget (the steps
    that compute without joblib workers)."""
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=budget()):
        yield


def describe() -> dict[str, Any]:
    """What a run records about its resources (technical, for reading run times)."""
    total, source = budget_and_source()
    return {"machine_cores": machine_cores(), "budget": total, "budget_source": source}
