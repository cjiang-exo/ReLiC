import multiprocessing as mp
import os
import time
import warnings
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import dill
import numpy as np
from pytransit.param.parameter import ParameterSet
from tqdm import tqdm

from ._pool_arrays import array_loader, shared_inputs


_objective = None


def _report_memory(stage, pool=None):
    """Optional Linux snapshots, outside the per-likelihood hot path."""
    if os.getenv("RELIC_POOL_STATS") != "1":
        return
    pids = [os.getpid()]
    if pool is not None:
        pids.extend(p.pid for p in pool._pool if p.is_alive())
    try:
        totals = np.zeros(3)
        for pid in pids:
            lines = Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines()
            fields = {line.split(":")[0]: int(line.split()[1]) for line in lines[1:]}
            totals += [fields["Rss"], fields["Pss"],
                       fields["Private_Clean"] + fields["Private_Dirty"]]
        rss, pss, uss = totals / 1024
        print(f"RELIC {stage} ({len(pids)} processes) RSS={rss:.1f} "
              f"PSS={pss:.1f} USS={uss:.1f} MiB", flush=True)
    except (OSError, KeyError, ValueError) as exc:
        warnings.warn(f"Pool memory statistics unavailable: {exc}")


def evaluate(vector):
    """Top-level callable so the task queue never serializes the fitted model."""
    if _objective is None:
        raise RuntimeError("evaluate requires an active RELIC pool")
    return _objective(vector)


@contextmanager
def worker_pool(objective, workers):
    """Yield a spawn pool, or None for a single worker."""
    global _objective
    if type(workers) is not int or workers < 1:
        raise ValueError("npools must be a positive integer")
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    if available and workers > available:
        warnings.warn(f"Requested {workers} workers with only {available} CPUs available")
    # Forking a process after JAX has started its thread pools can deadlock.
    previous, _objective = _objective, objective
    try:
        _report_memory("before pool")
        if workers == 1:
            yield None
            return
        ctx = mp.get_context("spawn")
        # Pool holds its initargs for the lifetime of the pool. Pass a path,
        # never a multi-GiB pickle. Keep it available for replacement workers.
        root = os.getenv("RELIC_POOL_DIR") or os.getenv("TMPDIR")
        if not root and os.access("/var/tmp", os.W_OK | os.X_OK):
            root = "/var/tmp"
        with TemporaryDirectory(prefix="relic-pool-", dir=root) as folder:
            path = Path(folder) / "objective.pkl"
            target = _worker_objective(objective)
            with shared_inputs(target, path.parent) as persistent_id:
                with path.open("wb") as stream:
                    _serialize(target, stream, persistent_id)
                _report_memory("after serialization")
                with ctx.Pool(workers, initializer=_init_worker, initargs=(path,)) as pool:
                    try:
                        yield pool
                    finally:
                        _report_memory("before shutdown", pool)
    finally:
        _objective = previous


def _worker_objective(objective):
    # Send only the fitted likelihood. Relic also owns open HDF5 input files.
    from .core import Relic
    method = getattr(objective, "__func__", None)
    if method is Relic.lnlikelihood_ns:
        return objective.__self__.exoiris._tsa.lnlikelihood_ns
    if method is Relic.lnposterior_mcmc:
        return objective.__self__.exoiris._tsa.lnposterior
    return objective


def _serialize(objective, stream, persistent_id):
    # ParameterSet.extend checks frozen before pickle normally restores it.
    def save_parameters(pickler, params):
        pickler.save_reduce(ParameterSet, (list(params),), state=vars(params), obj=params)

    pickler = dill.Pickler(stream)
    pickler.persistent_id = persistent_id
    pickler.dispatch = pickler.dispatch.copy()
    pickler.dispatch[ParameterSet] = save_parameters
    pickler.dump(objective)


def _init_worker(path):
    global _objective
    try:
        with path.open("rb") as stream:
            reader = dill.Unpickler(stream)
            reader.persistent_load = array_loader(path.parent)
            _objective = reader.load()
    except Exception as exc:
        # An initializer exception would make Pool spawn replacements forever.
        # Return the failure to the parent via the normal task result instead.
        message = f"Cannot load ReLiC worker model from {path}: {exc}"

        def failed(vector):
            raise RuntimeError(message)

        _objective = failed
        return
    _report_memory(f"worker {os.getpid()} initialized")


def fit_white(relic):
    settings = relic.cfg["SAMPLER"]
    workers = settings["npools"]
    white = relic.exoiris._wa
    # Compile the white-light kernels in the parent as well.
    white.lnposterior(white.ps.sample_from_prior(1)[0])
    interval = tqdm.monitor_interval
    try:
        tqdm.monitor_interval = 0
        with worker_pool(white.lnposterior, workers) as pool:
            relic.fit_white(pool=pool, lnpost=evaluate)
            # Do not keep a closed pool or its bound map in the fitted model.
            white.de.pool = None
            white.de.map = map
    finally:
        tqdm.monitor_interval = interval


@contextmanager
def likelihood_pool(relic):
    """Warm the final masked likelihood once in the parent."""
    settings = relic.cfg["SAMPLER"]
    rng = np.random.default_rng(42)
    for _ in range(5):
        pv = relic.prior_transform(rng.uniform(.25, .75, len(relic.exoiris.ps)))
        value = relic.lnlikelihood_ns(pv)
        if np.isfinite(value) and value > -1e99:
            break
    else:
        raise RuntimeError("No valid likelihood in five parent warm-up calls")
    print(f"Likelihood pool size {settings['npools']}, parent log L = {value:.8g}", flush=True)
    with worker_pool(relic.lnlikelihood_ns, settings["npools"]) as pool:
        yield pool


class _StaggeredPool:
    """Space out the first wave of likelihood submissions in each batch."""

    def __init__(self, pool, workers, delay):
        self.pool = pool
        self.size = workers
        self.delay = delay

    def map(self, func, items):
        items = list(items)
        if len(items) < self.size:
            return self.pool.map(func, items)

        jobs = []
        for i, item in enumerate(items):
            if 0 < i < self.size:
                time.sleep(self.delay)
            jobs.append(self.pool.apply_async(func, (item,)))
        # Nautilus pairs likelihoods with points in submission order.
        return [job.get() for job in jobs]


def run(relic):
    """Run the configured sampler using spawn workers."""
    settings = relic.cfg["SAMPLER"]
    if settings["method"] == "nautilus":
        delay = settings.get("stagger_delay", 0)
        if type(delay) not in (int, float) or not np.isfinite(delay) or delay < 0:
            raise ValueError("stagger_delay must be a finite, non-negative number of seconds")
        with likelihood_pool(relic) as pool:
            if pool is not None and delay > 0:
                # Nautilus accepts separate maps for likelihood and sampler work.
                pool = (_StaggeredPool(pool, settings["npools"], delay), pool)
            return relic.run_nautilus(prior=relic.prior_transform, loglikelihood=evaluate, pool=pool)
    if settings["method"] == "emcee":
        with worker_pool(relic.lnposterior_mcmc, settings["npools"]) as pool:
            relic.run_de(niter=settings["niter_de"], npop=settings["nwalkers"],
                         lnpost=evaluate, pool=pool)
            return relic.run_mcmc(niter=settings["niter_mcmc"], lnpost=evaluate, pool=pool)
    raise ValueError(f"Unsupported sampler method: {settings['method']!r}")
