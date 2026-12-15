from contextlib import contextmanager
import gc
import multiprocessing as mp
import os
import sys
import threading
import warnings

import numpy as np
from tqdm import tqdm


_objective = None


def evaluate(vector):
    """Top-level callable so the task queue never serializes the fitted model."""
    if _objective is None:
        raise RuntimeError("evaluate requires an active RELIC pool")
    return _objective(vector)


@contextmanager
def worker_pool(objective, workers, recycle=0):
    """Share the objective with workers and PyTransit's serial initial population."""
    global _objective
    if type(workers) is not int or workers < 1:
        raise ValueError("npools must be a positive integer")
    if type(recycle) is not int or recycle < 0:
        raise ValueError("maxtasksperchild must be a non-negative integer")
    if sys.platform != "linux" or threading.active_count() != 1:
        raise RuntimeError("Run the fork pipeline from a single-threaded Linux script")
    available = len(os.sched_getaffinity(0))
    if workers > available:
        warnings.warn(f"Requested {workers} workers with only {available} CPUs available")
    ctx = mp.get_context("fork")
    freeze = gc.get_freeze_count() == 0
    if freeze:
        gc.collect()
        gc.freeze()
    previous, _objective = _objective, objective
    try:
        with ctx.Pool(workers, initializer=gc.enable,
                      maxtasksperchild=recycle or None) as pool:
            yield pool
    finally:
        _objective = previous
        if freeze:
            gc.unfreeze()


def fit_white(relic):
    # A tqdm monitor thread started by DE must not survive into the second fork.
    settings = relic.cfg["SAMPLER"]
    workers = settings["npools"]
    white = relic.exoiris._wa
    # Compile the white-light kernels before forking as well.
    white.lnposterior(white.ps.sample_from_prior(1)[0])
    interval = tqdm.monitor_interval
    try:
        tqdm.monitor_interval = 0
        with worker_pool(white.lnposterior, workers) as pool:
            relic.fit_white(pool=pool, lnpost=evaluate)
    finally:
        tqdm.monitor_interval = interval


@contextmanager
def likelihood_pool(relic):
    """Warm the final masked likelihood once in the parent, then share its pages."""
    settings = relic.cfg["SAMPLER"]
    rng = np.random.default_rng(42)
    for _ in range(5):
        pv = relic.prior_transform(rng.uniform(.25, .75, len(relic.exoiris.ps)))
        value = relic.lnlikelihood_ns(pv)
        if np.isfinite(value) and value > -1e99:
            break
    else:
        raise RuntimeError("No valid likelihood in five parent warm-up calls")
    print(f"Starting {settings['npools']} fork workers, parent log L = {value:.8g}", flush=True)
    with worker_pool(relic.lnlikelihood_ns, settings["npools"],
                     settings.get("maxtasksperchild", 0)) as pool:
        yield pool


def run(relic):
    """Run the configured sampler using shared fork workers."""
    settings = relic.cfg["SAMPLER"]
    if settings["method"] == "nautilus":
        with likelihood_pool(relic) as pool:
            return relic.run_nautilus(prior=relic.prior_transform, loglikelihood=evaluate, pool=pool)
    if settings["method"] == "emcee":
        with worker_pool(relic.lnposterior_mcmc, settings["npools"],
                         settings.get("maxtasksperchild", 0)) as pool:
            relic.run_de(niter=settings["niter_de"], npop=settings["nwalkers"],
                         lnpost=evaluate, pool=pool)
            return relic.run_mcmc(niter=settings["niter_mcmc"], lnpost=evaluate, pool=pool)
    raise ValueError(f"Unsupported sampler method: {settings['method']!r}")
