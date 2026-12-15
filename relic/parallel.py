"""Linux single-host retrieval pools. Import numerical libraries with one thread."""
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


def fit_white_parallel(model):
    # A tqdm monitor thread started by DE must not survive into the second fork.
    settings = model.cfg["SAMPLER"]
    workers = settings["npools"]
    white = model.exoiris._wa
    # Compile the white-light kernels before forking as well.
    white.lnposterior(white.ps.sample_from_prior(1)[0])
    interval = tqdm.monitor_interval
    try:
        tqdm.monitor_interval = 0
        with worker_pool(white.lnposterior, workers) as pool:
            model.fit_white(pool=pool, lnpost=evaluate)
    finally:
        tqdm.monitor_interval = interval


@contextmanager
def likelihood_pool(model):
    """Warm the final masked likelihood once in the parent, then share its pages."""
    settings = model.cfg["SAMPLER"]
    rng = np.random.default_rng(42)
    for _ in range(5):
        pv = model.prior_transform(rng.uniform(.25, .75, len(model.exoiris.ps)))
        value = model.lnlikelihood_ns(pv)
        if np.isfinite(value) and value > -1e99:
            break
    else:
        raise RuntimeError("No valid likelihood in five parent warm-up calls")
    print(f"Starting {settings['npools']} fork workers, parent log L = {value:.8g}", flush=True)
    with worker_pool(model.lnlikelihood_ns, settings["npools"],
                     settings.get("maxtasksperchild", 0)) as pool:
        yield pool


def run_parallel(model):
    """Fit white light, refresh the shared model, and run nested sampling."""
    if model.cfg["SAMPLER"]["method"] != "nautilus":
        raise ValueError("run_parallel requires the nautilus sampler")
    fit_white_parallel(model)
    model.run_test(3)
    with likelihood_pool(model) as pool:
        return model.run_nautilus(prior=model.prior_transform, loglikelihood=evaluate, pool=pool)


def run_mcmc_parallel(model):
    """Fit white light, optimize, and sample MCMC using shared fork workers."""
    settings = model.cfg["SAMPLER"]
    if settings["method"] != "emcee":
        raise ValueError("run_mcmc_parallel requires the emcee sampler")
    fit_white_parallel(model)
    model.run_test(3)
    with worker_pool(model.lnposterior_mcmc, settings["npools"],
                     settings.get("maxtasksperchild", 0)) as pool:
        model.run_de(niter=settings["niter_de"], npop=settings["nwalkers"],
                     lnpost=evaluate, pool=pool)
        model.run_mcmc(niter=settings["niter_mcmc"], lnpost=evaluate, pool=pool)
