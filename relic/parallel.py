from contextlib import contextmanager
import dill
from io import BytesIO
from pytransit.param.parameter import ParameterSet
import multiprocessing as mp
import os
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
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    if available and workers > available:
        warnings.warn(f"Requested {workers} workers with only {available} CPUs available")
    # Forking a process after JAX has started its thread pools can deadlock.
    ctx = mp.get_context("spawn")
    previous, _objective = _objective, objective
    try:
        with ctx.Pool(workers, initializer=_init_worker, initargs=(_serialize(objective),),
                      maxtasksperchild=recycle or None) as pool:
            yield pool
    finally:
        _objective = previous


def _serialize(objective):
    # ParameterSet.extend checks frozen before pickle normally restores it.
    def save_parameters(pickler, params):
        pickler.save_reduce(ParameterSet, (list(params),), state=vars(params), obj=params)

    # Send only the fitted likelihood. Relic also owns open HDF5 input files.
    from .core import Relic
    method = getattr(objective, "__func__", None)
    if method is Relic.lnlikelihood_ns:
        objective = objective.__self__.exoiris._tsa.lnlikelihood_ns
    elif method is Relic.lnposterior_mcmc:
        objective = objective.__self__.exoiris._tsa.lnposterior

    stream = BytesIO()
    pickler = dill.Pickler(stream)
    pickler.dispatch = pickler.dispatch.copy()
    pickler.dispatch[ParameterSet] = save_parameters
    pickler.dump(objective)
    return stream.getvalue()


def _init_worker(payload):
    global _objective
    _objective = dill.loads(payload)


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
    print(f"Starting {settings['npools']} spawn workers, parent log L = {value:.8g}", flush=True)
    with worker_pool(relic.lnlikelihood_ns, settings["npools"],
                     settings.get("maxtasksperchild", 0)) as pool:
        yield pool


def run(relic):
    """Run the configured sampler using spawn workers."""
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
