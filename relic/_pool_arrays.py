"""Pool-local, read-only snapshots of large, static model inputs."""
from contextlib import contextmanager
import os
import warnings

import jax
import numpy as np


_MIN_BYTES = 64 * 1024


def _static_inputs(objective):
    """Only share known immutable inputs. Solver workspaces stay private."""
    from .atmosphere import BaseAtmosphere
    from .chunks import ChunkedRadtrans, Radtrans
    from .limb_darkening import DirectLDTkLD
    from .tslpf import NewTSLPF

    model = getattr(objective, "__self__", objective)
    if isinstance(model, NewTSLPF):
        ld = getattr(model, "ldmodel", None)
        if isinstance(ld, DirectLDTkLD):
            yield ld.profiles, None
            yield ld.sc.fluxes, None
        for data in model.data:
            for name in ("fluxes", "errors", "mask", "covs"):
                yield getattr(data, name, None), None
        for ds in model.downsamplers:
            matrix = getattr(ds, "response_matrix", None)
            if matrix is not None:
                for name in ("data", "indices", "indptr"):
                    yield getattr(matrix, name, None), None
        model = model.atmos_model
    if not isinstance(model, BaseAtmosphere):
        return
    rt = getattr(model, "radtrans", None)
    blocks = rt.blocks if isinstance(rt, ChunkedRadtrans) else [(rt, None)]
    for block, _ in blocks:
        if not isinstance(block, Radtrans):
            continue
        lines = block.lines_loaded_opacities
        yield lines.get("opacity_grid_packed"), (lines, "opacity_grid_packed")
        for cia in block.cias_loaded_opacities.values():
            yield cia.get("alpha"), (cia, "alpha")


def _load(folder, key):
    filename, use_jax = key
    host = np.asarray(np.load(folder / filename, mmap_mode="r", allow_pickle=False))
    if not use_jax:
        return host
    array = jax.device_put(host, may_alias=True)
    if array.unsafe_buffer_pointer() != host.ctypes.data:
        warnings.warn("JAX copied a mapped opacity buffer; memory savings may be reduced")
    return array


def array_loader(folder):
    # Persistent IDs bypass pickle's memo. Preserve aliases in the model graph.
    cache = {}

    def load(key):
        if key not in cache:
            cache[key] = _load(folder, key)
        return cache[key]

    return load


@contextmanager
def shared_inputs(objective, folder):
    """Map opacities in the parent too, without retaining their old buffers."""
    keys = {}
    restore = []
    try:
        if os.getenv("RELIC_POOL_MMAP", "1") != "0":
            for value, slot in _static_inputs(objective):
                if not isinstance(value, (np.ndarray, jax.Array)) or value.nbytes < _MIN_BYTES:
                    continue
                if id(value) in keys or value.dtype.hasobject:
                    continue
                use_jax = isinstance(value, jax.Array)
                if use_jax and (len(value.devices()) != 1 or value.device.platform != "cpu"):
                    continue
                key = (f"input-{len(keys)}.npy", use_jax)
                np.save(folder / key[0], np.asarray(value), allow_pickle=False)
                if use_jax and slot is not None:
                    table, name = slot
                    value = table[name] = _load(folder, key)
                    restore.append(slot)
                keys[id(value)] = key
        yield lambda obj: keys.get(id(obj))
    finally:
        # Release file-backed storage before deleting the private directory.
        # Copy one block at a time, after the workers have stopped.
        for table, name in restore:
            table[name] = jax.device_put(np.array(table[name], copy=True))
