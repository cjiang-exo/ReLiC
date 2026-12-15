"""Single-process line-by-line wavelength blocks."""
import numpy as np
from petitRADTRANS.radtrans import Radtrans
from .utils import PhotometricDownsampler


def observing_windows(datasets):
    """Keep the same outer support as the two downsamplers, plus grid padding."""
    windows = []
    for data in datasets:
        if hasattr(data, "response_function"):
            lo, hi = PhotometricDownsampler.window(data.response_function)
        else:
            widths = data._wl_r_edges - data._wl_l_edges
            lo = data.wavelength[0] - widths[0]
            hi = data.wavelength[-1] + widths[-1]
        if not 0 < lo < hi:
            raise ValueError("Invalid wavelength window. Specify wavelength_bounds_micron manually.")
        windows.append((lo * 0.999, hi * 1.001))
    merged = []
    for lo, hi in sorted(windows):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return merged


def make_radtrans(config, **kwargs):
    """Use eight mapped blocks per LBL window for all built-in transmission models."""
    if kwargs["line_opacity_mode"] != "lbl" or not kwargs["line_species"]:
        return Radtrans(**kwargs)
    from .mapped_lbl import MappedRadtrans
    return _build_blocks(config, 8, MappedRadtrans, **kwargs)


def _build_blocks(config, n, backend, **kwargs):
    if type(n) is not int or n < 1:
        raise ValueError("Block count must be a positive integer")
    windows = config.get("_windows_micron") or [kwargs["wavelength_boundaries"]]
    if n == 1 and len(windows) == 1:
        return backend(**kwargs)
    return ChunkedRadtrans(windows, n, kwargs, backend)


class ChunkedRadtrans:
    """Subset of the Radtrans interface used by RELIC transmission models."""

    def __init__(self, windows, n, kwargs, backend):
        self.blocks = []
        grids = []
        for lo, hi in windows:
            edges = np.geomspace(lo, hi, n + 1)
            for i, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
                rt = backend(**{**kwargs, "wavelength_boundaries": [left, right]},
                              line_by_line_opacity_sampling=1)
                grid = rt.get_wavelengths()
                # pRT includes bracketing points. Keep outer endpoints and
                # assign each internal boundary sample to exactly one block.
                start = grid.searchsorted(left * 1e-4) if i else 0
                stop = grid.searchsorted(right * 1e-4) if i < n - 1 else grid.size
                if start >= stop or (i and (not start or grid[start-1] != grids[-1][-1])):
                    raise ValueError("Incompatible LBL grids at wavelength block boundary")
                grids.append(grid[start:stop])
                self.blocks.append((rt, slice(start, stop)))
        self._line_species = self.blocks[0][0]._line_species
        self.grid = np.concatenate(grids)
        if np.any(np.diff(self.grid) <= 0):
            raise ValueError("Overlapping wavelength blocks")

    def get_wavelengths(self):
        return self.grid

    def calculate_transit_radii(self, **kwargs):
        radii, contributions = [], []
        for rt, keep in self.blocks:
            _, radius, extra = rt.calculate_transit_radii(**kwargs)
            radii.append(radius[keep])
            if kwargs.get("return_contribution"):
                contributions.append(extra["transmission_contribution"][..., keep])
        outputs = {}
        if contributions:
            outputs["transmission_contribution"] = np.concatenate(contributions, axis=-1)
        return self.grid, np.concatenate(radii), outputs
