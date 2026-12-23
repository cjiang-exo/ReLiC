"""Single-process line-by-line wavelength blocks."""
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import jax.numpy as jnp
from jax import lax
from petitRADTRANS.radtrans_core.radiative_transfer_core import compute_transit_radii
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
    """Use eight blocks per LBL window for all built-in transmission models."""
    kwargs.setdefault("scattering_in_emission", False)
    if kwargs["line_opacity_mode"] != "lbl" or not kwargs["line_species"]:
        return Radtrans(**kwargs)
    return _build_blocks(config, 8, Radtrans, **kwargs)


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
        inventory = set()
        for lo, hi in windows:
            edges = np.geomspace(lo, hi, n + 1)
            for i, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
                options = dict(kwargs, wavelength_boundaries=[left, right],
                               line_by_line_opacity_sampling=1)
                # pRT prints the same opacity inventory for every LBL block.
                output = StringIO()
                try:
                    with redirect_stdout(output):
                        rt = backend(**options)
                except Exception:
                    print(output.getvalue(), end="")
                    raise
                for line in output.getvalue().splitlines(keepends=True):
                    if line not in inventory:
                        print(line, end="")
                    if "opacities" in line and line.lstrip().startswith(("Loading ", "Successfully loaded ")):
                        inventory.add(line)
                grid = np.asarray(rt.get_wavelengths())
                # pRT 4 brackets the right edge only. Drop the shared
                # sample using the actual grid, avoiding float32 edge rounding.
                start = grid.searchsorted(grids[-1][-1], side="right") if i else 0
                stop = grid.size
                if start >= stop:
                    raise ValueError("Incompatible LBL grids at wavelength block boundary")
                grids.append(grid[start:stop])
                self.blocks.append((rt, slice(start, stop)))
        self.line_species = self.blocks[0][0].line_species
        self.grid = np.concatenate(grids)
        if np.any(np.diff(self.grid) <= 0):
            raise ValueError("Overlapping wavelength blocks")

    def get_wavelengths(self):
        return self.grid

    def calculate_transit_radii(self, **kwargs):
        radii, contributions = [], []
        for rt, keep in self.blocks:
            _, radius, extra = transit_radii(rt, **kwargs)
            radii.append(radius[keep])
            if kwargs.get("return_contribution"):
                contributions.append(extra["transmission_contribution"][..., keep])
        outputs = {}
        if contributions:
            outputs["transmission_contribution"] = np.concatenate(contributions, axis=-1)
        return self.grid, np.concatenate(radii), outputs


def transit_radii(rt, **kwargs):
    wavelengths, radii, extra = rt.calculate_transit_radii(**kwargs)
    if kwargs.get("return_contribution") and not isinstance(rt, ChunkedRadtrans):
        contribution = np.array(extra["transmission_contribution"])
        bad = ~np.isfinite(contribution).all(axis=0)
        if bad.any():
            contribution[:, bad] = _recompute_contributions(rt, kwargs, bad)
            extra["transmission_contribution"] = contribution
    return wavelengths, radii, extra


def _recompute_contributions(rt, kwargs, bad):
    """Avoid subtracting nearly equal, enormous optical depths in opaque layers.

    pRT 4.0.0rc1 can overflow exp(-tau) in its leave-one-out calculation.
    Recompute only affected columns, removing each layer before integration.
    As in pRT, contributions refer to the cloudy component before blending.
    """
    _, _, data = rt.calculate_transit_radii(
        **dict(kwargs, return_contribution=False, return_opacities=True))
    gas = data["opacities"][:, bad, :, :]
    if rt.line_opacity_mode == "lbl":
        gas = gas[:, :, :1, :]  # pRT stores summed LBL opacity in slot zero.
    scattering = data["continuum_opacities_scattering"][bad, :]

    def area(opacity, continuum):
        radius, _ = compute_transit_radii(
            opacity, continuum, rt.pressures * 1e-6, kwargs["temperatures"],
            rt.lines_loaded_opacities["weights_gauss"], kwargs["mean_molar_masses"],
            kwargs["reference_gravity"], kwargs["reference_pressure"], kwargs["planet_radius"])
        return radius ** 2

    def omit(i):
        return area(gas.at[..., i].set(0), scattering.at[..., i].set(0))

    raw = area(gas, scattering) - lax.map(omit, jnp.arange(gas.shape[-1]))
    total = raw.sum(axis=0)
    return jnp.where(total == 0, 0., raw / total)
