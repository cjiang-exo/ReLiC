""" 
Original design of PyTransit and LDTk will interpolate the PHOENIX profiles twice: 
first using RBF to generate regular grids when initializing the LDTk filters, 
then using trilinear interpolation in light curve modeling.
This patch enables interpolating the native PHOENIX grids only once, avoiding the loss of interpolation precision.
"""

import numpy as np
from exoiris import TSData, TSDataGroup
from exoiris.ldtkld import LDTkLD
from ldtk import BoxcarFilter, TabulatedFilter
from ldtk.core import LOGG_POINTS, TEFF_POINTS, Z_POINTS, a_lims
from ldtk.ldtk import LDPSet, LDPSetCreator
from ldtk.rbf import RBFProfileInterpolator
from pytransit.models.ldmodel import LDModel
from pytransit.models.numba.ldtkldm import integrate_profiles_set
from scipy.interpolate import interp1d

from .ldtk_patch import _integrate_filters


def stellar_grid_limits(priors, star):
    """Bracket each stellar prior with native LDTk nodes, including irregular grids."""
    limits = []
    for name, nodes in (('teff', TEFF_POINTS), ('logg', LOGG_POINTS), ('metal', Z_POINTS)):
        prior = priors.get(name)
        if prior is None:
            limits.append(a_lims(nodes, *star[name]))
            continue
        kind, a, b = prior[:3]
        if len(prior) == 4:
            raise ValueError(f'Missing upper prior bound for {name}')
        if not np.isfinite([a, b]).all():
            raise ValueError(f'Non-finite prior parameters for {name}')
        if kind == 'UP':
            lower, upper = a, b
        elif kind == 'NP':
            if b <= 0:
                raise ValueError(f'Expected a positive standard deviation for {name}')
            lower, upper = prior[3:5] if len(prior) > 3 else (-np.inf, np.inf)
            # Use LDTk's default three-sigma grid only on unbounded sides.
            if lower == -np.inf or upper == np.inf:
                default_lo, default_hi = a_lims(nodes, a, b)
                if lower == -np.inf:
                    lower = default_lo
                if upper == np.inf:
                    upper = default_hi
        else:
            raise ValueError(f'Unsupported stellar prior for {name}: {kind}')
        if not nodes[0] <= lower < upper <= nodes[-1]:
            raise ValueError(f'Invalid {name} range [{lower}, {upper}] for LDTk grid '
                             f'[{nodes[0]}, {nodes[-1]}]')
        left = nodes.searchsorted(lower, side='right') - 1
        right = nodes.searchsorted(upper)
        limits.append((nodes[left], nodes[right]))
    return limits


class _NativeProfiles(LDPSetCreator):
    """Keep the original spectra integrated over each passband."""

    def init_filters(self, filters):
        _integrate_filters(self, filters)
        self.points = np.array([(f.teff, f.logg, f.z) for f in self.client.files])
        self._itps = None

    @property
    def itps(self):
        # Only external calls to LDTk's create_profiles need individual fits.
        if self._itps is None:
            self._itps = [RBFProfileInterpolator(self.points, band) for band in self.fluxes]
        return self._itps


class DirectLDTkLD(LDTkLD):
    """ExoIris-compatible limb darkening on the original stellar model nodes."""

    def __init__(self, data, teff, logg, metal, cache=None, dataset='vis-lowres', limits=None):
        data = TSDataGroup([data]) if isinstance(data, TSData) else data
        filters = []
        self.wlslices = []
        wavelengths = []
        for dataset_data in data:
            start = len(filters)
            response = getattr(dataset_data, 'response_function', None)
            if response is not None:
                filters.append(TabulatedFilter(dataset_data.name, response[:, 0] * 1e3, response[:, 1]))
            else:
                for left, right in zip(dataset_data._wl_l_edges, dataset_data._wl_r_edges):
                    filters.append(BoxcarFilter(f'{0.5 * (left + right):08.5f}', left * 1e3, right * 1e3))
            self.wlslices.append(slice(start, len(filters)))
            wavelengths.extend(dataset_data.wavelength)
        self.wavelength = np.asarray(wavelengths)
        LDModel.__init__(self)
        self.pbs = filters
        self.npb = len(filters)
        self.sc = _NativeProfiles(teff, logg, metal, filters, cache=cache, dataset=dataset, limits=limits)
        self.dataset = dataset
        self.mu = None
        self.profiles = None

    def _init_interpolation(self, mu):
        points = self.sc.points
        # The thin-plate spline is linear in its target values. Fitting the
        # identity gives a single set of weights for every wavelength and mu.
        self._weights = RBFProfileInterpolator(points, np.eye(len(points)))
        self._bounds = (points.min(axis=0), points.max(axis=0))

        # LDTk fits one stellar limb to the mean over filters and models.
        # Only that mean is needed here, not a likelihood for every band.
        with np.errstate(divide="ignore"):
            limb = LDPSet(["mean"], self.sc.mu, self.sc.fluxes.mean(axis=0, keepdims=True),
                          likelihood="diagonal")
        native = self.sc.fluxes[:, :, limb._limb_i:]
        self.profiles = np.ascontiguousarray(native.transpose(1, 0, 2)).reshape(len(points), -1)
        self._spline = interp1d(limb._mu, np.eye(len(limb._mu)), kind="cubic")
        self._set_mu(mu)

    def _set_mu(self, mu):
        self._resampling = self._spline(mu)
        self.mu = np.array(mu, copy=True)
        self.nmu = self.mu.size

    def __call__(self, mu, x):
        """Return intensity and disk integral for one star or a batch of stars."""
        if self.mu is None:
            self._init_interpolation(mu)
        elif not np.array_equal(self.mu, mu):
            self._set_mu(mu)

        x = np.atleast_2d(x)
        if x.ndim == 3:
            x = x[:, 0, :]
        if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
            raise ValueError("Expected finite stellar parameters (teff, logg, metal).")
        # Preserve PyTransit's behaviour at the stellar grid boundaries.
        weights = self._weights(np.clip(x, *self._bounds))
        intensities = (weights @ self.profiles).reshape(len(x), self.npb, -1)
        profiles = intensities @ self._resampling
        return profiles, integrate_profiles_set(self.mu, profiles)
