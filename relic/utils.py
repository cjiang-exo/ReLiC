import numba
from scipy.sparse import csr_matrix
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clip
from numpy import (any, array, asarray, concatenate, exp, float64, hstack,
                   int64, interp, log, log2, ndarray, round, searchsorted,
                   sqrt, sum as np_sum, zeros, zeros_like, loadtxt)
from numpy.polynomial import Chebyshev
from petitRADTRANS.radtrans_core.spectrum_utils import rebin_spectrum_bin

from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlretrieve


class PhotometricDownsampler:
    @staticmethod
    def window(response):
        response_wl, transmission = response.T
        active = np.flatnonzero(transmission >= 0.1)
        if not active.size:
            raise ValueError('Photometric response must have transmission at least 0.1.')
        first, last = active[0], active[-1]
        lower = response_wl[first]
        upper = response_wl[last]
        if first > 0:
            lower = np.interp(0.1, transmission[first - 1:first + 1], response_wl[first - 1:first + 1])
        if last < len(response_wl) - 1:
            upper = np.interp(0.1, transmission[last:last + 2][::-1], response_wl[last:last + 2][::-1])
        return lower, upper

    def __init__(self, wl_model: ndarray, response: ndarray):
        wl_model = np.asarray(wl_model)
        if (wl_model.ndim != 1 or wl_model.size < 2 or
            not np.all(np.isfinite(wl_model)) or np.any(np.diff(wl_model) <= 0)):
            raise ValueError('Atmosphere wavelengths must be finite and strictly increasing.')
        response_wl, transmission = response.T
        lower, upper = self.window(response)
        if wl_model[0] > lower or wl_model[-1] < upper:
            raise ValueError('Atmosphere wavelength grid must cover the photometric response window.')

        start = max(np.searchsorted(wl_model, lower, side='right') - 1, 0)
        end = min(np.searchsorted(wl_model, upper, side='left') + 1, wl_model.size)
        self.sl_wl = slice(start, end)
        wl_model = wl_model[self.sl_wl]
        response_grid = response_wl[(response_wl > lower) & (response_wl < upper)]
        model_grid = wl_model[(wl_model > lower) & (wl_model < upper)]
        grid = np.union1d(np.concatenate(([lower], response_grid, [upper])), model_grid)
        transmission = np.interp(grid, response_wl, transmission)
        widths = np.diff(grid)
        grid_weights = np.zeros(grid.size)
        grid_weights[:-1] += widths * (2 * transmission[:-1] + transmission[1:]) / 6
        grid_weights[1:] += widths * (transmission[:-1] + 2 * transmission[1:]) / 6
        indices = np.clip(np.searchsorted(wl_model, grid, side='right') - 1, 0, wl_model.size - 2)
        fraction = (grid - wl_model[indices]) / (wl_model[indices + 1] - wl_model[indices])
        self.weights = np.zeros(wl_model.size)
        np.add.at(self.weights, indices, grid_weights * (1 - fraction))
        np.add.at(self.weights, indices + 1, grid_weights * fraction)
        self.weights /= self.weights.sum()
        self.wl_data = asarray([np.dot(self.weights, wl_model)])
        self.wl_binwidths = asarray([grid_weights.sum() / np.max(transmission)])

    def convolve_and_rebin(self, model_flux: ndarray):
        return np.array([np.dot(self.weights, model_flux[self.sl_wl])])


class SpectrumDownsampler:
    def __init__(self, wl_model: ndarray, wl_data: ndarray, wl_binwidths: ndarray, spec_resolving_power_file: str | None = None, n_sigma=3, *, sparse=False):
        """ 
        Parameters
        ----------
        wl_model : ndarray (1D, float64)
            Wavelength array of the high-resolution model spectrum.
        wl_data : ndarray (1D, float64)
            Wavelength array of the observed spectra (concatenated and sorted).
        wl_binwidths : ndarray (1D, float64)
            Wavelength bin widths of the observed spectra.
        spec_resolving_power_file : str | None
            Path to the file containing the instrument resolving power at each wavelength in wl_data.
        n_sigma : float
            Number of standard deviations to include in the Gaussian kernel for convolution.
        sparse : bool
            Precompute the combined instrument and bin response for repeated evaluations.
        """

        _minwl         = wl_data[0] - wl_binwidths[0]
        _maxwl         = wl_data[-1] + wl_binwidths[-1]
        start          = searchsorted(wl_model, _minwl, side='left')
        end            = min(searchsorted(wl_model, _maxwl, side='right') + 1, len(wl_model))
        self.sl_wl     = slice(start, end) 

        self.wl_model_trim = asarray(wl_model[self.sl_wl])
        self.wl_data       = asarray(wl_data)
        self.wl_binwidths  = asarray(wl_binwidths)

        self.convolved_flux = zeros_like(self.wl_model_trim, dtype=float64)
        self.rebinned_flux  = zeros_like(self.wl_data, dtype=float64)

        self.response_matrix = None
        if sparse:
            self._convolve = bool(spec_resolving_power_file)
            self._sigma = None
            if self._convolve:
                wl, rp = loadtxt(spec_resolving_power_file).T
                self.rp_model = interp(self.wl_model_trim, wl, rp)
                self._sigma = self.wl_model_trim / self.rp_model / (2 * sqrt(2 * log(2)))
            self._n_sigma = n_sigma
            self.response_matrix = self._build_response()
        elif not spec_resolving_power_file:  # no convolution, just rebinning
            self._convolve = False
        else:  # precompute convolution kernels
            self._convolve = True

            _wl, _rp = loadtxt(spec_resolving_power_file).T
            self.rp_model = interp(self.wl_model_trim, _wl, _rp)

            sigmawls = self.wl_model_trim / self.rp_model / (2 * sqrt(2 * log(2)))
            half_widths = n_sigma * sigmawls

            n_wl                = len(self.wl_model_trim)
            self.slice_starts   = zeros(n_wl, dtype=int64)
            self.slice_ends     = zeros(n_wl, dtype=int64)
            self.kernel_offsets = zeros(n_wl + 1, dtype=int64)
            
            kernel_list         = []
            for i, (wl, hw, sigma) in enumerate(
                zip(self.wl_model_trim, half_widths, sigmawls)): 

                start  = searchsorted(self.wl_model_trim, wl - hw, side='left')
                end    = searchsorted(self.wl_model_trim, wl + hw, side='right')
                self.slice_starts[i] = start
                self.slice_ends[i] = end
                sub_wl = self.wl_model_trim[start:end] - wl
                kernel = exp(-0.5 * (sub_wl / sigma) ** 2)
                kernel /= kernel.sum()
                kernel_list.append(kernel)

                len_kernel = end - start
                self.kernel_offsets[i + 1] = self.kernel_offsets[i] + len_kernel

            self.kernels_flat = concatenate(kernel_list).astype(float64)

    def _kernel(self, i):
        x = self.wl_model_trim
        if self._sigma is None:
            return i, np.ones(1)
        sigma = self._sigma[i]
        half = self._n_sigma * sigma
        a = x.searchsorted(x[i] - half)
        b = x.searchsorted(x[i] + half, side="right")
        weights = exp(-0.5 * ((x[a:b] - x[i]) / sigma) ** 2)
        return a, weights / weights.sum()

    def _build_response(self):
        # Integrate each linear segment over its intersection with the bin.
        # Compose with the LSF row at each *output* wavelength, never a
        # single resolving power evaluated at the bin center.
        x = self.wl_model_trim
        values, columns, offsets = [], [], [0]
        row = np.zeros(x.size)
        for center, width in zip(self.wl_data, self.wl_binwidths):
            lo, hi = center - width / 2, center + width / 2
            if width <= 0 or lo < x[0] or hi > x[-1]:
                raise ValueError("Spectral bin outside the model grid or invalid width")
            first = x.searchsorted(lo, side="right") - 1
            last = x.searchsorted(hi)
            nodes = x[first:last+1]
            left = np.maximum(nodes[:-1], lo)
            right = np.minimum(nodes[1:], hi)
            area = (right - left) / width
            fraction = ((left - nodes[:-1]) + (right - nodes[:-1])) / (2 * np.diff(nodes))
            weights = np.zeros(nodes.size)
            weights[:-1] += area * (1 - fraction)
            weights[1:] += area * fraction
            a, b = first, last + 1
            if self._sigma is None:
                row[a:b] = weights
            else:
                for i, weight in enumerate(weights, first):
                    start, kernel = self._kernel(i)
                    end = start + kernel.size
                    row[start:end] += weight * kernel
                    a, b = min(a, start), max(b, end)
            columns.append(np.arange(a, b, dtype=np.int32))
            values.append(row[a:b].copy())
            offsets.append(offsets[-1] + b - a)
            row[a:b] = 0
        return csr_matrix((concatenate(values), concatenate(columns), offsets),
                          shape=(len(self.wl_data), len(x)))

    def convolve(self, model_flux: ndarray):
        if self._convolve and self.response_matrix is not None:
            flux = model_flux[self.sl_wl]
            for i in range(len(flux)):
                start, kernel = self._kernel(i)
                self.convolved_flux[i] = kernel @ flux[start:start + len(kernel)]
            return self.convolved_flux
        if self._convolve:
            _convolve_numba(
                model_flux[self.sl_wl],
                self.slice_starts, self.slice_ends,
                self.kernels_flat, self.kernel_offsets,
                self.convolved_flux,
            ) 
            return self.convolved_flux
        return model_flux

    def rebin(self, model_flux: ndarray):
        self.rebinned_flux[:] = rebin_spectrum_bin(
            self.wl_model_trim, model_flux[self.sl_wl], 
            self.wl_data, self.wl_binwidths)
        return self.rebinned_flux

    def convolve_and_rebin(self, model_flux: ndarray):
        if self.response_matrix is not None:
            return self.response_matrix @ model_flux[self.sl_wl]
        if self._convolve:
            _convolve_numba(
                model_flux[self.sl_wl],
                self.slice_starts, self.slice_ends,
                self.kernels_flat, self.kernel_offsets,
                self.convolved_flux,
            )
        else:
            self.convolved_flux[:] = model_flux[self.sl_wl]
        self.rebinned_flux[:] = rebin_spectrum_bin(self.wl_model_trim, self.convolved_flux, self.wl_data, self.wl_binwidths)
        return self.rebinned_flux

@numba.njit(cache=True)
def _convolve_numba(model_flux, slice_starts, slice_ends, kernels_flat, kernel_offsets, convolved_flux):
    """Numba-accelerated Gaussian kernel convolution.
    
    Parameters
    ----------
    model_flux : ndarray (1D, float64)
        High-resolution model flux.
    slice_starts, slice_ends : ndarray (1D, int64)
        Start (inclusive) and end (exclusive) slice indices for each kernel window.
    kernels_flat : ndarray (1D, float64)
        All kernels concatenated into a single flat array.
    kernel_offsets : ndarray (1D, int64)
        Offset into kernels_flat for each kernel; length = n_kernels + 1.
    convolved_flux : ndarray (1D, float64)
        Pre-allocated output array.
    """
    n = len(slice_starts)
    for i in range(n):
        start = slice_starts[i]
        end = slice_ends[i]
        if start == end:
            convolved_flux[i] = 0.0
            continue
        k_start = kernel_offsets[i] 
        s = 0.0
        for j in range(end - start):
            s += model_flux[start + j] * kernels_flat[k_start + j]
        convolved_flux[i] = s
    return convolved_flux

def replace_outliers(time, flux, ferr, sigma=8):
    mask = sigma_clip(flux, sigma=sigma, axis=1, masked=True, copy=False).mask
    print(f"{np_sum(mask)} outliers detected.")
    for i, maskrow in enumerate(mask):
        if any(maskrow):
            x = time[~maskrow]
            y = flux[i, ~maskrow]
            ye = ferr[i, ~maskrow]
            flux[i] = interp(time, x, y)
            ferr[i] = interp(time, x, ye) 
    return flux, ferr

def generate_covariates(relic, jitters: list) -> list[ndarray]:
    period_hst = 95.42 / 1440.0
    _standardize = lambda x: 2 * (x - x.min()) / (x.max() - x.min()) - 1 # to [-1, 1]

    covariates = []
    for i, d in enumerate(relic.exoiris._tsa.data):
        n_baseline = relic.exoiris.data[i].n_baseline
        if ("HST" in d.name) or ("STIS" in d.name) or ("WFC3" in d.name): 
            phases = (d.time - d.time[0]) % period_hst # folded phases
            phases[phases >= 0.75*period_hst] -= period_hst
            x = _standardize(phases)
            _covs = array([Chebyshev.basis(deg)(x) for deg in range(n_baseline+1)]).T
            if jitters[i] is not None:
                _covs = hstack([_covs, _standardize(jitters[i])]) 
        else: # JWST
            x = _standardize(d.time)
            _covs = array([Chebyshev.basis(deg)(x) for deg in range(n_baseline+1)]).T 
        covariates.append(_covs)
    return covariates

def print_elapsed_time(elapsed_time:float):   
    """
    Prints the elapsed time in a formatted string of hours, minutes, and seconds.

    from time import time as current_time
    time_start = current_time()
    sleep(5)
    time_end = current_time() 
    elapsed_time = time_end - time_start

    Parameters:
        elapsed_time (float): The elapsed time in seconds.

    Returns:
        None
    """
    hours, rem = divmod(elapsed_time, 3600)
    minutes, seconds = divmod(rem, 60)
    output_str = f"{int(hours):02}:{int(minutes):02}:{seconds:05.2f}"
    print("Time elapsed: " + output_str)
    return output_str

def get_maxlike_estimates(relic):
    try:
        lnp = relic.exoiris.sampler.get_log_prob() 
        postsamples = relic.exoiris._tsa.sampler.flatchain 
    except AttributeError as e: 
        raise RuntimeError("MCMC sampling not performed.") from e
    maxlike_params = postsamples[lnp.flatten().argmax()] 
    return maxlike_params

def optimize_parallelization(nlivepoints:int, npools:int, allow_memoryleak: float = 1.0):
    """    
    Optimize nested-sampling parallelization settings for multiprocessing.
 
    Args:
        nlivepoints (int):
            Initial number of nested-sampling live points.
        npools (int):
            Number of worker pools/processes available.
        allow_memoryleak (float, optional):
            Allowed memory growth budget in GiB used to scale `maxtasksperchild`.
            Defaults to 1.0.
    Returns:
        tuple:
            - suggested_nlivepoints (int): Adjusted number of live points for better parallel efficiency.
            - maxtasks (int): Suggested `maxtasksperchild` to mitigate memory leaks during sampling.
    """

    _d = log2(nlivepoints/npools) 
    suggested_nlivepoints = max(int(2**round(_d) * npools), npools)
    
    _chunksize, _extra = divmod(suggested_nlivepoints, (npools * 4))
    if _extra:
        _chunksize += 1 
    maxtasks = max(4, int(40000 * allow_memoryleak // nlivepoints) // 4 * 4)

    print(f"Suggested n_live_points: {suggested_nlivepoints} (rounded from {nlivepoints})")
    print(f"Suggested maxtasksperchild: {maxtasks}")
    return suggested_nlivepoints, maxtasks


_PHOENIX_AXES = (
    np.concatenate((np.arange(2300, 7001, 100), np.arange(7200, 12001, 200))),
    np.arange(0, 6.1, 0.5),
    np.array([-4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1]),
)


def get_phoenix_grid(star_priors):
    """Return the temperature grid and nearest logg and metallicity grid points."""
    def prior_bounds(name):
        prior = star_priors[name]
        if prior[0] == 'UP':
            lower, upper = prior[1:3]
        elif prior[0] == 'NP':
            lower, upper = prior[3:5]
        else:
            raise ValueError(f'Unsupported prior for {name}: {prior[0]}')
        if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
            raise ValueError(f'{name} must have finite, ordered prior bounds.')
        return lower, upper

    temperature_bounds = [prior_bounds('teff')]
    temperature_bounds.extend(prior_bounds(name) for name in ('tspot', 'tfacu') if name in star_priors)
    lower = min(pair[0] for pair in temperature_bounds)
    upper = max(pair[1] for pair in temperature_bounds)
    grid = _PHOENIX_AXES[0]
    if lower < grid[0] or upper > grid[-1]:
        raise ValueError('temperature prior bounds exceed the native PHOENIX grid.')
    start = max(np.searchsorted(grid, lower, side='right') - 1, 0)
    stop = min(np.searchsorted(grid, upper, side='left') + 1, grid.size)
    axes = [grid[start:stop]]
    for name, grid in zip(('logg', 'metal'), _PHOENIX_AXES[1:]):
        value = star_priors[name][1]
        if not np.isfinite(value):
            raise ValueError(f'{name} prior value must be finite.')
        index = np.abs(grid - value).argmin()
        axes.append(grid[index:index + 1])
    print(f'PHOENIX grid: teff = [{axes[0][0]:g}, {axes[0][-1]:g}] K, '
          f'logg = [{axes[1][0]:g}, {axes[1][-1]:g}], '
          f'metal = [{axes[2][0]:g}, {axes[2][-1]:g}]; '
          f'models = {np.prod([len(axis) for axis in axes])}', flush=True)
    return tuple(axes)


def get_phoenix_spectra(teffs, loggs, metals, data_wavelength=None, cache_dir=None):
    """Load the PHOENIX HiRes spectral grid.

    Parameters are one-dimensional sequences of native PHOENIX grid points:
    effective temperature in K, log10 surface gravity in cgs, and [Fe/H].
    The cache defaults to ``~/.cache/relic/phoenix/HiResFITS`` and mirrors
    the directory structure of the PHOENIX server.

    The returned fluxes are interpolated onto ``data_wavelength [microns]`` if it is provided. 
    """
    axes = []
    for name, values, grid in zip(('teffs', 'loggs', 'metals'), (teffs, loggs, metals), _PHOENIX_AXES):
        values = np.asarray(values, dtype=float)
        if values.ndim != 1 or not values.size or not np.all(np.isfinite(values)):
            raise ValueError(f'{name} must be a non-empty 1D array of finite grid points.')
        nearest = np.abs(values[:, None] - grid).argmin(axis=1)
        if not np.all(np.isclose(values, grid[nearest], rtol=0, atol=1e-8)):
            raise ValueError(f'{name} contains values outside the native PHOENIX grid.')
        axes.append(grid[nearest])

    if data_wavelength is not None:
        data_wavelength = np.asarray(data_wavelength, dtype=float)
        if data_wavelength.ndim != 1 or not data_wavelength.size or not np.all(np.isfinite(data_wavelength)):
            raise ValueError('data_wavelength must be a non-empty 1D array of finite wavelengths in microns.')

    root = Path(cache_dir).expanduser() if cache_dir is not None else Path.home() / '.cache/relic/phoenix/HiResFITS'
    base_url = 'https://ftp.gwdg.de/pub/misc/phoenix/HiResFITS'
    model_name = 'PHOENIX-ACES-AGSS-COND-2011'

    def read_fits(relative_path):
        path = root / relative_path
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, suffix='.fits', delete=False) as temporary:
                temporary_path = Path(temporary.name)
            try:
                print(f'Downloading PHOENIX file: {relative_path.name}', flush=True)
                urlretrieve(f'{base_url}/{relative_path.as_posix()}', temporary_path)
                data = fits.getdata(temporary_path, memmap=False)
                if data is None or data.ndim != 1 or data.size == 0:
                    raise ValueError(f'Invalid PHOENIX FITS data: {relative_path}')
                temporary_path.replace(path)
            finally:
                temporary_path.unlink(missing_ok=True)
        else:
            data = fits.getdata(path, memmap=False)
        if data is None or data.ndim != 1 or data.size == 0:
            raise ValueError(f'Invalid PHOENIX FITS data: {path}')
        return data

    wavelength = read_fits(Path(f'WAVE_{model_name}.fits')) / 1e4
    if data_wavelength is not None:
        if wavelength.size < 2 or not np.all(np.isfinite(wavelength)) or np.any(np.diff(wavelength) <= 0):
            raise ValueError('PHOENIX wavelengths must be finite and strictly increasing for interpolation.')
        if np.any(data_wavelength < wavelength[0]) or np.any(data_wavelength > wavelength[-1]):
            raise ValueError('data_wavelength must lie within the PHOENIX wavelength range.')
    output_wavelength = wavelength if data_wavelength is None else data_wavelength
    spectra = np.empty(tuple(len(axis) for axis in axes) + (len(output_wavelength),), dtype=np.float64)
    for indices in product(*(range(len(axis)) for axis in axes)):
        teff, logg, metal = (axis[index] for axis, index in zip(axes, indices))
        metal_label = '-0.0' if metal == 0 else f'{metal:+.1f}'
        filename = f'lte{int(teff):05d}-{logg:.2f}{metal_label}.{model_name}-HiRes.fits'
        relative_path = Path(model_name) / f'Z{metal_label}' / filename
        flux = read_fits(relative_path)
        if flux.shape != wavelength.shape:
            raise ValueError(f'PHOENIX spectrum {relative_path} does not match the wavelength grid.')
        spectra[indices] = flux if data_wavelength is None else np.interp(data_wavelength, wavelength, flux)
    return output_wavelength, spectra
