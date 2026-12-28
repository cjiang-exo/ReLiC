# ReLiC Quick Start

A step-by-step guide to running atmospheric retrievals of transiting exoplanets with [ReLiC](https://github.com/cjiang-exo/ReLiC).
 

## 1. Prepare your data

Use a data reduction pipeline to reduce raw observations into spectral light curves.

Each observation's spectral light curves should be stored in an HDF5 file containing:

- `bjd_tdb` — 1D time array
- `wavelength` — 1D wavelength array (bin centers) in μm
- `flux` — 2D flux array (n_wavelength × n_time)
- `flux_err` — 2D error array (n_wavelength × n_time)
- `wavelength_bins` (optional) — 2D array (n_wavelength × 2) of left and right bin edges. If omitted, bin edges are estimated from `numpy.diff(wavelength)`.

`ReLiC` also supports retrievals that use photometric light curves together with spectral light curves. The HDF5 files of photometric light curves should contain 1D `bjd_tdb`, `flux`, and `flux_err` arrays, as well as a reference `wavelength` array of length one (e.g. `[0.5]`) in microns. TESS light curves from different sectors can be concatenated into a single array after flux normalization. Set the corresponding `rebin_resolutions` to `-1` and `wl_range_micron` to `[]`. Provide the instrumental response function in the corresponding `spec_resolving_power_files` entry as a two-column ASCII file containing wavelength [microns] and throughput. 

## 2. Prepare your atmospheric model (optional)

`relic.atmosphere` provides several built-in atmospheric models based on [`petitRADTRANS 4`](https://petitradtrans.readthedocs.io/en/jax_dev/). The atmospheric models must inherit from `BaseAtmosphere` and implement `__call__(pv) -> ndarray` returning 1D transit depth array.

| Model Class | Temperature-pressure profile | Chemistry | 
|---|---|---| 
| `IsothermalFreeChem` | Isothermal | Free chemistry |
| `IsothermalFastChem` | Isothermal | [FastCHEM](https://newstrangeworlds.github.io/FastChem/) chemistry |
| `IsothermalEqChem` | Isothermal | Equilibrium (petitRADTRANS tables) |
| `GuillotFreeChem` | [Guillot (2010)](https://ui.adsabs.harvard.edu/abs/2010A%26A...520A..27G/abstract) | Free chemistry |
| `GuillotFastChem` | [Guillot (2010)](https://ui.adsabs.harvard.edu/abs/2010A%26A...520A..27G/abstract) | [FastCHEM](https://newstrangeworlds.github.io/FastChem/) chemistry |
| `GuillotEqChem` | [Guillot (2010)](https://ui.adsabs.harvard.edu/abs/2010A%26A...520A..27G/abstract) | Equilibrium (petitRADTRANS tables) |
| `M09FreeChem` | [Madhusudhan & Seager (2009)](https://ui.adsabs.harvard.edu/abs/2009ApJ...707...24M/abstract) | Free chemistry |
| `M09FastChem` | [Madhusudhan & Seager (2009)](https://ui.adsabs.harvard.edu/abs/2009ApJ...707...24M/abstract) | [FastCHEM](https://newstrangeworlds.github.io/FastChem/) chemistry |
| `M09EqChem` | [Madhusudhan & Seager (2009)](https://ui.adsabs.harvard.edu/abs/2009ApJ...707...24M/abstract) | Equilibrium (petitRADTRANS tables) |

To implement a custom model, subclass BaseAtmosphere:

```python
import numpy as np
from relic.atmosphere import BaseAtmosphere 

class NewAtmosphere(BaseAtmosphere):
    def __init__(self, config):
        super().__init__(config) 

        # Replace this grid with the wavelength grid of your model, in microns.
        self.wavelengths = np.linspace(2.0, 5.0, 1000)

    def __call__(self, pv: np.ndarray) -> np.ndarray:
        # pv is a 1D array of ALL free parameters including orbital, stellar, atmospheric, and noise parameters.  
        # You may extract atmospheric parameters from pv by:
        atmosphere_params = pv[self._sl_atm] 
        # self._sl_atm is a slice object automatically initialized according to `[PRIORS.ATMOSPHERE]` in the input configuration file.

        # Compute transit depths corresponding to self.wavelengths.
        raise NotImplementedError("Implement the transmission spectrum")
```

    Define or import `NewAtmosphere` at the top level of the main script, then set `model_class = "NewAtmosphere"` in your configuration file. ReLiC looks for the class in `relic.atmosphere` and then in `__main__`. Atmospheric parameters follow the order of `[PRIORS.ATMOSPHERE]` in the TOML file.

## 3. Prepare your configuration file

ReLiC is configured through a TOML file. A configuration includes `[PATH]`, `[STAR]`, `[PLANET]`, `[ATMOSPHERE]`, `[EXOIRIS]`, `[PRIORS]`, and `[SAMPLER]` sections — see `demos/config/` for examples.

Set `npools = 1` in `[SAMPLER]` for serial execution.

For memory-intensive Nautilus runs with `relic.parallel.run`, set
`stagger_delay = 0.35` in `[SAMPLER]` to space the first `npools` likelihood
submissions in each batch 0.35 seconds apart. Omit the option or set it to zero for normal scheduling.
Serial runs, white-light fitting and emcee are unaffected.

Below is an annotated configuration for an isothermal atmosphere assuming free chemical compositions. Replace the input paths and adjust the stellar, planetary, and prior values for your observations. Keep the atmospheric priors in the order expected by the chosen model; for free chemistry, the mass-fraction priors must also follow `chemical_species` order.

```toml
[PATH]
lightcurve_files = [ "data1.h5", "data2.h5", ] # input spectral light curves
spec_resolving_power_files = [ "NIRCam.dat", "NIRCam.dat", ]  # ASCII files with two columns (wavelength in micron, resolving power), necessary for pixel-resolution retrievals; use empty strings "" to omit line spread function convolution for low-resolution retrievals.
output_dir = "output/"  # directory for output files

[STAR] 
name        = "HD 209458" # name of the host star
teff        = [6091, 50] # stellar effective temperature and error
logg        = [4.45, 0.02] # stellar logg and error
metal       = [0.01, 0.05] # stellar metallicity and error
radius_rsun = [1.19, 0.02] # stellar radius and error

[PLANET] 
name                    = "HD 209458 b" # name of the planet
transit_epoch_bjd       = [2455216.405640, 0.000094] # transit epoch in BJD_TDB 
transit_period_d        = [3.52474859, 0.00000038] # transit period in days
transit_duration_d      = [0.127, 0.001] # transit duration in days
radius_rjup             = [1.39, 0.02] # planet radius in Jupiter radius
mass_mjup               = [0.73, 0.04] # planet mass in Jupiter mass
equilibrium_temperature = [1459, 12] # planet equilibrium temperature in Kelvin
circular_orbit          = true # if true, eccentricity is fixed to zero; if false, two additional free parameters are added: sqrt(e)*cos(ω) and sqrt(e)*sin(ω)

[ATMOSPHERE] # Keys depend on the chosen atmospheric model
pressure_layers          = 101
pressure_bounds_log10bar = [-8, 2]
wavelength_bounds_micron = "auto" # derive padded wavelength windows from the data, or set [min, max] in microns
chemical_species = [ 
    "H2O", "CO2",
]
rayleigh_species  = ["H2", "He"]
continuum_species = ["H2--H2", "H2--He"]
opacity_mode      = "c-k" # or "lbl"
model_class       = "IsothermalFreeChem"

[EXOIRIS]
instruments = [ "JWST/NIRCam_F322W2", "JWST/NIRCam_F444W"] # instrument name for each dataset 
wl_range_micron   = [ [], [] ] # crop useful wavelength range (optional)
time_range_bjd    = [ [], [] ] # optional [start, end] in BJD; endpoints excluded
noise_groups      = [0, 1] # group datasets with the same instrument setup so they share the same jitter factors
n_baselines       = [2, 2] # maximum degree of the polynomial baseline (must be ≥ 1)
rebin_resolutions = [100, 200] # separate resolution for each instrument; set to 0 to use native resolution; -1 for photometric data
noise_model        = "white_marginalized" # select from ["white_marginalized", "white_profiled", "free_gp", "fixed_gp"]; see the ExoIris documentation for details

[FIXED_PARAMETERS] # Depending on your atmospheric model, you may fix some parameters
planet_radius_rjup  = 1.39
star_radius_rsun    = 1.19
atm_tint            = 100

[PRIORS.TRANSIT] # priors on transit parameters 
# Format: ["NP"/"UP", a, b, lower_bound, upper_bound, description, unit]
# For NP (normal prior): (mean=a, std=b); for UP (uniform prior): (lower_bound=a, upper_bound=b)
rho         = ["NP", 1.04, 0.07, 0.7, 1.4, "stellar density", "cgs"]
p           = ["NP", 3.52474859, 0.00000038, 0, inf, "transit period", "days"]
b           = ["UP", 0, 1, 0, 1, "impact parameter", "R_s"]
tc_00       = ["UP", 2459890.15, 2459890.25, -inf, inf, "transit epoch", "BJD_TDB"]

[PRIORS.STAR] # priors on stellar parameters
teff        = ["NP", 6091, 50, 5000, 7000, "stellar effective temperature", "K"]
logg        = ["NP", 4.45, 0.02, 4, 5, "stellar gravity", "log10 cgs"]
metal       = ["NP", 0.01, 0.05, -1, 1, "stellar metallicity", ""]

[PRIORS.NOISE] # priors on noise parameters corresponding to each noise group defined in [EXOIRIS]
sigma_m_00  = ["UP", 0.2, 5, -inf, inf, "noise factor 00", ""]
sigma_m_01  = ["UP", 0.2, 5, -inf, inf, "noise factor 01", ""]

[PRIORS.ATMOSPHERE] # priors on atmospheric parameters
mp          = ["NP", 0.73, 0.04, 0.53, 0.93, "planet mass", "M_j"]
ref_p       = ["UP", -8, 2, -inf, inf, "reference pressure", "log10bar"] 
cloud_p     = ["UP", -8, 2, -inf, inf, "cloud-top pressure", "log10bar"] 
cloud_f     = ["UP", 0.0, 1.0, 0, 1.0, "cloud fraction", ""]
haze_f      = ["UP", -3, 6, -inf, inf, "haze factor", "log10"]
temp0       = ["UP", 300, 3000, -inf, inf, "temperature", "K"]
x_h2o       = ["UP", -12, -1, -inf, inf, "volume mixing ratio of H2O", "log10"]
x_co2       = ["UP", -12, -1, -inf, inf, "volume mixing ratio of CO2", "log10"]

[SAMPLER]
method      = "nautilus" 
npools      = 10    # number of processes for multiprocessing
niter_white = 1000  # number of DE iterations for white-light curve fitting
n_live_points = 100  # number of live points
n_effective = 400   # minimum effective sample size (stopping criterion)
stagger_delay = 0.35  # seconds between initial likelihood submissions
resume          = false  # resume from the latest checkpoint
```
 
## 4. Usage

Set `JAX_ENABLE_X64=1` before importing ReLiC, limit thread-level parallelism, and protect the entry point when using spawned workers:

```python
import os
os.environ["JAX_ENABLE_X64"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["NUMBA_THREADING_LAYER"] = "workqueue"
os.environ["RELIC_SINGLE_HOST"] = "1"

from relic import Relic
from relic.parallel import fit_white, run

if __name__ == "__main__":
    relic = Relic("your-configurations.toml")
    relic.update_covariates([None] * len(relic.raw_data))
    fit_white(relic)  # optional
    random_params, log_probabilities = relic.run_test(3) # optional
    sampler, results = run(relic)
```

Run the bundled example from the `demos/` directory with `python run_retrieval.py -c config/HD209458b_ns.toml`. Use `config/HD209458b_mcmc.toml` to run the emcee example. 

### 4.1 Initialization

Initialize `Relic` with your configuration file:

```python
config_file = "your-configurations.toml"
relic = Relic(config_file)
```


### 4.2 Fitting white light curves

Fitting the white light curve is not a required step. However, we recommend doing so as a quick sanity check to verify that your noise model is appropriate for the data.

Call `update_covariates` to build Chebyshev baseline covariates up to the degree specified by `n_baselines` and optionally add state vectors. The baseline uses HST orbital phase for datasets named HST, STIS, or WFC3, and time for other datasets. For example:

```python
import numpy as np

state_vectors_dataset1 = np.column_stack([
    trace_xposition, 
    trace_yposition,
    fwhm,
    ...
])
...
state_vectors_alldata = [
    state_vectors_dataset1,
    state_vectors_dataset2,
    None, # if you don't want to add any state vectors for dataset3
    None, # if you don't want to add any state vectors for dataset4
    ...
]
```

Each `state_vectors_dataset` should be a 2D array of shape `(n_time, n_state_vectors)`. Your state vectors are stacked with the default polynomial covariates to form the final covariate matrix for each dataset, so **do not** include polynomial time terms in `state_vectors_dataset`.

Update the covariates with:

```python
relic.update_covariates(state_vectors_alldata)
```

To fit the white light curves, run
```python
fit_white(relic)
```

After fitting, `fit_white(relic)` updates the transit ephemeris and mask and saves
`white_fit.png` in `output_dir`.

Note: this white-light fit is a thin wrapper around `exoiris.wlpf.WhiteLPF` with minor modifications — no atmospheric or stellar model is involved.

### 4.3 Test likelihood evaluation

Before launching a full retrieval, evaluate a few random prior samples to catch errors in configuration early:

```python
random_params, log_probabilities = relic.run_test(3)
```

### 4.4 Run the sampler

The same function runs either sampler selected by `[SAMPLER].method` (`nautilus` or `emcee`):

```python
sampler, results = run(relic)
```

For `nautilus`, configure `n_live_points`, `n_effective`, and `resume`. The results dictionary contains posterior samples, log weights, log likelihoods, and evidence estimates. It is saved as `ns_results.pkl`. A checkpoint is available for resuming an interrupted run and is removed after successful sampling.

For `emcee`, configure `niter_de`, `nwalkers`, and `niter_mcmc`. ReLiC first runs differential evolution to initialize the walkers, then saves `mcmc_results.pkl`.  

### 4.5 Visualize results

The plots during initialization, white-light curve fitting, and retrieval are generated automatically. You can manually call the plotting functions if needed. Use the `relic.visual` instance:

```python
relic.visual.plot_ldprofiles(figname='custom_profiles.png')
relic.visual.plot_corners(
    samples=results['posterior_samples'],
    weights=np.exp(results['log_weights']),
    truths=results['maxlike_params'],
    figname='custom_corners.pdf',
)
```

