# ReLiC: atmospheric **Re**trievals using spectral **Li**ght **C**urves

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

A Python package for low-to-medium-resolution atmospheric retrieval of transiting exoplanets using spectral light curves. 

ReLiC integrates four components into a unified Bayesian inference framework:
1. **Atmospheric model** — computes a transmission or emission spectrum given planetary atmospheric paramters. 
2. **Stellar model** — computes limb-darkening profiles (for transits using [LDTk](https://github.com/hpparvi/ldtk)) or stellar fluxes (for eclipses) given stellar parameters.
3. **Transit/eclipse model** — computes spectral light curves from transmission/emission spectra given orbital parameters using [PyTransit](https://github.com/hpparvi/PyTransit) and [ExoIris](https://github.com/hpparvi/ExoIris).
4. **Noise model** — handles systematic noise (covariate baselines, Gaussian Processes, and/or jitters) per dataset.

The likelihood function is built upon jointly fitting all spectral lightcurve of all datasets.

Advantages of ReLiC compared with traditional retrievals using transmission/emission spectra:

1. **Scalable** — Transit/eclipse depths are no longer free parameters in lightcurve fitting. As the number of observations increases, the dimension of the parameter space grows very slowly.
2. **Physics-driven** — The chromatic transit depths of the spectral light curves are directly derived from the atmospheric model. The limb-darkening effect of transit shapes is directly modeled by stellar templates instead of parameterized approximation. 
3. **Pixel-resolution oriented** — Since the parameter space is robust against the data volume, pixel-resolution retrieval has no downside other than a slight increase in computational cost. 
3. **Compatible with high-resolution retrievals** — Spectral light curves are essentially time-series spectra. Therefore, for pixel-resolution retrieval, the likelihood definition is equivalent to that in high-resolution retrievals. Combining low- and high-resolution retrievals simply involves adding their likelihood functions without assigning extra weights.

**Currently, ReLiC is still under development.** Transmission spectroscopy is ready to go. Other missing functionality (emission spectroscopy and uniform output formats) will be released in the next major update.

---

## Installation

It's recommended to create a new conda environment with Python=3.12.
```bash
conda create --name relic python=3.12
conda activate relic
conda install -c conda-forge openmpi
```
This branch pins [petitRADTRANS 4.0.0rc1](https://petitradtrans.readthedocs.io/en/jax_dev/) from jax_dev. Install Git and a C++ compiler, then install ReLiC. Configure the pRT input data directory and opacity files as described in the [installation guide](https://petitradtrans.readthedocs.io/en/jax_dev/content/installation.html).

ReLiC enables JAX 64-bit support at import. Import ReLiC before pRT or set `JAX_ENABLE_X64=1` before starting Python. The first call for each spectrum shape includes compilation. The LBL backend uses pRT's resident opacity arrays and eight blocks per observing window. Spawned workers each hold a copy of the model. Start with a small `npools` and check memory usage before increasing it. Keep the launcher inside an `if __name__ == "__main__"` guard.

```bash
git clone -b test https://github.com/cjiang-exo/ReLiC.git
cd ReLiC 
pip install -e .
```

---

## Usage and examples

Basic usage:
```python
''' Please prepare the configuration file (input_config.toml) before running the script. '''

from relic import Relic
from multiprocessing import Pool

relic = Relic('input_config.toml')

def loglikelihood(pv):
    return relic.lnlikelihood_ns(pv)
def prior_transform(uv):
    return relic.prior_transform(uv)

with Pool(8) as pool:
    sampler, results = relic.run_nautilus(
        prior         = prior_transform,
        loglikelihood = loglikelihood,
        pool          = pool,
    )
```

An example retrieval script can be found: [`example_scripts/pipeline_ns.py`](example_scripts/pipeline_ns.py)

See [ReLiC documentation](https://relic.readthedocs.io/en/latest/quickstart.html) for details.

---

## Citation

Our ReLiC paper is under review.

The ReLiC code is primarily built upon [ExoIris](https://github.com/hpparvi/ExoIris), [PyTransit](https://github.com/hpparvi/PyTransit), and [LDTk](https://github.com/hpparvi/ldtk) developed by Hannu Parviainen. Thus, if you use ReLiC in your work, please also consider citing the following papers:

```latex
@ARTICLE{2026AJ....171..237P,
       author = {{Parviainen}, Hannu},
        title = "{ExoIris: Fast Exoplanet Transmission Spectroscopy in Python}",
      journal = {\aj}, 
         year = 2026, 
       volume = {171}, 
        pages = {237},
          doi = {10.3847/1538-3881/ae47ee},   
}

@ARTICLE{2015MNRAS.450.3233P,
       author = {{Parviainen}, Hannu},
        title = "{PYTRANSIT: fast and easy exoplanet transit modelling in PYTHON}",
      journal = {\mnras}, 
         year = 2015, 
       volume = {450}, 
        pages = {3233-3238},
          doi = {10.1093/mnras/stv894}, 
}

@ARTICLE{2015MNRAS.453.3821P,
       author = {{Parviainen}, H. and {Aigrain}, S.},
        title = "{LDTK: Limb Darkening Toolkit}",
      journal = {\mnras}, 
         year = 2015, 
       volume = {453}, 
        pages = {3821-3826},
          doi = {10.1093/mnras/stv1857}, 
}
```

---

