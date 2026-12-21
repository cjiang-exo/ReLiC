# ReLiC: atmospheric **Re**trievals using spectral **Li**ght **C**urves

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

A Python package for low-to-medium-resolution atmospheric retrieval of transiting exoplanets using spectral light curves. 

`ReLiC` integrates four components into a unified Bayesian inference framework:
1. **Atmospheric model** — computes a transmission spectrum given planetary atmospheric parameters. 
2. **Stellar model** — computes limb-darkening profiles using [LDTk](https://github.com/hpparvi/ldtk) given stellar parameters.
3. **Transit/eclipse model** — computes spectral light curves from transmission spectra given orbital parameters using [PyTransit](https://github.com/hpparvi/PyTransit) and [ExoIris](https://github.com/hpparvi/ExoIris).
4. **Noise model** — handles systematic noise (covariate baselines, Gaussian Processes, and/or jitters) per dataset.

The likelihood function is built upon jointly fitting all spectral lightcurve of all datasets.

Advantages of `ReLiC` compared with traditional retrievals using transmission spectra:

1. **Scalable** — Transit/eclipse depths are no longer free parameters in lightcurve fitting. As the number of observations increases, the dimension of the parameter space grows very slowly.
2. **Physics-driven** — The chromatic transit depths of the spectral light curves are directly derived from the atmospheric model. The limb-darkening effect of transit shapes is directly modeled by stellar templates instead of parameterized approximation. 
3. **Pixel-resolution oriented** — Since the parameter space is robust against the data volume, pixel-resolution retrieval has no downside other than a slight increase in computational cost. 
4. **Compatible with high-resolution retrievals** — Spectral light curves are essentially time-series spectra. Therefore, combining low- and high-resolution retrievals simply involves adding their log-likelihood functions without assigning extra weights.

---

## Installation

`git` and a C++ compiler are required before installation. It's recommended to create a new conda environment with Python=3.12.
```bash
conda create --name relic python=3.12
conda activate relic
conda install -c conda-forge openmpi

git clone -b test https://github.com/cjiang-exo/ReLiC.git
cd ReLiC 
pip install -e .
```
**Note:**
This branch pins [petitRADTRANS 4.0.0rc1](https://petitradtrans.readthedocs.io/en/jax_dev/) from jax_dev for faster transmission spectrum modeling. Please configure the `petitRADTRANS` input data directory and opacity files as described in their [installation guide](https://petitradtrans.readthedocs.io/en/jax_dev/content/installation.html). Set `JAX_ENABLE_X64=1` before starting Python. 

---

## Usage and examples

Use the pool managed by ReLiC so each spawned worker loads the model once.
```python
from relic import Relic
from relic.parallel import fit_white, run

model = Relic("input_config.toml") # initialize the model with the input configuration
model.update_covariates([None] * len(model.raw_data)) # supply your own covariates if required
fit_white(model) # fit the white light curve
sampler, results = run(model) # run the retrieval
```

See [ReLiC documentation](https://relic.readthedocs.io/en/latest/quickstart.html) and the [example](demos/run_retrieval.py) for details. 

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

