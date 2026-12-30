import os
import pickle
import shutil
import sys
import tomllib
from functools import reduce
from multiprocessing.pool import Pool
from time import perf_counter
from typing import Callable, Literal, Optional

import h5py
import numpy as np
from exoiris import ExoIris, TSData, TSDataGroup
from numpy import array, asarray, empty_like, floor, hstack, isfinite, ndarray, squeeze, unique
from numpy.polynomial import Chebyshev
from numpy.random import default_rng
from pytransit.param import GParameter, NormalPrior as NP, UniformPrior as UP
from scipy.stats import norm, truncnorm 
from datetime import datetime
 
from nautilus import Sampler as NautilusSampler

from .atmosphere import BaseAtmosphere
from .limb_darkening import DirectLDTkLD as ResponseLDTkLD, stellar_grid_limits
from .tslpf import NewTSLPF, GP2D_MODELS
from .luas_gp import prepare_grid, drop_incomplete
from .white import NewWhiteLPF
from .plots import RelicVisualization
from .chunks import observing_windows

# Noise-model identifiers (from ExoIris)
NM_WHITE_MARGINALIZED = 0
NM_GP_FIXED = 1
NM_GP_FREE = 2
NM_WHITE_PROFILED = 3
 
class Relic: 

    def __init__(self, config: str, dpi=100, debug_mode: bool = False):
        """Initialize from a TOML config file and save diagnostic plots.

        Parameters
        ----------
        config: str
            Path to the TOML configuration file.
        dpi: int
            DPI for the generated plots.
        debug_mode: bool
            If True, enable debug mode for additional logging.
        """
        self.debug_mode = debug_mode
        
        self.cfg = self._validate_config(config)
        t_start = datetime.now()
        self.raw_data = self._load_raw_data()
        self.tsdata = self._init_TSData()
        atmosphere = self.cfg["ATMOSPHERE"]
        if atmosphere.get("wavelength_bounds_micron", "auto") == "auto":
            datasets = [self.tsdata] if isinstance(self.tsdata, TSData) else self.tsdata
            windows = observing_windows(datasets)
            atmosphere["_windows_micron"] = windows
            atmosphere["wavelength_bounds_micron"] = [windows[0][0], windows[-1][1]]
        self.atmos_model = self._resolve_atmosphere_class(
            self.cfg['ATMOSPHERE']['model_class'])(self.cfg)

        if self.atmos_model.__class__.__call__ is BaseAtmosphere.__call__:
            raise NotImplementedError("The __call__ method must be implemented to compute a spectrum.")
        if self.atmos_model.wavelengths is None: 
            raise ValueError("The atmosphere model must have initialized wavelength grid.") 

        if self.debug_mode: 
            print("Debug mode enabled.")
        
        self.ldmodel     = self._init_LDModel()
        self.exoiris     = self._init_ExoIris() 

        self._update_exoiris_parameters() 

        self.exoiris._wa = NewWhiteLPF(self.exoiris._tsa)

        if self.cfg['SAMPLER']['method'] == 'nautilus':
            self.prior_transform = Priors(self.exoiris.ps) 
        elif self.cfg['SAMPLER']['method'] == 'emcee':
            pass
        else:
            raise ValueError(f"Sampling method should be one of 'nautilus' or 'emcee', got: {self.cfg['SAMPLER']['method']}")

        self.visual = RelicVisualization(self, dpi=dpi, savefig=True)
        self.visual.plot_2dfluxes(figname='fluxes.png')
        self.visual.plot_ldprofiles(figname='ldprofiles.png')

        print("Initialization complete.", flush=True) 
        print("Time spent: ", datetime.now() - t_start, flush=True)

    @property
    def uses_gp2d(self):
        return self.cfg.get("EXOIRIS", {}).get("noise_model") in GP2D_MODELS

    def _validate_config(self, configuration_file: str):

        cfg = tomllib.load(open(configuration_file, 'rb'))
        if self.debug_mode: 
            print("Debug mode: Loaded configuration file.")
            return cfg
        
        # Verify that the configuration file contains all required sections and keys
        required_sections = [
            "PATH", "STAR", "PLANET", "ATMOSPHERE", "EXOIRIS", "PRIORS", "SAMPLER"
        ]
        for s in required_sections:
            if s not in cfg:
                raise ValueError(f"Missing required section '{s}' in configuration file.")

        # Verify that the input files exist
        lightcurve_files = cfg["PATH"].get("lightcurve_files", [])
        for i, f in enumerate(lightcurve_files):
            f_expanded = os.path.expanduser(f)
            if not os.path.isfile(f_expanded):
                raise FileNotFoundError(f"Input file '{f}' does not exist.")
            cfg["PATH"]["lightcurve_files"][i] = f_expanded
 
        spec_files = cfg["PATH"].get("spec_resolving_power_files", [])
        for i, f in enumerate(spec_files):
            cfg["PATH"]["spec_resolving_power_files"][i] = os.path.expanduser(f)
 
        if "FASTCHEM" in cfg:
            for key in ["element_abundances", "logk", "logk_condensates"]:
                if key in cfg["FASTCHEM"] and isinstance(cfg["FASTCHEM"][key], str):
                    cfg["FASTCHEM"][key] = os.path.expanduser(cfg["FASTCHEM"][key])

        cfg["PATH"]["output_dir"] = os.path.expanduser(cfg["PATH"]["output_dir"])
        os.makedirs(cfg["PATH"]["output_dir"], exist_ok=True)

        dest_path = os.path.join(
            cfg["PATH"]["output_dir"], os.path.basename(configuration_file)
        )
        if os.path.exists(dest_path):
            os.chmod(dest_path, 0o666)
        shutil.copy(configuration_file, dest_path)
        os.chmod(dest_path, 0o444)
        
        print(f"Configuration file loaded: {configuration_file}", flush=True)
        return cfg
     
    def _resolve_atmosphere_class(self, class_name: str):
        """ Resolve an atmosphere model class by name. """ 
        atm_mod = sys.modules.get('relic.atmosphere')
        try:
            return getattr(atm_mod, class_name)
        except AttributeError:
            pass

        main_mod = sys.modules.get('__main__') 
        try:
            return getattr(main_mod, class_name)
        except AttributeError:
            pass

        raise NameError(
            f"Could not resolve atmosphere model class '{class_name}'. "
            f"Define or import it in your main script."
        )
        
    def _load_raw_data(self) -> list[h5py.File]:
        """ Load the light-curve data. """
        filelist = self.cfg["PATH"]["lightcurve_files"]
        print("\nLoading data: ", flush=True)
        for f in filelist:
            print(f"  {f}", flush=True)
        return [h5py.File(f, 'r') for f in filelist]
    
    @staticmethod
    def _check_data_mask(d: TSData) -> None:
        """Check that preprocessing kept both arrays aligned with the valid samples."""
        if (not np.array_equal(np.isfinite(d.fluxes), d.mask)
                or not np.array_equal(np.isfinite(d.errors), d.mask)
                or np.any(d.errors[d.mask] <= 0)):
            raise ValueError(f"{d.name}: inconsistent flux/error mask or nonpositive uncertainty")

    def _init_TSData(self) -> TSDataGroup:
        """ 
        Build a `TSDataGroup` from the raw files, applying wavelength and time
        crops, transit masking, normalization, outlier masking, and optional rebinning.
        """

        def _get_data(data: dict, key_aliases: list[str]) -> np.ndarray:
            for k in key_aliases:
                if k in data.keys():
                    return data[k][:].astype(np.float64)
            raise KeyError(f"None of the keys {key_aliases} found in the data.")

        dlist = []
        for i, rd in enumerate(self.raw_data):
            try:  # specify edges for STIS and WFC3
                wl_edges = rd['wavelength_bins'][:].T
            except KeyError:
                wl_edges = None

            time = _get_data(rd, ['bjd_tdb', 'bjd', 'time'])
            fluxes = _get_data(rd, ['data', 'flux', 'fluxes'])
            flux_errors = _get_data(rd, ['err', 'errors', 'flux_err', 'flux_error', 'flux_errors', 'ferrors', 'ferr'])
            response = None
            if fluxes.ndim == 1:
                wavelength = _get_data(rd, ['wavelength', 'wavelengths'])
                if wavelength.shape != (1,) or not np.isfinite(wavelength[0]):
                    raise ValueError('Photometric wavelength must be a finite 1D array of length one.')
                response_file = self.cfg['PATH']['spec_resolving_power_files'][i]
                if not response_file:
                    raise ValueError('Photometric datasets require a response function file.')
                response = np.loadtxt(response_file, ndmin=2)
                if (response.ndim != 2 or response.shape[1] != 2 or
                    response.shape[0] < 4 or not np.all(np.isfinite(response)) or
                    np.any(np.diff(response[:, 0]) <= 0) or
                    np.any(response[:, 1] < 0) or not np.any(response[:, 1] > 0)):
                    raise ValueError('Photometric response_function must contain at least four rows of increasing wavelengths and nonnegative, nonzero response.')
                if flux_errors.shape != fluxes.shape or time.shape != fluxes.shape:
                    raise ValueError('Photometric time, fluxes, and errors must have matching 1D shapes.')
                if self.cfg['EXOIRIS']['rebin_resolutions'][i] > 0:
                    raise ValueError('Photometric light curves cannot be rebinned in wavelength.')
                if self.cfg['EXOIRIS']['wl_range_micron'][i] != []:
                    raise ValueError('Wavelength cropping is not supported for photometric light curves.')
                wl_edges = np.array([[response[0, 0]], [response[-1, 0]]])
                fluxes = fluxes[np.newaxis, :]
                flux_errors = flux_errors[np.newaxis, :]
            else:
                wavelength = _get_data(rd, ['wavelength', 'wavelengths'])
                if fluxes.shape[0] != len(wavelength):
                    fluxes = fluxes.T
                    flux_errors = flux_errors.T
 
            if self.uses_gp2d and not np.isfinite(time).all():
                keep = np.isfinite(time)
                print(f"Dataset {i}: dropping {(~keep).sum()} nonfinite exposure times")
                if keep.sum() < 2:
                    raise ValueError("GP2D requires two or more finite exposure times")
                time, fluxes, flux_errors = time[keep], fluxes[:, keep], flux_errors[:, keep]
            valid = np.isfinite(fluxes) & np.isfinite(flux_errors) & (flux_errors > 0)
            dlist.append(TSData(
                time        = np.asarray(time),
                wavelength  = wavelength, 
                fluxes      = fluxes, 
                errors      = flux_errors, 
                mask        = valid,
                wl_edges    = wl_edges, 
                name        = self.cfg['EXOIRIS']['instruments'][i] + f"_d{i}", 
                noise_group = self.cfg["EXOIRIS"]["noise_groups"][i], 
                n_baseline  = 0 if self.uses_gp2d else self.cfg['EXOIRIS']['n_baselines'][i],
            ))
            if response is not None:
                dlist[-1].response_function = response

            _wlrange = self.cfg["EXOIRIS"]["wl_range_micron"][i] 
            if _wlrange != []:
                dlist[-1].crop_wavelength(*_wlrange) 
            time_ranges = self.cfg["EXOIRIS"].get("time_range_bjd")
            if time_ranges is not None and time_ranges[i] != []:
                dlist[-1].crop_time(*time_ranges[i])
            dlist[-1].mask_transit(
                t0  = self.cfg["PLANET"]["transit_epoch_bjd"][0], 
                p   = self.cfg["PLANET"]["transit_period_d"][0],
                t14 = self.cfg["PLANET"]["transit_duration_d"][0]
            ) 
            if self.uses_gp2d:
                prepare_grid(dlist[-1])
            else:
                dlist[-1].normalize_to_poly()
                if response is None:
                    dlist[-1].mask_outliers(sigma=10.0)

            self._check_data_mask(dlist[-1])
            print("Loaded dataset #{0:d} with nwl={1:d}, nt={2:d}.".format(
                i, *dlist[i].fluxes.shape
            ), flush=True)

            r = self.cfg["EXOIRIS"]["rebin_resolutions"][i]
            if r > 0:
                dlist[-1] = dlist[-1].bin_wavelength(r=r, estimate_errors=False)
                if self.uses_gp2d:
                    drop_incomplete(dlist[-1])
                self._check_data_mask(dlist[-1])
                print(f"  Rebinned to resolution R={r}. "
                      f"New nwl={dlist[-1].fluxes.shape[0]}.", flush=True)
            else:
                print("  No wavelength binning applied, using native resolution.", flush=True)

        return reduce(lambda x,y: x+y, dlist)
    
    def _init_LDModel(self): 
        print('\nInitializing LDTk model...', flush=True)

        ldmodel = ResponseLDTkLD(
            data    = self.tsdata, 
            teff    = tuple(self.cfg['STAR']['teff']),
            logg    = tuple(self.cfg['STAR']['logg']),
            metal   = tuple(self.cfg['STAR']['metal']),
            limits  = stellar_grid_limits(self.cfg['PRIORS']['STAR'], self.cfg['STAR']),
            dataset = 'visir'
        )

        print('Selected LDTk model grid:', flush=True)
        for index, name in enumerate(('teff (K)', 'logg', 'metal')):
            nodes = np.unique(ldmodel.sc.points[:, index])
            print(f'  {name}: [{nodes[0]}, {nodes[-1]}], {len(nodes)} grid points', flush=True)
        return ldmodel
    
    def _init_ExoIris(self):
        print("\nInitializing ExoIris model...", flush=True)

        gp2d = dict(self.cfg.get("GP2D", {}))
        if "solver" in self.cfg["EXOIRIS"]:
            gp2d["solver"] = self.cfg["EXOIRIS"]["solver"]

        return RelicExoIris( 
            name           = self.cfg["PLANET"]["name"], 
            ldmodel        = self.ldmodel, 
            data           = self.tsdata, 
            atmos_model    = self.atmos_model,  
            spec_resolving_power_files = self.cfg["PATH"]["spec_resolving_power_files"],
            circular_orbit = self.cfg["PLANET"]["circular_orbit"],
            gp2d           = gp2d,
            noise_model    = self.cfg["EXOIRIS"]["noise_model"],  
        )
    
    def _update_exoiris_parameters(self, ):

        print("Updating parameters and priors...")
        self.exoiris.ps.thaw()

        for name, prior in self.cfg['PRIORS']['TRANSIT'].items():
            if len(prior) == 4:
                raise ValueError(f'Missing upper prior bound for {name}')
            if len(prior) >= 5:
                lower, upper = prior[3:5]
                if not lower < upper:
                    raise ValueError(f'Invalid prior bounds for {name}: {lower}, {upper}')
                self.exoiris.ps[self.exoiris.ps.find_pid(name)].bounds = (lower, upper)

        # Grid nodes bracket the prior and can extend beyond its hard limits.
        star_priors = self.cfg['PRIORS']['STAR']
        client = self.ldmodel.sc.client
        for name, grid in (('teff', client.teffl), ('logg', client.loggl), ('metal', client.zl)):
            lower, upper = grid
            prior = star_priors.get(name)
            if prior is not None and len(prior) >= 5:
                lower, upper = max(lower, prior[3]), min(upper, prior[4])
                if lower >= upper:
                    raise ValueError(f'No overlap between LDTk and configured bounds for {name}.')
            self.exoiris.ps[self.exoiris.ps.find_pid(name)].bounds = (lower, upper)

        """ Update atmospheric parameters """
        pmap = {"UP": UP, "NP": NP}
        atm_ps = [GParameter(k, v[5], v[6], pmap[v[0]](v[1], v[2]), v[3:5]) \
            for k, v in self.cfg["PRIORS"]["ATMOSPHERE"].items()] 
        self.exoiris.ps.add_global_block('atmosphere', atm_ps)
        self.exoiris._tsa._start_atm = self.exoiris.ps.blocks[-1].start
        self.exoiris._tsa._sl_atm = self.exoiris.ps.blocks[-1].slice
        self.atmos_model._sl_atm = self.exoiris._tsa._sl_atm

        stellar_parameters = getattr(self.atmos_model, 'stellar_parameters', ())
        extra_stellar = [name for name in stellar_parameters if name not in ('teff', 'logg', 'metal')]
        if extra_stellar:
            stellar_ps = [GParameter(name, star_priors[name][5], star_priors[name][6],
                                    pmap[star_priors[name][0]](*star_priors[name][1:3]),
                                    star_priors[name][3:5]) for name in extra_stellar]
            self.exoiris.ps.add_global_block('stellar_contamination', stellar_ps)
            self.exoiris.ps.freeze()
            self.exoiris.ps.thaw()
            if extra_stellar:
                self.atmos_model._stellar_parameter_indices = [
                self.exoiris.ps.find_pid(name) for name in stellar_parameters]

        """ Update all prior functions"""
        all_priors = self.cfg["PRIORS"]["TRANSIT"].copy()
        all_priors.update(self.cfg["PRIORS"]["STAR"])
        noise_priors = self.cfg["PRIORS"].get("NOISE", {})
        if self.cfg["EXOIRIS"]["noise_model"] == "fixed_gp_2d" and noise_priors:
            raise ValueError("Leave PRIORS.NOISE empty for fixed_gp_2d")
        all_priors.update(noise_priors)
        all_priors.update(self.cfg["PRIORS"]["ATMOSPHERE"])
        for k, v in all_priors.items():  
            _ptype, _a, _b = v[:3]
            if (_ptype in ["UP", "NP"]) and isinstance(_a, (int, float)) \
                and isinstance(_b, (int, float)):
                self.exoiris.set_prior(k, _ptype, _a, _b)
            else:
                raise ValueError(f"Invalid prior for parameter "
                    f"'{k}': {_ptype}({_a}, {_b})")

        self.exoiris.ps.freeze()
        self.exoiris.print_parameters()

    def update_covariates(self, additional_covariates: list[np.ndarray], ):
        """ Generate baseline covariates, 
        optionally appending external state vectors. """
        if self.uses_gp2d:
            return
        covariates = self.generate_covariates(additional_covariates)
        for i, cov in enumerate(covariates):
            self.exoiris.data[i].covs = cov.copy()
        self.exoiris._wa = NewWhiteLPF(self.exoiris._tsa, covariates=covariates)

        
    def generate_covariates(self, state_vectors: list=None) -> list[ndarray]:
        """ Build per-dataset Chebyshev baseline covariates.
        HST data folded on the 95.42-min orbital period; JWST data in time """
        period_hst = 95.42 / 60.0 / 24.0 # in days
        _standardize = lambda x: 2 * (x - x.min()) / (x.max() - x.min()) - 1 # to [-1, 1]

        covariates = []
        for i, d in enumerate(self.exoiris._tsa.data):
            n = self.exoiris.data[i].n_baseline
            if ("HST" in d.name) or ("STIS" in d.name) or ("WFC3" in d.name): 
                phases = (d.time - d.time[0]) % period_hst # phase-folded 
                phases[phases >= 0.75*period_hst] -= period_hst
                x = _standardize(phases) 
            else: # JWST
                x = _standardize(d.time) 
            _covs = array([Chebyshev.basis(deg)(x) for deg in range(n+1)]).T 
            if (state_vectors is not None) and (state_vectors[i] is not None):
                v = state_vectors[i].astype(np.float64)
                _covs = hstack([_covs, _standardize(v)])
            covariates.append(_covs)
        return covariates

    def fit_white(self, pool:Optional[Pool]=None, lnpost:Optional[Callable]=None, npop=100):
        """Optimize the white-light model to validate covariates and refine the
        transit ephemeris, then re-mask the data using the fitted ephemeris."""
        print("Fitting white light curves to refine the transit ephemeris...", flush=True)

        niter = self.cfg["SAMPLER"].get("niter_white", 1000)
        vectorize = True if pool is None else False

        if pool is not None and lnpost is None:
            raise ValueError("If `pool` is provided, `lnpost` must also be provided for parallel optimization.")
        
        if lnpost is None:
            lnpost = self.exoiris._wa.lnposterior
        
        self.exoiris._wa.optimize_global(niter=niter, npop=npop, pool=pool, 
            lnpost=lnpost, plot_convergence=False, 
            vectorize=vectorize, use_tqdm=True, leave=True)

        self.exoiris._wa.optimize()

        self.exoiris.period = self.exoiris._wa.best_fit[0]
        self.exoiris.zero_epoch = self.exoiris._wa.transit_center
        self.exoiris.transit_duration = self.exoiris._wa.transit_duration
        self.exoiris.data.mask_transit(self.exoiris.zero_epoch, 
            self.exoiris.period, self.exoiris.transit_duration
        ) 
        self.visual.plot_white()

    def sample_from_prior(self, size: int) -> ndarray:
        return squeeze(self.exoiris.ps.sample_from_prior(size))
 
    def lnposterior_mcmc(self, pv: ndarray) -> float:
        """  Evaluate the log posterior for a given parameter vector pv. """
        return self.exoiris._tsa.lnposterior(pv)
    
    def lnlikelihood_ns(self, pv: ndarray) -> float:
        """ Evaluate the log likelihood for nested sampling. """ 
        return self.exoiris._tsa.lnlikelihood_ns(pv)

    def run_de(self, niter: int = 200, npop: Optional[int] = None, 
        initial_population: Optional[ndarray] = None, pool: Optional[Pool] = None, 
        lnpost: Optional[Callable]=None, min_ptp: float = 2.0, use_tqdm: bool = True) -> None:
        """Fit the spectroscopic light curves jointly using Differential Evolution.

        Parameters
        ----------
        niter: int
            Number of iterations for optimization. Default is 200.
        npop: int
            Population size for optimization.
        initial_population: Optional[ndarray]
            Initial population for optimization. If provided, npop is ignored. Default is None.
        pool: Optional[Pool]
            Multiprocessing pool for parallel optimization. Default is None.
        lnpost: Optional[Callable]
            Log posterior function for optimization. Default is None.
        """
        if isinstance(initial_population, ndarray):
            if initial_population.shape[1] == len(self.exoiris.ps):
                x0 = initial_population
                npop = x0.shape[0]
            else:
                raise ValueError(f"Wrong shape for initial_population. Expected (N, {len(self.exoiris.ps)}), got {initial_population.shape}.")
        elif npop > 0:
            x0 = squeeze(self.exoiris.ps.sample_from_prior(npop))
        else:
            raise ValueError("Either initial_population must be provided or npop must be a positive integer.")

        print("\nUsing Differential Evolution to optimize the initial guess...")

        self.exoiris._tsa.optimize_global(niter=niter, npop=npop, population=x0, 
            pool=pool, lnpost=lnpost, min_ptp=min_ptp, use_tqdm=use_tqdm, 
            leave=True, plot_convergence=False, vectorize=False, )
        self.exoiris.de = self.exoiris._tsa.de

    def run_mcmc(self, niter: int = 200, population: Optional[ndarray] = None, 
        thin: int = 1, repeats: int = 1, pool: Optional[Pool] = None, 
        lnpost: Optional[Callable] = None, use_tqdm: bool = True):
        """ 
        Run MCMC sampling, save the results, and generate diagnostic plots.

        Parameters
        ----------
        niter: int
            Number of iterations for MCMC sampling. Default is 200.
        population: Optional[ndarray]
            Initial population for MCMC sampling. If None, it will be initialized from the DE results.
        thin: int
            Thinning factor for MCMC sampling. Default is 1 (no thinning).
        repeats: int
            Number of times to repeat the MCMC sampling. Default is 1.
        pool: Optional[Pool]
            Multiprocessing pool for parallel sampling. Default is None.
        lnpost: Optional[Callable]
            Log posterior function for MCMC sampling. Must be provided if pool is not None.
        use_tqdm: bool
            Whether to use tqdm progress bar. Default is True.

        Returns
        -------
        (sampler, results)
            The MCMC sampler and the saved results dictionary.
        """
        print("\nRunning MCMC sampling...")
        if population is None:
            print("`population` is None. Initializing MCMC population from DE results.")

        self.exoiris._tsa.sample_mcmc(niter=niter, population=population, 
            thin=thin, repeats=repeats, pool=pool, lnpost=lnpost, use_tqdm=use_tqdm,
            leave=True, vectorize=False, save=False)

        results = self.save_mcmc()
        self.visual.plot_mcmc_lnprob(figname='lnprob.png')
        maxlike_params = results['maxlike_params']
        self.visual.plot_corners(truths=maxlike_params, figname='corners.pdf')
        self.visual.plot_residuals(maxlike_params, figname='residuals.png')
        self.visual.plot_transmission_spectra(maxlike_params, figname='transmission_spectra.png')
        return self.exoiris._tsa.sampler, results

    def save_mcmc(self):
        """Save MCMC posterior samples and the maximum-likelihood model."""
        outname = os.path.join(self.cfg['PATH']['output_dir'], 'mcmc_results.pkl')

        tsa = self.exoiris._tsa
        sampler = tsa.sampler
        samples = sampler.get_chain(flat=True)
        log_posteriors = sampler.get_log_prob(flat=True)
        log_priors = np.array([tsa.lnprior(sample) for sample in samples])
        log_likelihoods = np.where(
            (log_priors > -1e99) & (log_posteriors > -1e99),
            log_posteriors - log_priors, -np.inf,
        )
        if not np.any(np.isfinite(log_likelihoods)):
            raise ValueError('MCMC samples contain no finite likelihoods.')
        maxlike_params = samples[log_likelihoods.argmax()]
        results = {
            'param_names': [parameter.name for parameter in self.exoiris.ps],
            'maxlike_params': maxlike_params,
            **self._bestfit_results(maxlike_params),
            'posterior_samples': samples,
            'chain': sampler.get_chain(),
            'log_posterior_chain': sampler.get_log_prob(),
            'log_weights': np.full(len(samples), -np.log(len(samples))),
            'log_likelihoods': log_likelihoods,
            'log_posteriors': log_posteriors,
        }
        with open(outname, 'xb') as result_file:
            pickle.dump(results, result_file)
        print(f"Sampling results saved to {outname}")

        return results

    def _bestfit_results(self, pv):
        tsa = self.exoiris._tsa
        if self.uses_gp2d:
            return tsa.gp2d_results(pv)
        return dict(bestfit_model=tsa.flux_model(pv, include_baseline=True))

    def run_nautilus(self, prior: Callable, loglikelihood: Callable, pool: Pool | tuple | None = None, n_networks: int = 8) -> tuple[NautilusSampler, dict]:
        """ Run nested sampling with Nautilus.

        Returns
        -------
        (sampler, results)
            The Nautilus sampler and a dict with evidence, posterior samples,
            log-weights/log-likelihoods, parameter names, and the best-fit model.
        """
        start_time = datetime.now()
        print(f"Start time: {start_time}", flush=True)

        filepath = os.path.join(self.cfg["PATH"]["output_dir"], 'checkpoint.hdf5')

        n_dim = len(self.exoiris.ps)
        sampler = NautilusSampler(
            prior, loglikelihood, 
            n_dim            = n_dim, 
            n_live           = self.cfg['SAMPLER']['n_live_points'], 
            n_networks       = n_networks, 
            n_batch          = 20 * self.cfg["SAMPLER"]["npools"], 
            enlarge_per_dim  = min(1 + (1.0 / n_dim), 1.1), 
            pool             = pool, 
            pass_dict        = False, 
            filepath         = filepath,
            resume           = self.cfg["SAMPLER"]["resume"],
        )
        sampler.run(verbose=True, n_eff=self.cfg["SAMPLER"]["n_effective"])

        end_time = datetime.now()
        delta_time = end_time - start_time
        
        print(f"End time: {end_time}")
        print(f"Time elapsed: {delta_time}", flush=True)

        samples, log_w, log_l = sampler.posterior()
        pnames = [p.name for p in self.exoiris.ps]
        maxlike_params = samples[log_l.argmax()]
        results = {
            'log_evidence': sampler.log_z,
            'log_evidence_error': 1 / np.sqrt(sampler.n_eff),
            'n_effective_samples': sampler.n_eff,
            'param_names': pnames,
            'maxlike_params': maxlike_params,
            **self._bestfit_results(maxlike_params),
            'posterior_samples': samples,
            'log_weights': log_w,
            'log_likelihoods': log_l,
        }
        odir = self.cfg["PATH"]["output_dir"]
        with open(os.path.join(odir, 'ns_results.pkl'), 'wb') as f:
            pickle.dump(results, f)
            print(f"Sampling results saved to {os.path.join(odir, 'ns_results.pkl')}")

        if os.path.exists(filepath):
            os.remove(filepath)

        print('log Z = {:.2f} +/- {:.2f}'.format(sampler.log_z, 1 / np.sqrt(sampler.n_eff)))
        print('Number of effective samples: {}'.format(sampler.n_eff))
        print('Sampling complete.')
        
        
        self.visual.plot_corners(samples=samples, weights=np.exp(log_w),
                     truths=maxlike_params, figname='corners.pdf')
        self.visual.plot_residuals(maxlike_params, figname='residuals.png')
        self.visual.plot_transmission_spectra(
            maxlike_params, figname='transmission_spectra.png',
            samples=samples, weights=np.exp(log_w - np.max(log_w)))

        return sampler, results

    def run_test(self, nsamples:int=3, seed:int=None):
        """
        Evaluate prior samples and return all samples and log-probabilities.
        """
        print("Running a quick sampling test...")

        ndim = len(self.exoiris._tsa.ps)
        
        if self.cfg['SAMPLER']['method'] == 'nautilus':
            rng = default_rng(seed)
            unit_cubes = rng.uniform(size=(nsamples, ndim))
            prior_params = [self.prior_transform(c) for c in unit_cubes]
            evaluate = self.lnlikelihood_ns
            evaluation_name = 'likelihood'

        elif self.cfg['SAMPLER']['method'] == 'emcee':
            prior_params = self.sample_from_prior(nsamples).reshape(nsamples, ndim)
            evaluate = self.lnposterior_mcmc
            evaluation_name = 'posterior'

        _ = evaluate(prior_params[0]) # warm-up
        pp = []
        start = perf_counter()
        pp.extend(evaluate(p) for p in prior_params)
        elapsed = perf_counter() - start
        average = f"{elapsed * 1000 / nsamples:.1f} ms" 

        for value in pp:
            print(f"lnprob = {value:.6e}")
        print(f"Average {evaluation_name} evaluation time: {average}")

        print("Test complete.") 
        return prior_params, pp

class RelicExoIris(ExoIris):
    def __init__(self, name: str, ldmodel, data: TSDataGroup | TSData,
            atmos_model: BaseAtmosphere, spec_resolving_power_files: list[str] = None,  
            tmpars: dict | None = None,
            circular_orbit: bool = True, noise_model: Literal["white_profiled", 
            "white_marginalized", "fixed_gp", "free_gp", "fixed_gp_2d", "free_gp_2d"] = 'white_profiled',
            gp2d=None,
        ):
        
        data = TSDataGroup([data]) if isinstance(data, TSData) else data

        for d in data:
            if any(~isfinite(d.fluxes[d.mask])):
                raise ValueError(f"The {d.name} data set flux array contains unmasked nonfinite values.")

            if any(~isfinite(d.errors[d.mask])):
                raise ValueError(f"The {d.name} data set error array contains unmasked nonfinite values.")

        ngs = array(data.noise_groups)
        if not ((ngs.min() == 0) and (ngs.max() + 1 == unique(ngs).size)):
            raise ValueError("The noise groups must start from 0 and be consecutive.")

        ogs = array(data.offset_groups)
        if not ((ogs.min() == 0) and (ogs.max() + 1 == unique(ogs).size)):
            raise ValueError("The offset groups must start from 0 and be consecutive.")

        egs = array(data.epoch_groups)
        if not ((egs.min() == 0) and (egs.max() + 1 == unique(egs).size)):
            raise ValueError("The epoch groups must start from 0 and be consecutive.")
 
        self._tsa = NewTSLPF(self, name, ldmodel, data, atmos_model=atmos_model, 
            spec_resolving_power_files=spec_resolving_power_files, tmpars=tmpars, noise_model=noise_model,
            circular_orbit=circular_orbit, gp2d=gp2d)
        self._wa: None | NewWhiteLPF = None

        self.nthreads: int = 1

        self.period: float | None = None
        self.zero_epoch: float | None = None
        self.transit_duration: float | None= None
        self._tref = floor(self.data.tmin)

        self._white_times: None | list[ndarray] = None
        self._white_fluxes: None | list[ndarray] = None
        self._white_errors: None | list[ndarray] = None
        self._white_models: None | list[ndarray] = None
        self.white_gp_models: None | list[ndarray] = None
        
class Priors:
    """ Callable prior transform mapping a unit cube to parameter space.

    Supported priors: uniform, unbounded-normal, and truncated-normal.
    """

    def __init__(self, prior_list: list[GParameter]):

        # initialize lists for different prior types
        u_idx, u_a, u_b = [], [], []
        n_idx, n_mean, n_std = [], [], []
        t_idx, t_a, t_b, t_mean, t_std = [], [], [], [], []

        for i, item in enumerate(prior_list):
            if isinstance(item.prior, UP):
                u_idx.append(i)
                u_a.append(item.prior.a)
                u_b.append(item.prior.b)
            elif isinstance(item.prior, NP):
                lb, ub = item.bounds
                mean, std = item.prior.mean, item.prior.std
                if isfinite(lb) and isfinite(ub):
                    # truncated normal
                    t_idx.append(i)
                    t_a.append((lb - mean) / std)
                    t_b.append((ub - mean) / std)
                    t_mean.append(mean)
                    t_std.append(std)
                else:
                    # unbounded normal
                    n_idx.append(i)
                    n_mean.append(mean)
                    n_std.append(std)
            else:
                raise TypeError(f"Unsupported prior type: {type(item.prior)}")

        self.u_idx = array(u_idx)
        self.u_a = array(u_a)
        self.u_b = array(u_b)

        self.n_idx = array(n_idx)
        self.n_mean = array(n_mean)
        self.n_std = array(n_std)

        self.tn_idx = array(t_idx)
        self.tn_a = array(t_a)
        self.tn_b = array(t_b)
        self.tn_mean = array(t_mean)
        self.tn_std = array(t_std)
 
    def __call__(self, cube):
        """ Transforms a unit cube to the parameter space defined by the priors. """
        cube = asarray(cube) 
        pv = empty_like(cube)

        if len(self.u_idx) > 0: # uniform priors
            pv[self.u_idx] = self.u_a + cube[self.u_idx] * (self.u_b - self.u_a)

        if len(self.n_idx) > 0: # normal priors
            pv[self.n_idx] = norm.ppf(
                cube[self.n_idx], loc=self.n_mean, scale=self.n_std
            )

        if len(self.tn_idx) > 0: # truncated normal priors
            pv[self.tn_idx] = truncnorm.ppf(
                cube[self.tn_idx],
                self.tn_a,
                self.tn_b,
                loc=self.tn_mean,
                scale=self.tn_std,
            )

        return pv

