import numpy as np
from celerite2 import GaussianProcess, terms
from celerite2.numpy import LinAlgError as GPError
 
from matplotlib.figure import Figure
from matplotlib.pyplot import subplots, setp 
from numpy.linalg import lstsq, LinAlgError 
from numpy import ( array, average, atleast_2d, diff, floor, isfinite, isscalar, inf, log10, nan, repeat, sqrt, squeeze, unique, where, ndarray, zeros_like, ones_like,  nanquantile)
from scipy.optimize import minimize
from pytransit import BaseLPF
from pytransit.orbits import as_from_rhop, i_from_ba, fold, i_from_baew, d_from_pkaiews, epoch
from pytransit.param import GParameter, NormalPrior as NP, UniformPrior as UP, PParameter
from pytransit.lpf.lpf import map_ldc

from .tslpf import NewTSLPF, NM_GP2D_FIXED

class NewWhiteLPF(BaseLPF):
    """One white passband per noise group, with separate GP draws per dataset."""

    def __init__(self, tsa: NewTSLPF, covariates: list[ndarray] = None):
        self._white_gp = tsa.is_gp2d
        self._use_baseline = not self._white_gp
        self._fixed_white = None

        if covariates is None:
            covariates = [d.covs for d in tsa.data]
 
        fluxes, times, errors = [], [], []
        for i, (t, f, e, cov) in enumerate(zip(tsa.data.times, tsa.data.fluxes, tsa.data.errors, covariates)):
            if self._white_gp:
                # The separable errors give time-independent wavelength weights.
                e = tsa._gp2d[i].errors
            weights = where(isfinite(f) & isfinite(e), 1/e**2, 0.0)
            mf = average(where(isfinite(f), f, 0), axis=0, weights=weights)
            me = sqrt(1 / weights.sum(0))
            m = isfinite(mf) & isfinite(me)
            times.append(t[m])
            fluxes.append(mf[m])
            errors.append(me[m])  
            covariates[i] = None if cov is None else cov[m]
        self.std_errors = errors
        self.neps = max(tsa.data.epoch_groups) + 1
        self.covariates = covariates

        pbs = unique(tsa.data.noise_groups).astype('<U21')
        super().__init__('white', pbs, times, fluxes, covariates=None if self._white_gp else self.covariates,
            wnids=tsa.data.noise_groups, pbids=tsa.data.noise_groups)

        self.tm.epids = array(tsa.data.epoch_groups)

        for i in range(self.neps):
            self.set_prior(f'tc_{i:02d}', tsa.ps[tsa.ps.find_pid(f'tc_{i:02d}')].prior)
        self.set_prior('p', tsa.ps[tsa.ps.find_pid('p')].prior)
        self.set_prior('rho', tsa.ps[tsa.ps.find_pid('rho')].prior)
        self.set_prior('b', tsa.ps[tsa.ps.find_pid('b')].prior) 
        if self._white_gp:
            self._init_white_gp(tsa)
        else:
            ngids = tsa.data.noise_groups[self.lcids]
            for i in range(tsa.data.n_noise_groups):
                self.set_prior(f'wn_loge_{i}', 'NP', log10(diff(self.ofluxa[ngids==i]).std() / sqrt(2)), 0.1)

        self._baseline_models = ones_like(self.ofluxa)

    def _init_lnlikelihood(self):
        if self._white_gp:
            self._add_lnlikelihood_model(self._gp_loglike)
        else:
            super()._init_lnlikelihood()

    def _init_white_gp(self, tsa):
        self._gp_times = [t - t[0] for t in self.times]
        if tsa._nm == NM_GP2D_FIXED:
            self._fixed_white = [
                gp.white_parameters(tsa._fixed_gp2d[group])
                for gp, group in zip(tsa._gp2d, self.noise_ids)
            ]
            return

        # Each passband fits an effective white amplitude, using the group's
        # configured priors but no wavelength correlation length.
        pars = []
        for i in range(self.npb):
            for name, unit, bounds in (("gp2d_lg_sigma", "log10(flux)", (-inf, inf)),
                                       ("gp2d_lg_rho_t", "log10(day)", (-inf, inf)),
                                       ("sigma_m", "", (0, inf))):
                key = f"{name}_{i:02d}"
                prior = tsa.ps[tsa.ps.find_pid(key)].prior
                pars.append(GParameter(key.replace("gp2d", "white_gp"), key, unit, prior, bounds))
        self.ps.thaw()
        self.ps.add_global_block("white_gp", pars)
        self._sl_white_gp = self.ps.blocks[-1].slice
        self.ps.freeze()

    def _gp_for_curve(self, pv, i):
        if self._fixed_white is None:
            params = pv[self._sl_white_gp].reshape(-1, 3)
            log_sigma, log_rho, multiplier = params[self.noise_ids[i]]
            sigma, rho = 10.0**log_sigma, 10.0**log_rho
        else:
            sigma, rho, multiplier = self._fixed_white[i]
        gp = GaussianProcess(terms.Matern32Term(sigma=sigma, rho=rho))
        gp.compute(self._gp_times[i], diag=(multiplier * self.std_errors[i])**2)
        return gp

    def _gp_loglike(self, pvp, model):
        # Independent realizations even when datasets share hyperparameters.
        pvp = atleast_2d(pvp)
        result = np.full(len(pvp), -inf)
        for j, (pv, transit) in enumerate(zip(pvp, atleast_2d(model))):
            if not isfinite(transit).all():
                continue
            try:
                result[j] = sum(
                    self._gp_for_curve(pv, i).log_likelihood(self.ofluxa[sl] - transit[sl])
                    for i, sl in enumerate(self.lcslices)
                )
            except GPError:
                continue
        return result

    def fitted_flux(self, pv):
        """Conditional mean for plots only. Likelihood marginalizes over the GP."""
        if not self._white_gp:
            return self.flux_model(pv)
        model = self.transit_model(pv).reshape(-1).copy()
        for i, sl in enumerate(self.lcslices):
            model[sl] += self._gp_for_curve(pv, i).predict(self.ofluxa[sl] - model[sl])
        return model

    def _init_p_orbit(self):
        """Orbit parameter initialisation.
        """
        porbit = [
            GParameter('p', 'period', 'd', NP(1.0, 1e-5), (0, inf)),
            GParameter('rho', 'stellar_density', 'g/cm^3', UP(0.1, 25.0), (0, inf)),
            GParameter('b', 'impact_parameter', 'R_s', UP(0.0, 1.0), (0, 1))]
        self.ps.add_global_block('orbit', porbit)

        ptc = [GParameter(f'tc_{i:02d}', f'transit_center_{i:02d}', '-', NP(0.0, 0.1), (-inf, inf)) for i in
               range(self.neps)]
        self.ps.add_global_block('tc', ptc)
        self._pid_tc = repeat(self.ps.blocks[-1].start, self.nlc)
        self._start_tc = self.ps.blocks[-1].start
        self._sl_tc = self.ps.blocks[-1].slice

    def _init_p_planet(self):
        """Planet parameter initialisation.
        """ 
        pk2 = []
        for i, pb in enumerate(self.passbands):
            flux = self.ofluxa[self.pbids[self.lcids] == i] if self._white_gp else self.fluxes[0]
            depth = nanquantile(flux, 0.95) - nanquantile(flux, 0.05)
            if self._white_gp and depth == 0:
                # A short transit may occupy fewer than 5% of the samples.
                depth = max(np.ptp(flux), np.median(self.std_errors[np.flatnonzero(self.pbids == i)[0]]))
            pk2.append(PParameter(f'k2_{pb}', 'area_ratio', 'A_s', UP(0.3*depth, 3*depth), (0, inf)))
        self.ps.add_passband_block('k2', 1, self.npb, pk2)
        self._pid_k2 = self.ps.blocks[-1].start + np.arange(self.npb)
        self._start_k2 = self.ps.blocks[-1].start
        self._sl_k2 = self.ps.blocks[-1].slice

    def transit_model(self, pv):
        pv = atleast_2d(pv)
        ldc = map_ldc(pv[:, self._sl_ld])
        zero_epoch = pv[:, self._sl_tc] - self._tref
        period = pv[:, 0]
        smaxis = as_from_rhop(pv[:, 1], period)
        inclination = i_from_ba(pv[:, 2], smaxis)
        radius_ratio = sqrt(pv[:, self._sl_k2])
        return self.tm.evaluate(radius_ratio, ldc, zero_epoch, period, smaxis, inclination)

    def baseline(self, mtransit):
        mtransit = atleast_2d(mtransit)
        npv = mtransit.shape[0] # number of parameter vectors
        if (self._baseline_models is None) or (self._baseline_models.shape[0] != npv):
            self._baseline_models = zeros_like(mtransit)
        for ipv in range(npv):
            for ilc, f in enumerate(self.fluxes):
                res = f / mtransit[ipv, self.lcids == ilc]
                _cov = self.covariates[ilc]
                try:
                    coeffs = lstsq(_cov, res)[0]
                    self._baseline_models[ipv, self.lcids == ilc] = (_cov @ coeffs).T
                except LinAlgError:
                    self._baseline_models[ipv, self.lcids == ilc] = nan

        return self._baseline_models 
    
    def flux_model(self, pv, add_baseline:bool=True):
        mtransit = self.transit_model(pv)
        if add_baseline and self._use_baseline:
            baseline = self.baseline(mtransit)
        else:
            baseline = ones_like(mtransit)
        return squeeze(baseline * mtransit)

    def lnposterior(self, pv):
        lnp = self.lnprior(pv)

        if isscalar(lnp):
            if isfinite(lnp):
                lnp += self.lnlikelihood(pv)[0]
            return lnp if isfinite(lnp) else -inf 

        mask = isfinite(lnp) 
        if mask.any():
            lnp[mask] += self.lnlikelihood(pv[mask])
        return where(isfinite(lnp), lnp, -inf)

    def optimize(self, pv0=None, method='powell', maxfev: int = 5000):
        if pv0 is None:
            if self.de is not None:
                pv0 = self.de.minimum_location
            else:
                pv0 = self.ps.mean_pv
        res = minimize(lambda pv: -self.lnposterior(pv), pv0, method=method, options={'maxfev':maxfev})
        self._local_minimization = res
        self.best_fit = res.x if isfinite(res.fun) and -res.fun >= self.lnposterior(pv0) else pv0

    @property
    def transit_center(self):
        pv = self.best_fit
        return pv[3] + pv[0]*epoch(self.times[0].mean(), pv[3], pv[0])

    @property
    def transit_duration(self):
        pv = self.best_fit
        a = as_from_rhop(pv[1], pv[0])
        i = i_from_ba(pv[2], a)
        t14 = d_from_pkaiews(pv[0], sqrt(pv[self._start_k2]), a, i, 0., 0., 1, 14)
        return t14

    def plot(self, axs=None, figsize=None, ncols=2) -> Figure:
        if axs is None:
            nrows, ncols = 3, self.nlc 
            fig, axs = subplots(nrows, ncols, figsize=figsize, sharey='row', sharex='col', squeeze=False, constrained_layout=True)
        else:
            fig = axs[0].get_figure()

        pv = self.best_fit
        mtransit = squeeze(self.transit_model(pv))
        mflux = squeeze(self.fitted_flux(pv))
        whitenoise = self.ofluxa - mflux
        detrendedflux = mtransit + whitenoise
        t14 = self.transit_duration
        
        for i, sl in enumerate(self.lcslices):
            
            tref = floor(self.timea[sl].min()) 
            center = pv[self._sl_tc][self.tm.epids[i]]
            tc = center + pv[0]*epoch(self.times[i].mean(), center, pv[0])

            ax_raw = axs[0][i]
            ax_raw.plot(self.timea[sl] - tref, self.ofluxa[sl], '.k', alpha=0.25)
            ax_raw.plot(self.timea[sl] - tref, mflux[sl], 'r', zorder=9)  

            ax_detrended = axs[1][i]
            ax_detrended.plot(self.timea[sl] - tref, detrendedflux[sl], '.k', alpha=0.25)
            ax_detrended.plot(self.timea[sl] - tref, mtransit[sl], 'r', zorder=9)  

            ax_noise = axs[2][i]
            ax_noise.plot(self.timea[sl] - tref, whitenoise[sl], '.k', alpha=0.25)
            ax_noise.axhline(0, ls='--', c='r', zorder=9)

            setp(ax_noise, xlabel=f'Time - {tref:.0f} [BJD]', xlim=(self.times[i].min()-tref, self.times[i].max()-tref))

            for irow in range(3):
                axs[irow][i].axvline(tc - tref, ls='--', c='0.5')
                axs[irow][i].axvline(tc - tref - 0.5*t14, ls='--', c='0.5')
                axs[irow][i].axvline(tc - tref + 0.5*t14, ls='--', c='0.5')

        setp(axs[:, 0], ylabel='Normalized flux')
        return fig
