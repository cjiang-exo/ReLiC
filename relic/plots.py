import corner 
import numpy as np
import matplotlib.pyplot as pl
import os   
from typing import TYPE_CHECKING
from numpy import ndarray, savetxt, sqrt
from astropy.visualization import ZScaleInterval 
from exoiris import TSData
from pytransit.orbits import fold

if TYPE_CHECKING:
    from .core import Relic

# Noise-model identifiers 
NM_WHITE_MARGINALIZED = 0
NM_GP_FIXED = 1
NM_GP_FREE = 2
NM_WHITE_PROFILED = 3

def _bin_gaps(left, right):
    """Yield uncovered intervals between retained bins, ignoring roundoff."""
    tol = 32 * np.finfo(float).eps * np.max(np.abs(left))
    idx = np.flatnonzero(left[1:] - right[:-1] > tol)
    return zip(right[idx], left[idx + 1])

def _blank_grid_gaps(ax, d):
 
    left, right = d._tm_l_edges, d._tm_r_edges
    if d.time.size > 1:
        cadence = np.median(np.diff(d.time))
        wide = (right - left) > 5 * cadence
        left = np.where(wide, d.time - 0.5 * cadence, left)
        right = np.where(wide, d.time + 0.5 * cadence, right)
    for start, stop in _bin_gaps(left, right):
        for panel in ax:
            panel.axvspan(start, stop, facecolor='white', lw=0, zorder=1)
    for start, stop in _bin_gaps(d._wl_l_edges, d._wl_r_edges):
        for panel in ax:
            panel.axhspan(start, stop, facecolor='white', lw=0, zorder=1)

class RelicVisualization:
    """Plot ReLic results and return figures after closing them."""

    def __init__(self, relic: 'Relic', savefig: bool = True):
        self.relic = relic  
        dpi = self.relic.cfg.get('PLOT', {}).get('dpi', 150)
        self.dpi = dpi
        self.save = savefig

    def _save_figure(self, fig, figname, message, suffix=''):
        try:
            if self.save:
                stem, extension = os.path.splitext(figname)
                outname = os.path.join(self.relic.cfg['PATH']['output_dir'], f'{stem}{suffix}{extension}')
                fig.savefig(outname, dpi=self.dpi)
                print(f'{message} {outname}.')
        finally:
            pl.close(fig)

    def plot_white(self, figname="white_fit.png"):
        """Plot the white-light curve fit against folded time in days."""
        white = self.relic.exoiris._wa
        ncols = self.relic.exoiris.data.size
        fig, axs = pl.subplots(3, ncols, figsize=(3 * ncols, 7.2),
                               sharey='row', sharex='col', squeeze=False)
        pv = white.best_fit
        period = pv[0]
        transit_centers = pv[white._sl_tc]
        transit = np.asarray(white.transit_model(pv)).reshape(-1)
        model = np.asarray(white.fitted_flux(pv)).reshape(-1)
        residuals = white.ofluxa - model
        detrended = transit + residuals
        duration = white.transit_duration

        for index, sl in enumerate(white.lcslices):
            center = transit_centers[self.relic.exoiris.data.epoch_groups[index]]
            time = fold(white.timea[sl], period, center)
            time_diff = np.diff(time)
            breaks = time_diff < 0
            if time_diff.size:
                breaks |= time_diff > 2 * np.median(time_diff)
            segments = np.split(np.arange(time.size), np.where(breaks)[0] + 1)

            axs[0, index].plot(time, white.ofluxa[sl], '.k', alpha=0.25)
            axs[1, index].plot(time, detrended[sl], '.k', alpha=0.25)
            axs[2, index].plot(time, residuals[sl], '.k', alpha=0.25)
            axs[0, index].set_title(self.relic.exoiris.data[index].name, fontsize='small')
            rmse_ppm = np.sqrt(np.mean(residuals[sl] ** 2)) * 1e6
            axs[2, index].text(0.05, 0.95, f'RMSE: {rmse_ppm:.1f} ppm',
                               transform=axs[2, index].transAxes, va='top')
            for segment in segments:
                axs[0, index].plot(time[segment], model[sl][segment], 'r', ms=1, zorder=9)
                axs[1, index].plot(time[segment], transit[sl][segment], 'r', ms=1, zorder=9)
            axs[2, index].axhline(0, ls='--', c='r', zorder=9)
            for ax in axs[:, index]: 
                for marker in (0, -0.5 * duration, 0.5 * duration):
                    ax.axvline(marker, ls='--', c='0.5')
            axs[2, index].set(xlabel='Time from mid-transit [d]', xlim=(-2*duration, 2*duration))

        for ax in axs[:2, 0]:
            ax.set_ylabel('Normalized flux')
        axs[2, 0].set_ylabel('Residuals')
        fig.tight_layout()
        self._save_figure(fig, figname, 'A preview of white light curve fit saved as')
        return fig

    def plot_2dfluxes(self, figname="fluxes.png"):
        """Plot the 2D (time & wavelength) fluxes for spectroscopic datasets."""
        figs = []
        for i, d in enumerate(self.relic.exoiris.data):
            if hasattr(d, 'response_function'):
                continue
            fig, ax = pl.subplots(2, 1, figsize=(4.8, 4.8))
            _t = d.time
            _w = d.wavelength

            zscale = ZScaleInterval(contrast=0.5)
            fluxes = np.where(d.mask, d.fluxes, np.nan)
            errors = np.where(d.mask, d.errors, np.nan)
            vmin, vmax = zscale.get_limits(fluxes)

            _im0 = ax[0].pcolormesh(_t, _w, fluxes, shading='auto', vmin=vmin, vmax=vmax, zorder=0)
            _im1 = ax[1].pcolormesh(_t, _w, errors*100, shading='auto', zorder=0)

            _blank_grid_gaps(ax, d)

            ax[0].set_title('Fluxes', fontsize='medium')
            ax[1].set_title('Errors [%]', fontsize='medium')
            [a.set_xlabel('Time [d]') for a in ax]
            [a.set_ylabel('Wavelength [micron]') for a in ax]

            fig.colorbar(_im0, ax=ax[0])
            fig.colorbar(_im1, ax=ax[1])

            transit_limits = d.ephemeris.transit_limits(d.time.mean())
            [ax[0].axvline(tl, ls='--', color='k', alpha=0.8) for tl in transit_limits]
            [ax[1].axvline(tl, ls='--', color='k', alpha=0.8) for tl in transit_limits]

            fig.tight_layout()
            height = fig.get_figheight() * self.dpi
            offset = (ax[0].get_position().y0 - ax[1].get_position().y0) * height
            shift = (offset - round(offset)) / height
            for panel in (ax[1], _im1.colorbar.ax):
                panel.set_position(panel.get_position().translated(0, shift))
            figs.append(fig)
            self._save_figure(fig, figname, 'A preview of 2D fluxes is saved as', suffix=f'_d{i}')
        return figs

    def plot_residuals(self, maxlike_params: ndarray, figname: str = "residuals.png"):
        """Plot best-fit spectroscopic fluxes and photometric light curves."""

        tsa = self.relic.exoiris._tsa

        if getattr(tsa, "is_gp2d", False):
            result = tsa.gp2d_results(maxlike_params)
            fmod, ffit = result["astrophysical_model"], result["bestfit_model"]
        else:
            fmod = tsa.flux_model(maxlike_params, include_baseline=False)
            ffit = tsa.flux_model(maxlike_params, include_baseline=True)

        figs = []
        for i, d in enumerate(self.relic.exoiris.data):
            if getattr(tsa, "is_gp2d", False):
                fresidual = result["residuals"][i]
                scale = result["gp_hyperparameters"][d.noise_group, 3]
                zres = fresidual / (tsa._gp2d[i].errors * scale)
            elif tsa._nm in (NM_WHITE_MARGINALIZED, NM_WHITE_PROFILED):
                wn_multiplier = maxlike_params[tsa._sl_wnm][d.noise_group]
                fresidual = d.fluxes - ffit[i]
                # fdetrend = fresidual + fmod[i]
                zres = fresidual / (d.errors * wn_multiplier)
            elif tsa._nm in (NM_GP_FIXED, NM_GP_FREE):  # using GP
                if tsa._nm == NM_GP_FREE:
                    gp_pv = 10 ** maxlike_params[tsa._sl_gp]
                    for n in self.relic.exoiris.data.noise_groups:
                        tsa.set_gp_hyperparameters(*gp_pv[n * 3:(n + 1) * 3], idata=n)
                fresidual = tsa._gp_flux[i] - fmod[i][tsa.data[i].mask]
                gp_trend = tsa._gp[i].predict(fresidual, tsa._gp_time[i])
                gp_residual = fresidual - gp_trend
                fresidual = np.full(fmod[i].shape, np.nan)
                fresidual[tsa.data[i].mask] = gp_residual
                # fdetrend = fresidual + fmod[i]
                zres = np.full(fmod[i].shape, np.nan)
                zres[tsa.data[i].mask] = gp_residual / sqrt(tsa._gp[i]._diag)

            if hasattr(d, 'response_function'):
                # Plot photometric light curves
                period = maxlike_params[tsa._sl_orbit][0]
                center = maxlike_params[tsa._sl_tcs][tsa.data.epoch_groups[i]]
                time = fold(d.time, period, center)
                duration = self.relic.cfg["PLANET"]["transit_duration_d"][0]
                transit = fmod[i][0]
                residual = fresidual[0]
                model = d.fluxes[0] - residual
                time_diff = np.diff(time)
                breaks = time_diff < 0
                if time_diff.size:
                    breaks |= time_diff > 2 * np.median(time_diff)
                segments = np.split(np.arange(time.size), np.where(breaks)[0] + 1)

                fig, ax = pl.subplots(3, 1, figsize=(4.8, 7.2), sharex=True)
                ax[0].plot(time, d.fluxes[0], '.k', alpha=0.25)
                ax[1].plot(time, transit + residual, '.k', alpha=0.25)
                ax[2].plot(time, residual, '.k', alpha=0.25)
                for segment in segments:
                    ax[0].plot(time[segment], model[segment], 'r', ms=1, zorder=9)
                    ax[1].plot(time[segment], transit[segment], 'r', ms=1, zorder=9)
                ax[2].axhline(0, ls='--', c='r', zorder=9)
                for axis in ax:
                    for marker in (0, -0.5 * duration, 0.5 * duration):
                        axis.axvline(marker, ls='--', c='0.5')
                ax[0].set_ylabel('Normalized flux')
                ax[1].set_ylabel('Normalized flux')
                ax[2].set(ylabel='Residuals', xlabel='Time from mid-transit [d]',
                          xlim=(-2 * duration, 2 * duration))
                fig.tight_layout()
                figs.append(fig)
                self._save_figure(fig, figname, 'A preview of residuals is saved as', suffix=f'_d{i}')
                continue

            fig, ax = pl.subplots(3, 1, figsize=(4.8, 7.2))

            zscale = ZScaleInterval(contrast=0.5)
            vmin, vmax = zscale.get_limits(d.fluxes)
            im_f = ax[0].pcolormesh(d.time, d.wavelength, d.fluxes, shading='auto', 
                                    vmin=vmin, vmax=vmax, zorder=0)
            vmin, vmax = zscale.get_limits(ffit[i])
            im_m = ax[1].pcolormesh(d.time, d.wavelength, ffit[i], shading='auto', 
                                    vmin=vmin, vmax=vmax, zorder=0)
            im_z = ax[2].pcolormesh(d.time, d.wavelength, zres, shading='auto',
                                    vmin=-4, vmax=4, cmap='RdYlBu_r', zorder=0)

            _blank_grid_gaps(ax, d)

            [a.set_xlabel('Time [BJD]') for a in ax]
            [a.set_ylabel('Wavelength [μm]') for a in ax]

            transit_limits = d.ephemeris.transit_limits(d.time.mean())
            [ax[0].axvline(tl, ls='--', color='k', alpha=0.8) for tl in transit_limits]
            [ax[1].axvline(tl, ls='--', color='k', alpha=0.8) for tl in transit_limits]
            [ax[2].axvline(tl, ls='--', color='k', alpha=0.8) for tl in transit_limits]

            fig.colorbar(im_f, ax=ax[0], label='Observed fluxes')
            fig.colorbar(im_m, ax=ax[1], label='Model fluxes')
            fig.colorbar(im_z, ax=ax[2], label='Residuals (sigma)')
            fig.tight_layout()
            figs.append(fig)

            self._save_figure(fig, figname, 'A preview of residuals is saved as', suffix=f'_d{i}')

        return figs
    
    def plot_corners(self, samples=None, weights=None, truths=None, figname="corners.pdf"):
        """Return one figure, or a dict of figures when split_corner_plots is enabled."""
        if samples is None:
            samples = self.relic.exoiris._tsa.sampler.flatchain

        labels = [p.name for p in self.relic.exoiris.ps]
        cfg = self.relic.cfg
        if not cfg.get('PLOTS', {}).get('split_corner_plots', False):
            return self._plot_corner(samples, labels, weights, truths, figname)

        print("Splitting corner plots into groups because PLOTS.split_corner_plots is set to True.")
        groups = {key: [] for key in ('transit', 'star', 'noise', 'atmosphere')}
        priors = cfg['PRIORS']
        membership = {name: key for key in groups for name in priors.get(key.upper(), {})}
        for index, name in enumerate(labels):
            group = membership.get(name)
            # ExoIris can supply default priors absent from the configuration.
            if group is None:
                if name in ('teff', 'logg', 'metal') or name.startswith(('ldc1_', 'ldc2_')):
                    group = 'star'
                elif name.startswith(('sigma_m_', 'gp_', 'gp2d_', 'bias_')):
                    group = 'noise'
                else:
                    group = 'transit'
            groups[group].append(index)

        figures = {}
        for group, indices in groups.items():
            if indices:
                figures[group] = self._plot_corner(
                    samples[:, indices], [labels[i] for i in indices], weights,
                    None if truths is None else [truths[i] for i in indices],
                    figname, suffix=f'_{group}')
        return figures

    def _plot_corner(self, samples, labels, weights, truths, figname, suffix=''): 
        single = len(labels) == 1
        fig = corner.corner(
            samples,
            labels=labels,
            weights=weights,
            truths=None if single else truths,
            show_titles=True, title_fmt='.4g',
            plot_datapoints=False, plot_density=True,
            range=0.999 * np.ones(samples.shape[1]),
            levels=[0.3935, 0.8647, 0.9889],
            quantiles=[0.16, 0.5, 0.84])

        if single and truths is not None and truths[0] is not None:
            fig.axes[0].axvline(truths[0], color='#4682b4')
        self._save_figure(fig, figname, 'A preview of posterior distributions is saved as', suffix=suffix)
        return fig

    def plot_ldprofiles(self, teff:float=None, logg:float=None,
                        metal:float=None, figname:str="ldprofiles.pdf"):
        """
        Plot each spectroscopic dataset and all photometric profiles separately.
        """

        _t = teff if teff is not None else self.relic.cfg['STAR']['teff'][0]
        _g = logg if logg is not None else self.relic.cfg['STAR']['logg'][0]
        _m = metal if metal is not None else self.relic.cfg['STAR']['metal'][0]
        _title = r'$T_{{\rm eff}}$={:.0f} K, $\log g$={:.2f}, [Fe/H]={:.2f}'.format(_t, _g, _m)
        model = self.relic.ldmodel
        profiles, _ = model(model.mu, np.array([_t, _g, _m]))
        datasets = self.relic.tsdata
        if isinstance(datasets, TSData):
            datasets = [datasets]

        figs = []
        photometry = []
        for index, (dataset, wlslice) in enumerate(zip(datasets, model.wlslices)):
            dataset_profiles = profiles[0, wlslice, :]
            if hasattr(dataset, 'response_function'):
                photometry.append((dataset.name, dataset_profiles[0]))
                continue

            fig, ax = pl.subplots()
            image = ax.pcolormesh(model.mu, model.wavelength[wlslice], dataset_profiles, shading='auto')
            fig.colorbar(image, ax=ax, label='Surface brightness')
            ax.set(xlabel='μ', ylabel=r'Wavelength [μm]', title=f'{dataset.name}\n{_title}')
            fig.tight_layout()
            figs.append(fig)
            self._save_figure(fig, figname, 'A preview of limb-darkening profiles is saved as', suffix=f'_d{index}')

        if photometry:
            fig, ax = pl.subplots()
            for name, profile in photometry:
                ax.plot(model.mu, profile, label=name)
            ax.set(xlabel='μ', ylabel='Surface brightness', title=_title)
            ax.legend()
            fig.tight_layout()
            figs.append(fig)
            self._save_figure(fig, figname, 'A preview of limb-darkening profiles is saved as', suffix='_photometry')
        return figs

    def plot_mcmc_lnprob(self, figname: str = "lnprob.png"):
        """ Plot the MCMC log-probability chains."""

        lnp: ndarray = self.relic.exoiris.sampler.get_log_prob()
        outputname = os.path.join(self.relic.cfg['PATH']['output_dir'], 'lnprob.txt')
        savetxt(outputname, lnp)
        print(f"Evolution of posterior probabilities saved as {outputname}.")

        fig, ax = pl.subplots(1, 1, figsize=(6, 4))
        ax.plot(lnp, c='k', lw=0.5, alpha=0.5)
        ax.set_xlabel(f'Iterations ({lnp.shape[0]} walkers)')
        ax.set_ylabel('Posterior probability')
        fig.tight_layout()
        self._save_figure(fig, figname, 'Evolution of posterior probability saved as')
        return fig

    def plot_transmission_spectra(self, maxlike_param:ndarray,
                                  figname:str="transmission_spectrum.png",
                                  samples=None, weights=None, draw_samples=200):
        """
        Plot the best-fit spectrum and posterior model standard deviations.
        """
        
        ts_modelmaxlike = 100 * self.relic.atmos_model(maxlike_param)  # transit depth [%]
 
        wavelengths = [d.wavelength for d in self.relic.tsdata]
        downsamplers = self.relic.exoiris._tsa.downsamplers

        ts_lowres = [ds.convolve_and_rebin(ts_modelmaxlike).copy() for ds in downsamplers] 

        if samples is None:
            samples = self.relic.exoiris._tsa.sampler.flatchain
        samples = np.asarray(samples)
        weights = np.ones(len(samples)) if weights is None else np.asarray(weights, dtype=float)
        if (samples.ndim != 2 or not len(samples) or weights.shape != (len(samples),)
                or not np.all(np.isfinite(weights)) or np.any(weights < 0) or not np.any(weights > 0)):
            raise ValueError('Posterior samples and weights must be nonempty and have valid weights.')
        weights = weights / np.max(weights)
        indices = np.random.default_rng().choice(len(samples), size=draw_samples, replace=True,
                                                 p=weights / weights.sum())

        means = [np.zeros_like(ts, dtype=float) for ts in ts_lowres]
        variances = [np.zeros_like(ts, dtype=float) for ts in ts_lowres]
        for count, sample_index in enumerate(indices, start=1):
            model = 100 * self.relic.atmos_model(samples[sample_index])
            for index, ds in enumerate(downsamplers):
                lowres = ds.convolve_and_rebin(model)
                delta = lowres - means[index]
                means[index] += delta / count
                variances[index] += delta * (lowres - means[index])
        uncertainties = [np.sqrt(variance / len(indices)) for variance in variances]

        fig, ax = pl.subplots(1, 1, figsize=(6, 4))

        for dataset, wl, ts, uncertainty in zip(self.relic.tsdata, wavelengths, ts_lowres, uncertainties):
            marker = 'o' if hasattr(dataset, 'response_function') else None
            _a_lowres, = ax.plot(wl, ts, lw=1, marker=marker, label='data-resolution', color='#5e3c99')
            ax.errorbar(wl, ts, yerr=uncertainty, lw=1, alpha=0.3, ms=0, fmt='.k')

        ax.set_xlabel('Wavelength [micron]')
        ax.set_ylabel('Transit depth (%)')
        ax.legend([_a_lowres], ['best-fit'], loc='best', fontsize=8) 
        fig.tight_layout()
        self._save_figure(fig, figname, 'A preview of transmission spectra is saved as')
        return fig
