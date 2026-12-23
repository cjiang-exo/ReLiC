import numpy as np

def drop_incomplete(d):
    """Remove whole exposures, including their time edges and metadata."""
    valid = d.mask & np.isfinite(d.fluxes) & np.isfinite(d.errors) & (d.errors > 0)
    keep = valid.all(axis=0) & np.isfinite(d.time)
    if keep.sum() < 2:
        raise ValueError(f"{d.name}: fewer than two complete GP exposures")
    if not keep.all():
        print(f"{d.name}: dropping {(~keep).sum()}/{keep.size} incomplete exposures")
        d.mask[:, ~keep] = False
        d.remove_fully_masked()


def prepare_grid(d):
    if hasattr(d, "response_function") or d.nwl < 2:
        raise ValueError("GP2D requires spectroscopic data with at least two channels")
    drop_incomplete(d)
    if not d.transit_mask.any():
        raise ValueError(f"{d.name}: GP normalization needs out-of-transit exposures")
    scale = np.median(d.fluxes[:, d.transit_mask], axis=1, keepdims=True)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError(f"{d.name}: invalid out-of-transit median")
    d.fluxes = d.fluxes / scale
    d.errors = d.errors / scale
    # Match ExoIris's 10-MAD clipping without rejecting zero-scatter columns.
    dev = np.abs(d.fluxes - np.median(d.fluxes, axis=0))
    mad = np.median(dev, axis=0)
    d.mask &= (mad == 0) | (dev < 10 * 1.482602218505602 * mad)
    drop_incomplete(d)


class LuasGP2D:
    """Matérn-3/2 product plus separable measurement variance."""

    def __init__(self, d, solver="lasrach"):
        if solver not in ("lasrach", "luas"):
            raise ValueError("GP2D.solver must be lasrach or luas")
        self.solver = solver
        self.x = np.asarray(d.wavelength, dtype=float)
        self.t = np.asarray(d.time, dtype=float) - d.time[0]
        for axis in (self.x, self.t):
            if axis.size < 2 or not np.isfinite(axis).all() or (np.diff(axis) <= 0).any():
                raise ValueError(f"{d.name}: GP axes must be finite and strictly increasing")
        if not d.mask.all() or not np.isfinite(d.errors).all() or (d.errors <= 0).any():
            raise ValueError(f"{d.name}: GP2D requires complete data and positive errors")
        # Least squares projection of log standard deviations onto row + column.
        log_e = np.log(np.asarray(d.errors, dtype=float))
        self.a = np.exp(log_e.mean(axis=1))
        self.b = np.exp(log_e.mean(axis=0) - log_e.mean())
        delta = np.abs(self.errors / d.errors - 1)
        self.error_p95, self.error_max = np.percentile(delta, [95, 100])
        print(f"{d.name}: separable error relative deviations "
              f"p95={self.error_p95:.3%}, max={self.error_max:.3%}")
        self._gp = None

    @property
    def errors(self):
        return np.outer(self.a, self.b)

    def __getstate__(self):
        # Rebuild compiled functions locally in spawned workers.
        return dict(vars(self), _gp=None)

    def _build(self, params):
        try:
            import jax
            import jax.numpy as jnp
            import luas
        except ImportError as exc:
            raise ImportError("Install RELIC's gp2d extra with pip install -e '.[gp2d]'") from exc
        jax.config.update("jax_enable_x64", True)
        kernels = luas.kernels
        fast = self.solver == "lasrach"
        time_kernel = kernels.quasisep if fast else kernels
        a, b = jnp.asarray(self.a), jnp.asarray(self.b)

        def kernel(p, X):
            amp, rho_t, rho_wl, multiplier = p
            noise = (kernels.Noise(a * multiplier), time_kernel.Noise(b))
            signal = (amp**2 * kernels.Matern32(rho_wl), time_kernel.Matern32(rho_t))
            return noise, signal

        options = dict(use_kernel=luas.LuasLasrachKernel, fast_dim=1) if fast else dict(use_kernel=luas.LuasKernel)
        self._gp = luas.GP(jnp.asarray(params), (jnp.asarray(self.x), jnp.asarray(self.t)),
                           kf=kernel, verbose=False, **options)

    def log_likelihood(self, residuals, params):
        if self._gp is None:
            self._build(params)
        return float(self._gp.logL(params, residuals))

    def predict(self, residuals, params):
        """Exact latent mean and marginal std at observed points, for output only.

        Whiten by the separable errors. Each signal eigenvalue v then has
        posterior variance v/(1+v), also the shrinkage of that residual mode.
        """
        def modes(axis, scale, noise):
            z = np.sqrt(3) * np.abs(np.subtract.outer(axis, axis)) / scale
            k = (1 + z) * np.exp(-z) / np.outer(noise, noise)
            vals, vecs = np.linalg.eigh(k)
            return np.maximum(vals, 0), vecs

        amp, rho_t, rho_wl, multiplier = params
        l, u = modes(self.x, rho_wl, self.a * multiplier)
        t, v = modes(self.t, rho_t, self.b)
        var = amp**2 * np.outer(l, t)
        weights = var / (1 + var)
        errors = self.errors * multiplier
        mean = u @ (weights * (u.T @ (residuals / errors) @ v)) @ v.T
        variance = (u**2) @ weights @ (v**2).T
        return errors * mean, errors * np.sqrt(variance)
