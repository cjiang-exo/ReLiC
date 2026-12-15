"""ReLic: atmospheric Retrievals using spectral Light Curves."""

import os
import sys

# The single-host launchers use fork. Optional MPI auto-detection in scientific
# dependencies starts a progress thread even without mpiexec. Select their
# serial import paths only for these launchers, then restore import resolution.
_serial = os.environ.get("RELIC_SINGLE_HOST") == "1" and "mpi4py" not in sys.modules
if _serial:
    sys.modules["mpi4py"] = None
try:
    from .core import Priors, Relic, RelicExoIris
finally:
    if _serial:
        del sys.modules["mpi4py"]
from .tslpf import NewTSLPF
from .white import NewWhiteLPF
from .atmosphere import (
    BaseAtmosphere,
    GuillotFastChem,
    IsothermalEqChem,
    IsothermalFastChem,
    IsothermalFreeChem, 
    M09FastChem,
    M09FreeChem,
)
from .utils import (
    generate_covariates,
    get_maxlike_estimates,
    print_elapsed_time,
    optimize_parallelization,
    replace_outliers,
    SpectrumDownsampler,
)
from .physics import calc_teq, get_temperatures_g10, get_temperatures_m09
from .plots import RelicVisualization

__all__ = [
    "BaseAtmosphere",
    "GuillotFastChem",
    "IsothermalEqChem",
    "IsothermalFastChem",
    "IsothermalFreeChem",
    "M09FastChem",
    "M09FreeChem",
    "NewTSLPF",
    "NewWhiteLPF",
    "Priors",
    "Relic",
    "RelicExoIris",
    "RelicVisualization",
    "SpectrumDownsampler",
    "calc_teq",
    "generate_covariates",
    "get_maxlike_estimates",
    "get_temperatures_g10",
    "get_temperatures_m09",
    "optimize_parallelization",
    "print_elapsed_time",
    "replace_outliers",
]
