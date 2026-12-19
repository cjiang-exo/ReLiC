"""Run with RELIC_TEST_PRT=1 and local POKAZATEL R1000/R1e5 and CIA data."""
import os
from unittest.mock import patch

import numpy as np
import pytest

from relic.atmosphere import IsothermalFreeChem
from petitRADTRANS.radtrans import Radtrans


@pytest.mark.skipif(not os.getenv("RELIC_TEST_PRT"), reason="requires pRT opacity tables")
@pytest.mark.parametrize("mode", ["lbl", "c-k"])
def test_transmission(mode):
    cfg = dict(
        ATMOSPHERE=dict(pressure_bounds_log10bar=[-8, 2], pressure_layers=24,
                        chemical_species=["H2O"], rayleigh_species=[],
                        continuum_species=["H2--H2", "H2--He"], opacity_mode=mode,
                        wavelength_bounds_micron=[1., 1.02]),
        FIXED_PARAMETERS=dict(planet_radius_rjup=1., star_radius_rsun=1.))
    pv = np.array([1., -2., -1., .4, 1., 1300., -3.])
    model = IsothermalFreeChem(cfg)
    model._sl_atm = slice(None)
    y, extra = model(pv, return_contribution=True)
    contribution = extra["transmission_contribution"]
    assert isinstance(y, np.ndarray) and isinstance(contribution, np.ndarray)
    assert contribution.shape == (24, y.size)
    assert np.isfinite(contribution).all()
    np.testing.assert_allclose(y, model(pv), rtol=1e-10)
    if mode == "c-k":
        # pRT 3.3.3 on the same input without Rayleigh scattering.
        np.testing.assert_allclose(y, BASELINE, rtol=0, atol=1e-9)
    else:
        with patch("relic.atmosphere.make_radtrans",
                   lambda cfg, **kw: Radtrans(scattering_in_emission=False, **kw)):
            full = IsothermalFreeChem(cfg)
        full._sl_atm = slice(None)
        ref, outputs = full(pv, return_contribution=True)
        np.testing.assert_array_equal(model.wavelengths, full.wavelengths)
        np.testing.assert_allclose(y, ref, rtol=1e-10)
        np.testing.assert_allclose(contribution, outputs["transmission_contribution"],
                                   atol=1e-12, rtol=0)


BASELINE = [
    0.009946425304254313, 0.009944936011508233, 0.009946947473250145, 0.009948571493072982,
    0.009939225534568758, 0.009936319910413985, 0.00994096241263248, 0.0099383066388822,
    0.009936753160875523, 0.009935845145147762, 0.009926310198176833, 0.009931087095027257,
    0.009929974568340228, 0.009922652590440255, 0.009932291019961601, 0.009924017517293948,
    0.009914561780198845, 0.009927798201657762, 0.009919964451102662, 0.00991807404741769,
]
