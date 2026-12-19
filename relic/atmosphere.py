""" 
This is where users define their own atmospheric models.
"""

import os
from astropy import constants as const
from numpy import array, full_like, logspace, ndarray, where, zeros_like, zeros
from petitRADTRANS.physical_constants import m_jup, r_jup_mean, r_sun, G as g_const
from .chunks import make_radtrans, transit_radii
from petitRADTRANS.chemistry.pre_calculated_chemistry import PreCalculatedEquilibriumChemistryTable
from petitRADTRANS.chemistry.utils import compute_mean_molar_masses
from pytransit.orbits import as_from_rhop
import pyfastchem as fc

from relic.physics import get_temperatures_g10, get_temperatures_m09

KB = const.k_B.cgs.value

class BaseAtmosphere:
    """ Abstract base class for user-defined atmosphere models. """

    def __init__(self, config: dict):
        self.cfg                    = config
        self._sl_atm: slice         = None # slice for atmospheric parameters in the parameter vector
        self.pressures_bar: ndarray = None # pressure in bar 
        self.wavelengths: ndarray   = None # wavelengths in micron 

    def __call__(self, pv: ndarray) -> ndarray:
        """ Given a parameter vector, return a transmission or emission spectra. """
        raise NotImplementedError()

    @staticmethod
    def get_temperatures(*args, **kwargs) -> ndarray:
        """ Calculate a temperature-pressure profile. """
        raise NotImplementedError()

    def _transit_radii(self, **kwargs):
        # pRT 4 treats analytic clouds as global unless explicitly made patchy.
        wavelengths, radii, extra = transit_radii(
            self.radtrans, make_analytical_clouds_patchy=True, **kwargs)
        return wavelengths, array(radii), {key: array(value) for key, value in extra.items()}

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
class IsothermalFreeChem(BaseAtmosphere):
    """ Isothermal T-P profile with free chemistry."""

    def __init__(self, cfg):
        """ Initialize petitRADTRANS and some constants """
        super().__init__(cfg) 

        self.pressures_bar = logspace(
            *cfg["ATMOSPHERE"]["pressure_bounds_log10bar"], 
            cfg["ATMOSPHERE"]["pressure_layers"]
        )
        self.radtrans = make_radtrans(cfg["ATMOSPHERE"],
            pressures                  = self.pressures_bar,
            wavelength_boundaries      = cfg["ATMOSPHERE"]["wavelength_bounds_micron"],
            line_species               = cfg["ATMOSPHERE"]["chemical_species"], 
            rayleigh_species           = cfg["ATMOSPHERE"]["rayleigh_species"],
            gas_continuum_contributors = cfg["ATMOSPHERE"]["continuum_species"],
            line_opacity_mode          = cfg["ATMOSPHERE"]["opacity_mode"], 
        ) 

        self.mass_fractions = {
            "H2": full_like(self.pressures_bar, 0.762),
            "He": full_like(self.pressures_bar, 0.238),
        }
        self.mass_fractions.update({
            sp: full_like(self.pressures_bar, 1e-3) for sp in self.radtrans.line_species
        })

        self.wavelengths      = array(self.radtrans.get_wavelengths()) * 1e4 # micron
        self.planet_radius_cm = cfg["FIXED_PARAMETERS"]["planet_radius_rjup"] * r_jup_mean
        self.star_radius_cm   = cfg["FIXED_PARAMETERS"]["star_radius_rsun"] * r_sun
        self._cgravity        = g_const * m_jup / self.planet_radius_cm**2 

    def __call__(self, pv: ndarray, return_contribution: bool = False) -> ndarray:
        """ Input pv and return transit depths.
        If return_contribution=True, additionally return transmission contribution."""

        atm_params      = pv[self._sl_atm]
        ref_gravity     = atm_params[0] * self._cgravity # cgs
        ref_pressure    = 10.0**atm_params[1] # bar
        cloudtop_pbar   = 10.0**atm_params[2] # bar
        cloud_fraction  = atm_params[3] 
        haze_factor     = 10.0**atm_params[4]

        temperatures = self.get_temperatures(self.pressures_bar, atm_params[5])

        line_species = self.radtrans.line_species
        mmrs = 10.0 ** atm_params[6:6+len(line_species)]

        for sp, mmr in zip(line_species, mmrs):
            self.mass_fractions[sp][:] = mmr

        # Normalize the mass fractions to ensure they sum to 1.
        _msum = float(mmrs.sum())
        if _msum <= 1.0:
            h2_he = 1.0 - _msum
            self.mass_fractions["H2"][:] = 0.762 * h2_he
            self.mass_fractions["He"][:] = 0.238 * h2_he
        else:
            self.mass_fractions["H2"][:] = 0.0
            self.mass_fractions["He"][:] = 0.0
            for sp in line_species:
                self.mass_fractions[sp] /= _msum

        mmw = compute_mean_molar_masses(self.mass_fractions)

        _, transit_radius_cm, _add = self._transit_radii(
            temperatures                = temperatures,
            mass_fractions              = self.mass_fractions,
            mean_molar_masses           = mmw,
            reference_gravity           = ref_gravity,
            planet_radius               = self.planet_radius_cm,
            reference_pressure          = ref_pressure,
            opaque_cloud_top_pressure   = cloudtop_pbar,
            cloud_fraction              = cloud_fraction,
            haze_factor                 = haze_factor,
            return_contribution         = return_contribution,
        ) 
        transit_depths = (transit_radius_cm / self.star_radius_cm)**2

        if not return_contribution:
            return transit_depths
        return transit_depths, _add

    @staticmethod
    def get_temperatures(pbar: ndarray, temperature: float,) -> ndarray:
        """
        Isothermal temperature profile
        """
        temperatures = full_like(pbar, temperature)
        return temperatures
    

class IsothermalEqChem(BaseAtmosphere):
    """Isothermal T-P profile with pRT pre-calculated equilibrium chemistry."""

    def __init__(self, cfg): 
        super().__init__(cfg) 

        self.pressures_bar = logspace(
            *cfg["ATMOSPHERE"]["pressure_bounds_log10bar"], 
            cfg["ATMOSPHERE"]["pressure_layers"]
        )
        self.radtrans = make_radtrans(cfg["ATMOSPHERE"],
            pressures                  = self.pressures_bar,
            wavelength_boundaries      = cfg["ATMOSPHERE"]["wavelength_bounds_micron"],
            line_species               = cfg["ATMOSPHERE"]["chemical_species"], 
            rayleigh_species           = cfg["ATMOSPHERE"]["rayleigh_species"],
            gas_continuum_contributors = cfg["ATMOSPHERE"]["continuum_species"],
            line_opacity_mode          = cfg["ATMOSPHERE"]["opacity_mode"], 
        )
        self.chem = PreCalculatedEquilibriumChemistryTable() 

        _ = self.chem.interpolate_mass_fractions(
            co_ratios           = full_like(self.pressures_bar, 0.5),
            log10_metallicities = full_like(self.pressures_bar, 0.0),
            temperatures        = full_like(self.pressures_bar, 1000),
            pressures           = self.pressures_bar,
            full                = False
        )

        self.wavelengths      = array(self.radtrans.get_wavelengths()) * 1e4 # micron
        self.planet_radius_cm = cfg["FIXED_PARAMETERS"]["planet_radius_rjup"] * r_jup_mean
        self.star_radius_cm   = cfg["FIXED_PARAMETERS"]["star_radius_rsun"] * r_sun
        self.quench_id        = where(self.pressures_bar >= 5E-8)[0][0]
        self._cgravity        = g_const * m_jup / self.planet_radius_cm**2 

    def __call__(self, pv: ndarray, return_contribution: bool = False) -> ndarray:
        """ Input pv and return transit depths.
        If return_contribution=True, additionally return transmission contribution."""

        atm_params      = pv[self._sl_atm]
        ref_gravity     = atm_params[0] * self._cgravity # cgs
        ref_pressure    = 10**atm_params[1] # bar
        cloudtop_pbar   = 10**atm_params[2] # bar
        cloud_fraction  = atm_params[3] 

        temperatures = self.get_temperatures(self.pressures_bar, atm_params[4])

        # Assume equilibrium chemistry
        metallicities = full_like(self.pressures_bar, atm_params[5])
        co_ratios = full_like(self.pressures_bar, atm_params[6])
        mass_fractions = self.chem.interpolate_mass_fractions(
            co_ratios           = co_ratios,
            log10_metallicities = metallicities,
            temperatures        = temperatures,
            pressures           = self.pressures_bar, 
            full                = False,
        ) 

        # quenching the chemistry above 5e-8 bar
        for sp in self.radtrans.line_species:
            mass_fractions[sp] = array(mass_fractions[sp])
            mass_fractions[sp][:self.quench_id] = mass_fractions[sp][self.quench_id]

        mmw = compute_mean_molar_masses(mass_fractions)

        # allow for partial cloud coverage
        _, transit_radius_cm, _add = self._transit_radii(
            temperatures                = temperatures,
            mass_fractions              = mass_fractions,
            mean_molar_masses           = mmw,
            reference_gravity           = ref_gravity,
            planet_radius               = self.planet_radius_cm,
            reference_pressure          = ref_pressure,
            opaque_cloud_top_pressure   = cloudtop_pbar,
            cloud_fraction              = cloud_fraction,
            return_contribution         = return_contribution,
        ) 
        transit_depths = (transit_radius_cm / self.star_radius_cm)**2

        if not return_contribution:
            return transit_depths
        return transit_depths, _add

    @staticmethod
    def get_temperatures(pbar: ndarray, temperature: float,) -> ndarray:
        """
        Isothermal temperature profile
        """
        temperatures = full_like(pbar, temperature)
        return temperatures

class IsothermalFastChem(BaseAtmosphere):
    """Isothermal T-P profile with FastChem equilibrium chemistry."""

    def __init__(self, cfg):
        super().__init__(cfg) 

        self.pressures_bar = logspace(
            *cfg["ATMOSPHERE"]["pressure_bounds_log10bar"], 
            cfg["ATMOSPHERE"]["pressure_layers"]
        )
        self.radtrans = make_radtrans(cfg["ATMOSPHERE"],
            pressures                  = self.pressures_bar,
            wavelength_boundaries      = cfg["ATMOSPHERE"]["wavelength_bounds_micron"],
            line_species               = cfg["ATMOSPHERE"]["chemical_species"], 
            rayleigh_species           = cfg["ATMOSPHERE"]["rayleigh_species"],
            gas_continuum_contributors = cfg["ATMOSPHERE"]["continuum_species"],
            line_opacity_mode          = cfg["ATMOSPHERE"]["opacity_mode"], 
        )

        self.wavelengths      = array(self.radtrans.get_wavelengths()) * 1e4 # micron
        self.planet_radius_cm = cfg["FIXED_PARAMETERS"]["planet_radius_rjup"] * r_jup_mean 
        self.star_radius_cm   = cfg["FIXED_PARAMETERS"]["star_radius_rsun"] * r_sun 
        self._cgravity        = g_const * m_jup / self.planet_radius_cm**2   
        
        self._init_fastchem(cfg)

    def _init_fastchem(self, cfg):
        logk_path = os.path.expanduser(cfg["FASTCHEM"]["logk"])
        elem_path = os.path.expanduser(cfg["FASTCHEM"]["element_abundances"])
        cond_path = os.path.expanduser(cfg["FASTCHEM"].get("logk_condensates", "none"))
        if os.path.exists(logk_path) and os.path.exists(elem_path):
            self.fastchem = fc.FastChem(
                elem_path,
                logk_path,
                cond_path,
                0
            )
        else:
            raise FileNotFoundError("FASTCHEM input files not found. Please check the paths in the configuration file.")
        self.fastchem_output = fc.FastChemOutput() 
        self.fastchem_input = fc.FastChemInput()
        self.fastchem_input.pressure = sorted(self.pressures_bar)[::-1] # descending 
        self.fastchem_input.temperature = full_like(self.pressures_bar, 1000) 

        if cfg["FASTCHEM"]["condensation_mode"] == "rainout":
            self.fastchem_input.equilibrium_condensation = False
            self.fastchem_input.rainout_condensation = True
        elif cfg["FASTCHEM"]["condensation_mode"] == "equilibrium_condensation":
            self.fastchem_input.equilibrium_condensation = True
            self.fastchem_input.rainout_condensation = False
        elif cfg["FASTCHEM"]["condensation_mode"] == "no_condensation":
            self.fastchem_input.equilibrium_condensation = False
            self.fastchem_input.rainout_condensation = False 
        else:
            raise ValueError("Invalid FASTCHEM condensation mode. Choose from 'rainout', 'equilibrium_condensation', or 'no_condensation' in config['FASTCHEM']['condensation_mode'].")

        self.init_abundances = array(self.fastchem.getElementAbundances())
        self.index_C = self.fastchem.getElementIndex('C')
        self.index_O = self.fastchem.getElementIndex('O')
        self.index_M = array([ # indices of heavy elements
            n for n in range(self.fastchem.getElementNumber())
            if self.fastchem.getElementSymbol(n) not in ('H', 'He')
        ])
        self.sum_CO = self.init_abundances[self.index_C] + self.init_abundances[self.index_O]

        _ = self.fastchem.calcDensities(self.fastchem_input, self.fastchem_output)

        hillnotations = ['H2', 'He', 'H', 'H1-', 'e-']
        hillnotations += [self.fastchem.convertToHillNotation(n) for n in cfg["ATMOSPHERE"]["chemical_species"]]
        self.species_indices = [self.fastchem.getGasSpeciesIndex(n) for n in hillnotations]
        self.species_weights = array([self.fastchem.getGasSpeciesWeight(i) for i in self.species_indices])
 
        # Pre-allocated buffers.
        n_layers = len(self.pressures_bar)
        n_spec   = len(self.species_indices)
        self._p_over_kb       = self.pressures_bar * 1e6 / KB # ascending pressure
        self._new_abundances = zeros_like(self.init_abundances) # element abundance

        self.mmw              = zeros_like(self.pressures_bar)
        self._tot_mass_density = zeros_like(self.pressures_bar) # total mass density  
        self._gas_num_density = zeros((n_layers, n_spec))  
        self._gas_mass_frac   = zeros((n_layers, n_spec)) 
        self._mass_frac_dict  = { 
            n: zeros_like(self.pressures_bar) for n in ['H2', 'He', 'H', 'H-', 'e-'] + list(self.radtrans.line_species)
        }

    def __getstate__(self):
        # FastChem holds native objects that cannot be sent to spawned workers.
        return {k: v for k, v in vars(self).items()
                if k not in ("fastchem", "fastchem_input", "fastchem_output")}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._init_fastchem(self.cfg)

    def __call__(self, pv: ndarray, return_contribution: bool = False):
        ''' Input pv and return transit depths.
        If return_contribution=True, additionally return transmission contribution.
        pv: [mass_p, pres_ref, pres_cloud, frac_cloud, f_haze, temperature, metallicity, co_ratio] 
        '''

        atm_params      = pv[self._sl_atm]
        ref_gravity     = atm_params[0] * self._cgravity # cgs
        ref_pressure    = 10**atm_params[1] # bar
        cloudtop_pbar   = 10**atm_params[2] # bar
        cloud_fraction  = atm_params[3] 
        haze_factor     = 10**atm_params[4] 

        temperatures = self.get_temperatures(self.pressures_bar, atm_params[5]) # ascending 
 
        metallicity = 10**atm_params[6]
        co_ratio = atm_params[7]

        mass_fractions = self.get_mass_fractions(metallicity, co_ratio, temperatures)
 
        _, transit_radius_cm, _add = self._transit_radii(
            temperatures                = temperatures,
            mass_fractions              = mass_fractions,
            mean_molar_masses           = self.mmw,
            reference_gravity           = ref_gravity,
            planet_radius               = self.planet_radius_cm,
            reference_pressure          = ref_pressure,
            opaque_cloud_top_pressure   = cloudtop_pbar,
            haze_factor                 = haze_factor,
            cloud_fraction              = cloud_fraction,
            return_contribution         = return_contribution,
        ) 
        transit_depths = (transit_radius_cm / self.star_radius_cm)**2 

        if not return_contribution:
            return transit_depths
        return transit_depths, _add 

    def get_mass_fractions(self, metallicity: float, co_ratio: float, temperatures: ndarray) -> dict:
        """ Run FastChem to compute mass fractions. """

        self._new_abundances[:] = self.init_abundances
        self._new_abundances[self.index_M] *= metallicity
        _c1 = self.sum_CO * metallicity / (1 + co_ratio)
        self._new_abundances[self.index_C] = _c1 * co_ratio 
        self._new_abundances[self.index_O] = _c1 
        
        self.fastchem_input.temperature = temperatures[::-1] # descending
        self.fastchem.setElementAbundances(self._new_abundances)
        _flag = self.fastchem.calcDensities(self.fastchem_input, self.fastchem_output) 
        if _flag != 0:
            raise ValueError("FastChem failed to converge.")

        self._gas_num_density[:] = array(self.fastchem_output.number_densities)[::-1, self.species_indices] # ascending
        self.mmw[:] = array(self.fastchem_output.mean_molecular_weight)[::-1] # ascending
         
        self._tot_mass_density[:] = self._p_over_kb / temperatures * self.mmw # ascending 
        self._gas_mass_frac[:] = self._gas_num_density * self.species_weights[None, :] / self._tot_mass_density[:, None]  # ascending
         
        for i, n in enumerate(self._mass_frac_dict.keys()):
            self._mass_frac_dict[n][:] = self._gas_mass_frac[:, i] + 1e-99
        
        return self._mass_frac_dict

    @staticmethod
    def get_temperatures(pbar: ndarray, temperature: float,) -> ndarray:
        """
        Isothermal temperature profile
        """
        temperatures = full_like(pbar, temperature)
        return temperatures

class GuillotFreeChem(IsothermalFreeChem):
    """Guillot (2010) T-P profile with free chemistry."""

    def __call__(self, pv: ndarray, return_contribution: bool = False) -> ndarray:
        """ Input pv and return transit depths.
        If return_contribution=True, additionally return transmission contribution."""

        atm_params      = pv[self._sl_atm]
        ref_gravity     = atm_params[0] * self._cgravity # cgs
        ref_pressure    = 10.0**atm_params[1] # bar
        cloudtop_pbar   = 10.0**atm_params[2] # bar
        cloud_fraction  = atm_params[3] 
        haze_factor     = 10.0**atm_params[4]

        sma = as_from_rhop(pv[0], pv[1])

        temperatures = self.get_temperatures(
            self.pressures_bar, 
            *atm_params[5:8],
            t_int = self.cfg["FIXED_PARAMETERS"]["atm_tint"],
            t_star = pv[4],
            sma = sma,
            gravity = ref_gravity,
        ) 

        line_species = self.radtrans.line_species
        mmrs = 10.0 ** atm_params[8:8+len(line_species)]

        for sp, mmr in zip(line_species, mmrs):
            self.mass_fractions[sp][:] = mmr

        _msum = float(mmrs.sum())
        if _msum <= 1.0:
            h2_he = 1.0 - _msum
            self.mass_fractions["H2"][:] = 0.762 * h2_he
            self.mass_fractions["He"][:] = 0.238 * h2_he
        else:
            self.mass_fractions["H2"][:] = 0.0
            self.mass_fractions["He"][:] = 0.0 
            for sp in line_species:
                self.mass_fractions[sp] /= _msum

        mmw = compute_mean_molar_masses(self.mass_fractions)

        _, transit_radius_cm, _add = self._transit_radii(
            temperatures                = temperatures,
            mass_fractions              = self.mass_fractions,
            mean_molar_masses           = mmw,
            reference_gravity           = ref_gravity,
            planet_radius               = self.planet_radius_cm,
            reference_pressure          = ref_pressure,
            opaque_cloud_top_pressure   = cloudtop_pbar,
            haze_factor                 = haze_factor,
            cloud_fraction              = cloud_fraction,
            return_contribution         = return_contribution,
        ) 
        transit_depths = (transit_radius_cm / self.star_radius_cm)**2

        if not return_contribution:
            return transit_depths
        return transit_depths, _add
    
    @staticmethod
    def get_temperatures(pbar, lg_kir, lg_gamma, beta=0.25, t_int=300, t_star=6000, sma=8.0, gravity=1000.0):
        """Guillot (2010) T-P profile, clipped to [100, 3400] K."""
        temperatures = get_temperatures_g10(pbar, lg_kir, lg_gamma, beta, t_int, t_star, sma, gravity)
        return temperatures.clip(100, 3400)

    
class GuillotFastChem(IsothermalFastChem):
    """Guillot (2010) T-P profile with FastChem equilibrium chemistry."""

    def __call__(self, pv: ndarray, return_contribution: bool = False):
        ''' pv: [mass_p, pres_ref, pres_cloud, frac_cloud, f_haze, t0, lga1, lga2, lgp1, lgp2, metallicity, co_ratio] '''

        atm_params      = pv[self._sl_atm]
        ref_gravity     = atm_params[0] * self._cgravity # cgs
        ref_pressure    = 10**atm_params[1] # bar
        cloudtop_pbar   = 10**atm_params[2] # bar
        cloud_fraction  = atm_params[3] 
        haze_factor     = 10**atm_params[4] 

        sma = as_from_rhop(pv[0], pv[1])
 
        temperatures = self.get_temperatures(
            self.pressures_bar, 
            *atm_params[5:8],
            t_int = self.cfg["FIXED_PARAMETERS"]["atm_tint"],
            t_star = pv[4],
            sma = sma,
            gravity = ref_gravity,
        ) 
 
        metallicity = 10**atm_params[8]
        co_ratio = atm_params[9]

        mass_fractions = self.get_mass_fractions(metallicity, co_ratio, temperatures)
 
        _, transit_radius_cm, _add = self._transit_radii(
            temperatures                = temperatures,
            mass_fractions              = mass_fractions,
            mean_molar_masses           = self.mmw,
            reference_gravity           = ref_gravity,
            planet_radius               = self.planet_radius_cm,
            reference_pressure          = ref_pressure,
            opaque_cloud_top_pressure   = cloudtop_pbar,
            haze_factor                 = haze_factor,
            cloud_fraction              = cloud_fraction,
            return_contribution         = return_contribution,
        ) 
        transit_depths = (transit_radius_cm / self.star_radius_cm)**2 

        if not return_contribution:
            return transit_depths
        return transit_depths, _add

    @staticmethod
    def get_temperatures(pbar, lg_kir, lg_gamma, beta=0.25, t_int=300, t_star=6000, sma=8.0, gravity=1000.0):
        """Guillot (2010) T-P profile, clipped to [100, 3400] K."""
        temperatures = get_temperatures_g10(pbar, lg_kir, lg_gamma, beta, t_int, t_star, sma, gravity)
        return temperatures.clip(100, 3400)

class GuillotEqChem(IsothermalEqChem):
    """Guillot (2010) T-P profile with pRT equilibrium chemistry."""

    def __call__(self, pv: ndarray, return_contribution: bool = False):
        ''' pv: [mass_p, pres_ref, pres_cloud, frac_cloud, f_haze, t0, lga1, lga2, lgp1, lgp2, metallicity, co_ratio] '''

        atm_params      = pv[self._sl_atm]
        ref_gravity     = atm_params[0] * self._cgravity # cgs
        ref_pressure    = 10**atm_params[1] # bar
        cloudtop_pbar   = 10**atm_params[2] # bar
        cloud_fraction  = atm_params[3] 
        haze_factor     = 10**atm_params[4] 

        sma = as_from_rhop(pv[0], pv[1])
 
        temperatures = self.get_temperatures(
            self.pressures_bar, 
            *atm_params[5:8],
            t_int = self.cfg["FIXED_PARAMETERS"]["atm_tint"],
            t_star = pv[4],
            sma = sma,
            gravity = ref_gravity,
        ) 
 
        # Assume equilibrium chemistry
        metallicities = full_like(self.pressures_bar, atm_params[8])
        co_ratios = full_like(self.pressures_bar, atm_params[9])
        mass_fractions = self.chem.interpolate_mass_fractions(
            co_ratios           = co_ratios,
            log10_metallicities = metallicities,
            temperatures        = temperatures,
            pressures           = self.pressures_bar, 
            full                = False,
        ) 

        # quenching the chemistry above 5e-8 bar
        for sp in self.radtrans.line_species:
            mass_fractions[sp] = array(mass_fractions[sp])
            mass_fractions[sp][:self.quench_id] = mass_fractions[sp][self.quench_id]

        mmw = compute_mean_molar_masses(mass_fractions)
 
        _, transit_radius_cm, _add = self._transit_radii(
            temperatures                = temperatures,
            mass_fractions              = mass_fractions,
            mean_molar_masses           = mmw,
            reference_gravity           = ref_gravity,
            planet_radius               = self.planet_radius_cm,
            reference_pressure          = ref_pressure,
            opaque_cloud_top_pressure   = cloudtop_pbar,
            haze_factor                 = haze_factor,
            cloud_fraction              = cloud_fraction,
            return_contribution         = return_contribution,
        ) 
        transit_depths = (transit_radius_cm / self.star_radius_cm)**2 

        if not return_contribution:
            return transit_depths
        return transit_depths, _add

    @staticmethod
    def get_temperatures(pbar, lg_kir, lg_gamma, beta=0.25, t_int=300, t_star=6000, sma=8.0, gravity=1000.0):
        """Guillot (2010) T-P profile, clipped to [100, 3400] K."""
        temperatures = get_temperatures_g10(pbar, lg_kir, lg_gamma, beta, t_int, t_star, sma, gravity)
        return temperatures.clip(100, 3400)
    
class M09FreeChem(IsothermalFreeChem):
    """Madhusudhan & Seager (2009) T-P profile with free chemistry."""

    def __call__(self, pv: ndarray, return_contribution: bool = False) -> ndarray:
        """ Input pv and return transit depths.
        If return_contribution=True, additionally return transmission contribution."""

        atm_params      = pv[self._sl_atm]
        ref_gravity     = atm_params[0] * self._cgravity # cgs
        ref_pressure    = 10.0**atm_params[1] # bar
        cloudtop_pbar   = 10.0**atm_params[2] # bar
        cloud_fraction  = atm_params[3] 
        haze_factor     = 10.0**atm_params[4]

        temperatures = self.get_temperatures(self.pressures_bar, *atm_params[5:10])

        line_species = self.radtrans.line_species
        mmrs = 10.0 ** atm_params[10:10+len(line_species)]

        for sp, mmr in zip(line_species, mmrs):
            self.mass_fractions[sp][:] = mmr

        _msum = float(mmrs.sum())
        if _msum <= 1.0:
            h2_he = 1.0 - _msum
            self.mass_fractions["H2"][:] = 0.762 * h2_he
            self.mass_fractions["He"][:] = 0.238 * h2_he
        else:
            self.mass_fractions["H2"][:] = 0.0
            self.mass_fractions["He"][:] = 0.0 
            for sp in line_species:
                self.mass_fractions[sp] /= _msum

        mmw = compute_mean_molar_masses(self.mass_fractions)

        _, transit_radius_cm, _add = self._transit_radii(
            temperatures                = temperatures,
            mass_fractions              = self.mass_fractions,
            mean_molar_masses           = mmw,
            reference_gravity           = ref_gravity,
            planet_radius               = self.planet_radius_cm,
            reference_pressure          = ref_pressure,
            opaque_cloud_top_pressure   = cloudtop_pbar,
            haze_factor                 = haze_factor,
            cloud_fraction              = cloud_fraction,
            return_contribution         = return_contribution,
        ) 
        transit_depths = (transit_radius_cm / self.star_radius_cm)**2

        if not return_contribution:
            return transit_depths
        return transit_depths, _add
    
    @staticmethod
    def get_temperatures(pbar: ndarray, t0: float, lga1: float, lga2: float, 
            lgp1: float, lgp2: float, lgp3: float=0) -> ndarray:
        """
        Parametric T-P profile from 2009ApJ...707...24M.
        """
        temperatures = get_temperatures_m09(pbar, t0, lga1, lga2, lgp1, lgp2, lgp3)
        return temperatures.clip(100, 3400)
    
class M09FastChem(IsothermalFastChem):    
    """Madhusudhan & Seager (2009) T-P profile with FastChem chemistry."""

    def __call__(self, pv: ndarray, return_contribution: bool = False):
        ''' pv: [mass_p, pres_ref, pres_cloud, frac_cloud, f_haze, t0, lga1, lga2, lgp1, lgp2, metallicity, co_ratio] '''

        atm_params      = pv[self._sl_atm]
        ref_gravity     = atm_params[0] * self._cgravity # cgs
        ref_pressure    = 10**atm_params[1] # bar
        cloudtop_pbar   = 10**atm_params[2] # bar
        cloud_fraction  = atm_params[3] 
        haze_factor     = 10**atm_params[4] 

        temperatures = self.get_temperatures(self.pressures_bar, *atm_params[5:10]) # ascending 
 
        metallicity = 10**atm_params[10]
        co_ratio = atm_params[11] 

        mass_fractions = self.get_mass_fractions(metallicity, co_ratio, temperatures)
 
        _, transit_radius_cm, _add = self._transit_radii(
            temperatures                = temperatures,
            mass_fractions              = mass_fractions,
            mean_molar_masses           = self.mmw,
            reference_gravity           = ref_gravity,
            planet_radius               = self.planet_radius_cm,
            reference_pressure          = ref_pressure,
            opaque_cloud_top_pressure   = cloudtop_pbar,
            haze_factor                 = haze_factor,
            cloud_fraction              = cloud_fraction,
            return_contribution         = return_contribution,
        ) 
        transit_depths = (transit_radius_cm / self.star_radius_cm)**2 

        if not return_contribution:
            return transit_depths
        return transit_depths, _add

    @staticmethod
    def get_temperatures(pbar: ndarray, t0: float, lga1: float, lga2: float, 
            lgp1: float, lgp2: float, lgp3: float=0) -> ndarray:
        """
        Parametric T-P profile from 2009ApJ...707...24M.
        """
        temperatures = get_temperatures_m09(pbar, t0, lga1, lga2, lgp1, lgp2, lgp3)
        return temperatures.clip(100, 3400)
    
class M09EqChem(IsothermalEqChem):    
    """Madhusudhan & Seager (2009) T-P profile with FastChem chemistry."""

    def __call__(self, pv: ndarray, return_contribution: bool = False):
        ''' pv: [mass_p, pres_ref, pres_cloud, frac_cloud, f_haze, t0, lga1, lga2, lgp1, lgp2, metallicity, co_ratio] '''

        atm_params      = pv[self._sl_atm]
        ref_gravity     = atm_params[0] * self._cgravity # cgs
        ref_pressure    = 10**atm_params[1] # bar
        cloudtop_pbar   = 10**atm_params[2] # bar
        cloud_fraction  = atm_params[3] 
        haze_factor     = 10**atm_params[4] 

        temperatures = self.get_temperatures(self.pressures_bar, *atm_params[5:10]) # ascending 
 
        # Assume equilibrium chemistry
        metallicities = full_like(self.pressures_bar, atm_params[10])
        co_ratios = full_like(self.pressures_bar, atm_params[11])
        mass_fractions = self.chem.interpolate_mass_fractions(
            co_ratios           = co_ratios,
            log10_metallicities = metallicities,
            temperatures        = temperatures,
            pressures           = self.pressures_bar, 
            full                = False,
        ) 

        # quenching the chemistry above 5e-8 bar
        for sp in self.radtrans.line_species:
            mass_fractions[sp] = array(mass_fractions[sp])
            mass_fractions[sp][:self.quench_id] = mass_fractions[sp][self.quench_id]

        mmw = compute_mean_molar_masses(mass_fractions)
 
        _, transit_radius_cm, _add = self._transit_radii(
            temperatures                = temperatures,
            mass_fractions              = mass_fractions,
            mean_molar_masses           = mmw,
            reference_gravity           = ref_gravity,
            planet_radius               = self.planet_radius_cm,
            reference_pressure          = ref_pressure,
            opaque_cloud_top_pressure   = cloudtop_pbar,
            haze_factor                 = haze_factor,
            cloud_fraction              = cloud_fraction,
            return_contribution         = return_contribution,
        ) 
        transit_depths = (transit_radius_cm / self.star_radius_cm)**2 

        if not return_contribution:
            return transit_depths
        return transit_depths, _add

    @staticmethod
    def get_temperatures(pbar: ndarray, t0: float, lga1: float, lga2: float, 
            lgp1: float, lgp2: float, lgp3: float=0) -> ndarray:
        """
        Parametric T-P profile from 2009ApJ...707...24M.
        """
        temperatures = get_temperatures_m09(pbar, t0, lga1, lga2, lgp1, lgp2, lgp3)
        return temperatures.clip(100, 3400)
    
#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


