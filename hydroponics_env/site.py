"""Site physics: everything that depends on elevation (air pressure).

At Dhulikhel (1,550 m) the pressure is ~84 kPa, 17 % below sea level. That
changes the air's density and heat capacity per m3, the CO2 mass per ppm, the
psychrometric constant, and so the wet-bulb temperature an evaporative pad can
reach. ``SitePhysics`` precomputes these from ``SiteConfig``.
"""
from __future__ import annotations

import math

R_UNIVERSAL = 8.314462        # J/(mol K)
R_DRY_AIR = 287.05            # J/(kg K)
M_CO2 = 0.04401               # kg/mol
CP_AIR = 1005.0               # J/(kg K)
LATENT_HEAT = 2.45e6          # J/kg water (at ~20 C)
CP_WATER = 4186.0             # J/(kg K)
REF_T_K = 293.15              # 20 C: reference for the ppm <-> kg/m3 conversion


def sat_vapour_pressure_kPa(T: float) -> float:
    """Tetens / FAO-56 saturation vapour pressure over water."""
    return 0.6108 * math.exp(17.27 * T / (T + 237.3))


def sat_slope_kPa_K(T: float) -> float:
    """d e_s / dT (FAO-56 eq. 13)."""
    es = sat_vapour_pressure_kPa(T)
    return 4098.0 * es / (T + 237.3) ** 2


def vapour_density_from_pressure(e_kPa: float, T: float) -> float:
    """Water-vapour density (kg/m3) from its partial pressure: ideal gas, M_w = 18.015 g/mol."""
    return 2.1668 * e_kPa / (T + 273.15)


def vapour_pressure_from_density(chi: float, T: float) -> float:
    return chi * (T + 273.15) / 2.1668


class SitePhysics:
    def __init__(self, site_cfg):
        self.cfg = site_cfg
        self.P_kPa = site_cfg.pressure_kPa
        # Psychrometric constant (FAO-56 eq. 8): gamma = cp P / (eps lambda)
        self.gamma_kPa_K = CP_AIR * self.P_kPa / (0.622 * LATENT_HEAT)
        # CO2: kg/m3 per ppm at the site pressure and 20 C
        self.ppm_to_kg_m3 = 1e-6 * self.P_kPa * 1e3 * M_CO2 / (R_UNIVERSAL * REF_T_K)
        self.co2_out_kg_m3 = site_cfg.outdoor_co2_ppm * self.ppm_to_kg_m3

    def air_density(self, T: float) -> float:
        return self.P_kPa * 1e3 / (R_DRY_AIR * (T + 273.15))

    def rho_cp(self, T: float) -> float:
        """Volumetric heat capacity of air, J/(m3 K)."""
        return self.air_density(T) * CP_AIR

    def wet_bulb_C(self, T: float, rh_pct: float) -> float:
        """Psychrometric wet-bulb temperature at the site pressure (Newton on e = e_s(Tw) - gamma (T - Tw))."""
        e = sat_vapour_pressure_kPa(T) * min(max(rh_pct, 1.0), 100.0) / 100.0
        g = self.gamma_kPa_K
        Tw = T - (1.0 - rh_pct / 100.0) * 8.0          # rough start
        for _ in range(8):
            f = sat_vapour_pressure_kPa(Tw) - g * (T - Tw) - e
            df = sat_slope_kPa_K(Tw) + g
            step = f / df
            Tw -= step
            if abs(step) < 1e-6:
                break
        return min(Tw, T)

    def co2_ppm(self, kg_m3: float) -> float:
        return kg_m3 / self.ppm_to_kg_m3
