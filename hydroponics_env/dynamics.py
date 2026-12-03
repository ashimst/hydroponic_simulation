"""State vector, coupled derivatives and the RK4 integrator.

Physical states (one greenhouse, one crop, one tank):

  T_air   air node (air + light frame, film, canopy), C
  T_mass  lumped floor / benches / channels, C
  chi     absolute humidity, kg/m3
  co2     CO2 density, kg/m3
  X_nsdw, X_sdw   Van Henten crop dry weights, kg/m2 crop
  V       tank volume, L
  N       nutrients as EC x L
  P       total phosphate, mmol
  ALK     net strong-base equivalents, mmol (pH follows from the charge balance)
  H_w     tank water enthalpy, J (above 0 C)
  health, greenness

Accumulators (exact flux integrals, used for closure tests and step diagnostics):

  heat_ext     J into air + mass + water from outside (sun, electricity, cover, vents, ground, sky, latent, enthalpy)
  water_ext    kg of water gained by air + tank from outside (vents, cooler, condensation drip)
  co2_exch     kg CO2 gained from outside air
  co2_uptake   kg CO2 fixed by the crop (net)
  mineral      EC x L taken up by the crop (negative)
  phos         mmol phosphate taken up (negative)
  transp       kg water transpired

One radiation budget: transmitted sun plus the lamp's photon output fall on the
crop area and the floor; the canopy's share is split by Penman-Monteith into
transpiration and sensible heat for the air; the rest heats the mass (and, a
small fraction, the air directly). The lamp's non-photon power heats the air.
Every electrical watt ends up as heat somewhere, and nothing is counted twice.
"""
from __future__ import annotations

import math

from . import climate, crop, reservoir
from .site import CP_WATER, LATENT_HEAT, SitePhysics

(T_AIR, T_MASS, CHI, CO2, NSDW, SDW, VOL, NEC, PHOS, ALK, H_W, HEALTH, GREEN,
 A_HEAT, A_WATER, A_CO2_EXCH, A_CO2_UPTAKE, A_MINERAL, A_PHOS, A_TRANSP) = range(20)
N_PHYS = 13
STATE_NAMES = ["T_air", "T_mass", "chi", "co2", "X_nsdw", "X_sdw", "volume_L", "N_ec", "phosphate_mmol",
               "alkalinity_mmol", "H_water", "health", "greenness",
               "acc_heat_J", "acc_water_kg", "acc_co2_exch_kg", "acc_co2_uptake_kg", "acc_mineral_ecL",
               "acc_phos_mmol", "acc_transp_kg"]

BOUNDS = [(-15.0, 60.0), (-15.0, 70.0), (0.0, 0.08), (0.0, 0.01), (0.0, 1.0), (1e-6, 1.0),
          (0.0, 1e6), (0.0, 1e6), (0.0, 1e6), (-1e6, 1e6), (0.0, 1e12), (0.0, 1.0), (0.0, 1.0)]

# Controls held over a step (pulses are applied separately)
INLET, EXHAUST, LIGHT, HEATER, COOLER = range(5)

ZERO_DISTURBANCE = {"heat_W": 0.0, "moisture_kg_s": 0.0, "leak_m3_s": 0.0, "uptake_mult": 1.0}


class Model:
    """The physics of one episode: config, site constants and derived quantities."""

    def __init__(self, cfg, T_soil: float, disturbance: dict | None = None):
        self.cfg = cfg
        self.sp = SitePhysics(cfg.site)
        self.T_soil = T_soil
        self.crop_area = cfg.crop.crop_area_m2
        self.lamp_par = cfg.actuators.lamp_par_W_m2(self.crop_area)
        self.dist = dict(ZERO_DISTURBANCE if disturbance is None else disturbance)
        self.pH = cfg.reservoir.initial_ph

    # ------------------------------------------------------------ chemistry
    def co2_dissolved_M(self, x) -> float:
        return reservoir.dissolved_co2_M(self.cfg.reservoir, self.sp.co2_ppm(x[CO2]), self.sp.P_kPa)

    def solve_ph(self, x) -> float:
        self.pH = reservoir.solve_ph(x[ALK], x[PHOS], x[VOL], self.co2_dissolved_M(x), self.pH)
        return self.pH

    def water_temp(self, x) -> float:
        return reservoir.water_temperature(x[H_W], x[VOL])

    # ------------------------------------------------------------ derivatives
    def derivatives(self, x, held, w, pH, want_diag=False):
        """dx/dt for state ``x`` under held controls ``held`` and weather ``w``.

        ``w`` = (T_out C, RH_out %, global solar W/m2, wind m/s, cloud fraction).
        ``pH`` is the charge-balance pH (solved once per sub-step by the integrator).
        """
        cfg, sp, d = self.cfg, self.sp, self.dist
        gh, act, res, c = cfg.greenhouse, cfg.actuators, cfg.reservoir, cfg.crop
        T, Tm, chi, co2 = x[T_AIR], x[T_MASS], x[CHI], x[CO2]
        V = x[VOL]
        Vs = max(V, 1.0)
        EC = x[NEC] / Vs
        Tw = x[H_W] / (CP_WATER * max(V, 1e-3))
        T_out, rh_out, solar, wind, cloud = w
        inlet, exhaust, light, heater, cooler_on = held
        A_c = self.crop_area

        chi_out = climate.vapour_density(T_out, rh_out)
        es = climate.sat_vapour_pressure_kPa(T)
        e = climate.vapour_pressure_from_density(chi, T)
        rh = min(100.0 * e / es, 100.0)
        vpd = max(es - e, 0.0)
        co2_ppm = co2 / sp.ppm_to_kg_m3

        # ---- radiation budget
        tau = gh.transmissivity
        sun_in = solar * tau
        par = sun_in * c.par_fraction + light * self.lamp_par
        lamp_rad = climate.lamp_radiant_W(act, light)
        LAI = crop.leaf_area_index(c, x[SDW])
        cover = 1.0 - math.exp(-c.c_K * LAI)
        R_can = c.canopy_absorptance * cover * (sun_in * A_c + lamp_rad)          # W on the canopy
        R_nc = sun_in * gh.floor_area_m2 + lamp_rad - R_can                       # W elsewhere

        # ---- root zone, growth, transpiration
        rz = crop.root_zone_factors(c, res, pH, EC, Tw, V)
        f_root = rz["ph"] * rz["ec"] * rz["water_temp"] * rz["volume"]
        dnsdw, dsdw, co2_up = crop.growth(c, x[NSDW], x[SDW], par, co2, T, f_root * (0.3 + 0.7 * x[HEALTH]))
        u_air = climate.canopy_air_speed(act, inlet, exhaust, cooler_on)
        E, LE, r_s, r_b = climate.transpiration(c, sp, LAI, R_can / A_c, T, vpd, co2_ppm, u_air)
        E_tot = E * A_c * rz["volume"]                 # kg/s; dry roots can't transpire
        LE_tot = E_tot * LATENT_HEAT

        # ---- air exchange
        Q = climate.infiltration_m3_s(gh, wind) + climate.fan_flow_m3_s(act, inlet, exhaust) + d["leak_m3_s"]
        Q_c, T_sup, chi_sup = climate.cooler_supply(act, sp, cooler_on, T_out, rh_out)
        rho_cp = sp.rho_cp(T)

        # ---- heat flows (W)
        U = gh.cover_U_W_m2K + gh.cover_U_wind_W_m2K_per_ms * wind
        q_cover = U * gh.cover_area_m2 * (T_out - T)
        q_vent = rho_cp * Q * (T_out - T)
        q_cool = rho_cp * Q_c * (T_sup - T)
        q_lamp_conv = light * act.lamp_power_W - lamp_rad
        q_elec = heater * act.heater_power_W + (inlet + exhaust) * act.fan_power_W + cooler_on * act.cooler_power_W
        q_ma = gh.mass_air_W_K * (Tm - T)
        q_wa = res.water_air_UA_W_K * (Tw - T)
        T_cover = 0.5 * (T + T_out)
        cond = gh.condensation_rate_m_s * gh.cover_area_m2 * max(0.0, chi - climate.sat_vapour_density(T_cover))
        q_cond = LATENT_HEAT * cond
        f_air = gh.solar_to_air_fraction
        q_air = (R_can - LE_tot + f_air * R_nc + q_lamp_conv + q_elec + q_cover + q_vent + q_cool
                 + q_ma + q_wa + q_cond + d["heat_W"])
        T_sky = climate.sky_temperature_C(T_out, cloud)
        q_ground = gh.ground_U_W_m2K * gh.floor_area_m2 * (self.T_soil - Tm)
        q_sky = gh.sky_loss_W_m2K * gh.floor_area_m2 * (T_sky - Tm)
        q_mass = (1.0 - f_air) * R_nc + q_ground + q_sky - q_ma

        # ---- mass flows
        vent_water = -Q * (chi - chi_out) + Q_c * (chi_sup - chi)
        vent_co2 = -(Q + Q_c) * (co2 - sp.co2_out_kg_m3)
        g_s = max(dsdw, 0.0) * A_c * 1000.0                  # structural growth, g DW/s
        P_mM = x[PHOS] / Vs
        mineral = -c.mineral_fraction * g_s / res.salt_g_per_ec_L * min(1.0, EC / 0.3) * d["uptake_mult"]
        phos = -c.p_uptake_mmol_per_gDW * g_s * min(1.0, P_mM / 0.2) * d["uptake_mult"]
        alk = c.alkalinity_mmol_per_gDW * g_s * d["uptake_mult"]

        stress, parts = crop.stress_level(pH, EC, Tw, rz["volume"], T, vpd, rh)
        H = x[HEALTH]

        dx = [
            q_air / gh.air_heat_capacity_J_K,
            q_mass / gh.mass_heat_capacity_J_K,
            (E_tot + vent_water - cond + d["moisture_kg_s"]) / gh.volume_m3,
            (vent_co2 - co2_up * A_c) / gh.volume_m3,
            dnsdw, dsdw,
            -E_tot,
            mineral, phos, alk,
            -q_wa - CP_WATER * E_tot * Tw,
            crop.health_rate(c, H, stress),
            crop.greenness_rate(c, x[GREEN], H, EC, pH),
            # accumulators
            (sun_in * gh.floor_area_m2 + light * act.lamp_power_W + q_elec + q_cover + q_vent + q_cool + q_cond
             - LE_tot + q_ground + q_sky - CP_WATER * E_tot * Tw + d["heat_W"]),
            vent_water - cond + d["moisture_kg_s"],
            vent_co2,
            co2_up * A_c,
            mineral, phos, E_tot,
        ]
        if not want_diag:
            return dx, None
        diag = {"rh": rh, "vpd": vpd, "par": par, "EC": EC, "pH": pH, "water_temp": Tw, "f_root": f_root,
                "root_zone": rz, "stress": stress, "stress_parts": parts, "LAI": LAI, "cover": cover,
                "ventilation_m3_h": (Q + Q_c) * 3600.0, "cooler_supply_C": T_sup,
                "cooler_water_kg_s": Q_c * max(chi_sup - chi_out, 0.0),
                "transpiration_kg_s": E_tot, "E_leaf_kg_m2s": E / max(LAI, 1e-6) * rz["volume"],
                "r_s": r_s, "r_b": r_b, "air_speed": u_air, "T_sky": T_sky, "co2_ppm": co2_ppm,
                "growth_sdw_g_s": g_s, "T_mass": Tm, "lamp_par": light * self.lamp_par}
        return dx, diag

    # ------------------------------------------------------------ integration
    def n_substeps(self, held, w, dt_s) -> int:
        """Sub-steps so that the fastest linear mode satisfies lambda * h <= 2 (RK4 is stable to ~2.8)."""
        cfg, gh, act = self.cfg, self.cfg.greenhouse, self.cfg.actuators
        Q = (climate.infiltration_m3_s(gh, w[3]) + climate.fan_flow_m3_s(act, held[INLET], held[EXHAUST])
             + held[COOLER] * act.cooler_flow_m3h / 3600.0 + self.dist["leak_m3_s"])
        U = gh.cover_U_W_m2K + gh.cover_U_wind_W_m2K_per_ms * w[3]
        lam_T = (gh.mass_air_W_K + U * gh.cover_area_m2 + 1250.0 * Q
                 + cfg.reservoir.water_air_UA_W_K) / gh.air_heat_capacity_J_K
        lam = max(lam_T, Q / gh.volume_m3)
        return max(1, round(dt_s / cfg.sim.substep_s), math.ceil(dt_s * lam / 2.0))

    def integrate(self, x, held, weather_fn, t0_h, dt_s):
        """Advance ``x`` by ``dt_s`` seconds with RK4 sub-steps. ``weather_fn(t_h)`` -> weather tuple."""
        n = self.n_substeps(held, weather_fn(t0_h), dt_s)
        h = dt_s / n
        for k in range(n):
            t = t0_h + k * h / 3600.0
            pH = self.solve_ph(x)
            w0, wm, w1 = weather_fn(t), weather_fn(t + h / 7200.0), weather_fn(t + h / 3600.0)
            k1, _ = self.derivatives(x, held, w0, pH)
            k2, _ = self.derivatives([a + 0.5 * h * b for a, b in zip(x, k1)], held, wm, pH)
            k3, _ = self.derivatives([a + 0.5 * h * b for a, b in zip(x, k2)], held, wm, pH)
            k4, _ = self.derivatives([a + h * b for a, b in zip(x, k3)], held, w1, pH)
            x = clip([a + h / 6.0 * (b1 + 2 * b2 + 2 * b3 + b4) for a, b1, b2, b3, b4 in zip(x, k1, k2, k3, k4)])
        self.solve_ph(x)
        return x


def clip(x):
    out = list(x)
    for i in range(N_PHYS):
        lo, hi = BOUNDS[i]
        v = out[i]
        if v < lo:
            out[i] = lo
        elif v > hi:
            out[i] = hi
    return out
