"""Nutrient reservoir: volume, nutrients (as EC x L), solution chemistry, water temperature.

pH is not a state that relaxes to a set value: it follows from a charge balance
over the amounts held in the tank, solved every sub-step:

    ALK / V = [OH-] - [H+] + P/V * (a2 + 2 a3 - a0) + [HCO3-] + 2 [CO3--]      (mmol/L)

  ALK  net strong-base equivalents (mmol), referenced to phosphate as H2PO4-.
       Raised by nitrate uptake (plants release OH-/HCO3-), by top-up water
       alkalinity and by pH-up; lowered by pH-down and by the acidic nutrient
       concentrate.
  P    total phosphate (mmol), added with the nutrient concentrate and taken up
       with growth. Phosphate (pKa2 7.2) is the main buffer.
  CO2  dissolved carbon in equilibrium with the greenhouse air at the site
       pressure, times a root-respiration factor (open-system carbonate buffer).

Constants at 25 C, ionic strength ignored (documented approximation).
A fresh solution at pH 6 drifts upward with growth and with alkaline top-up
water and plateaus near 7-7.5 where phosphate buffers it, as unmanaged
hydroponic solutions do; pH-down is therefore worth its cost.

Continuous changes come from the crop; actuator pulses are instantaneous jumps
at the start of a step (``apply_pulses``).
"""
from __future__ import annotations

import math

from .site import CP_WATER

N_NUTRIENT_PARTS = 3
LN10 = math.log(10.0)
KW = 1e-14
P_K1, P_K2, P_K3 = 10 ** -2.15, 10 ** -7.20, 10 ** -12.35
C_K1, C_K2 = 10 ** -6.35, 10 ** -10.33
KH_CO2 = 10 ** -1.47                   # mol/(L atm)


def dissolved_co2_M(res, co2_ppm: float, P_kPa: float) -> float:
    return KH_CO2 * co2_ppm * 1e-6 * (P_kPa / 101.325) * res.root_zone_co2_factor


def _charge(pH: float, P_mM: float, co2_M: float):
    """(charge function g(pH) mmol/L, buffer capacity dg/dpH)."""
    h = 10.0 ** -pH
    oh = KW / h
    d = h * h * h + P_K1 * h * h + P_K1 * P_K2 * h + P_K1 * P_K2 * P_K3
    a0, a1, a2, a3 = h * h * h / d, P_K1 * h * h / d, P_K1 * P_K2 * h / d, P_K1 * P_K2 * P_K3 / d
    nbar = a1 + 2 * a2 + 3 * a3
    var = a1 + 4 * a2 + 9 * a3 - nbar * nbar
    hco3 = C_K1 * co2_M / h
    co3 = C_K2 * hco3 / h
    g = 1000.0 * (oh - h + hco3 + 2.0 * co3) + P_mM * (nbar - 1.0)
    beta = LN10 * (1000.0 * (oh + h + hco3 + 4.0 * co3) + P_mM * var)
    return g, beta


def solve_ph(alk_mmol: float, P_mmol: float, V_L: float, co2_M: float, guess: float = 6.0) -> float:
    """pH that satisfies the charge balance (safeguarded Newton, warm-started)."""
    V = max(V_L, 1.0)
    target, P_mM = alk_mmol / V, max(P_mmol, 0.0) / V
    pH = min(max(guess, 2.5), 11.5)
    for _ in range(30):
        g, beta = _charge(pH, P_mM, co2_M)
        step = (target - g) / max(beta, 1e-9)
        step = min(max(step, -0.5), 0.5)
        pH = min(max(pH + step, 2.0), 12.0)
        if abs(step) < 1e-7:
            break
    return pH


def alkalinity_for_ph(pH: float, P_mmol: float, V_L: float, co2_M: float) -> float:
    """ALK (mmol) that gives ``pH`` (used to make up the initial solution)."""
    V = max(V_L, 1.0)
    g, _ = _charge(pH, max(P_mmol, 0.0) / V, co2_M)
    return g * V


def buffer_capacity(pH: float, P_mmol: float, V_L: float, co2_M: float) -> float:
    """mmol of strong acid/base per unit pH for the whole tank."""
    V = max(V_L, 1.0)
    return _charge(pH, max(P_mmol, 0.0) / V, co2_M)[1] * V


def water_temperature(H_w: float, V_L: float) -> float:
    return H_w / (CP_WATER * max(V_L, 1e-3))


def apply_pulses(res, act, x_res: dict, ph_up, ph_down, ec_up, water_up, source_T: float):
    """Apply one step's pump pulses to the tank amounts.

    ``x_res`` holds V (L), N (EC x L), P (mmol), ALK (mmol), H (J, water enthalpy).
    Returns (new x_res, consumables used, external heat added J).
    """
    V, N, P, A, H = x_res["V"], x_res["N"], x_res["P"], x_res["ALK"], x_res["H"]
    used = {"acid_ml": 0.0, "base_ml": 0.0, "nutrient_ml": 0.0, "water_L": 0.0}
    heat = 0.0
    if water_up:
        dV = min(act.refill_pulse_L, max(res.capacity_L - V, 0.0))
        if dV > 0:
            N += res.source_ec * dV
            A += res.source_alkalinity_meq_L * dV
            dH = CP_WATER * dV * source_T
            H += dH
            heat += dH
            V += dV
            used["water_L"] = dV
    if ec_up:
        ml = N_NUTRIENT_PARTS * act.dose_pulse_ml
        dN = ml * res.ec_per_ml_per_L          # EC x L added (each part contributes per ml)
        N += dN
        P += dN * res.phosphate_mmol_per_ec_L
        A -= dN * res.nutrient_acidity_mmol_per_ec_L
        V += ml / 1000.0
        used["nutrient_ml"] = ml
    if ph_down:
        A -= act.acid_pulse_ml * act.acid_strength_mmol_ml
        V += act.acid_pulse_ml / 1000.0
        used["acid_ml"] = act.acid_pulse_ml
    if ph_up:
        A += act.base_pulse_ml * act.base_strength_mmol_ml
        V += act.base_pulse_ml / 1000.0
        used["base_ml"] = act.base_pulse_ml
    return {"V": V, "N": N, "P": P, "ALK": A, "H": H}, used, heat
