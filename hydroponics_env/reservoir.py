"""Nutrient reservoir: volume, nutrient mass (as EC x L), pH, water temperature.

Continuous changes come from the crop (water and nutrient uptake, alkalinisation);
actuator pulses are applied as instantaneous jumps at the start of a step.
"""
from __future__ import annotations

N_NUTRIENT_PARTS = 3


def derivatives(res, c, V, N_ec, pH, T_water, T_air, water_uptake_L_s, sdw_growth_g_s):
    """Return (dV, dN_ec, dpH, dT_water) per second."""
    V_safe = max(V, 1.0)
    # Minerals are taken up with structural growth; can't take more than is there
    mineral_g_s = c.mineral_fraction * max(sdw_growth_g_s, 0.0)
    dN = -mineral_g_s / res.salt_g_per_ec_L if N_ec > 0 else 0.0
    # Nitrate uptake releases OH- (pH rises); slow relaxation toward equilibrium
    alk_mmol_s = c.alkalinity_mmol_per_gDW * max(sdw_growth_g_s, 0.0)
    dpH = alk_mmol_s / (res.buffer_mmol_L_pH * V_safe) + (res.ph_equilibrium - pH) / (res.ph_relax_h * 3600.0)
    tau_s = res.water_temp_tau_h * 3600.0 * max(V_safe / res.capacity_L, 0.1)
    dTw = (T_air - T_water) / tau_s
    return -water_uptake_L_s, dN, dpH, dTw


def apply_pulses(res, act, V, N_ec, pH, ph_up, ph_down, ec_up, water_up):
    """Apply one step's pump pulses. Returns new (V, N_ec, pH) and consumables used."""
    used = {"acid_ml": 0.0, "base_ml": 0.0, "nutrient_ml": 0.0, "water_L": 0.0}
    if water_up:
        dV = min(act.refill_pulse_L, max(res.capacity_L - V, 0.0))
        if dV > 0:
            buf, buf_src = res.buffer_mmol_L_pH * V, res.source_buffer_mmol_L_pH * dV
            pH = (pH * buf + res.source_ph * buf_src) / (buf + buf_src)
            N_ec += res.source_ec * dV
            V += dV
            used["water_L"] = dV
    if ec_up:
        ml = N_NUTRIENT_PARTS * act.dose_pulse_ml
        N_ec += N_NUTRIENT_PARTS * act.dose_pulse_ml * res.ec_per_ml_per_L
        pH -= res.ec_pulse_acidity_mmol / (res.buffer_mmol_L_pH * V)
        V += ml / 1000.0
        used["nutrient_ml"] = ml
    if ph_down:
        pH -= act.dose_pulse_ml * act.acid_strength_mmol_ml / (res.buffer_mmol_L_pH * V)
        V += act.dose_pulse_ml / 1000.0
        used["acid_ml"] = act.dose_pulse_ml
    if ph_up:
        pH += act.dose_pulse_ml * act.base_strength_mmol_ml / (res.buffer_mmol_L_pH * V)
        V += act.dose_pulse_ml / 1000.0
        used["base_ml"] = act.dose_pulse_ml
    return V, N_ec, pH, used
