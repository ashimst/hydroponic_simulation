"""Every physical parameter of the simulator, with units.

Defaults describe a small sunlit lettuce greenhouse; replace them with the real
rig's numbers as they become available. ``EnvConfig`` bundles all sections.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GreenhouseConfig:
    floor_area_m2: float = 6.0            # 2 m x 3 m
    volume_m3: float = 15.0
    cover_area_m2: float = 30.0           # roof + walls
    cover_U_W_m2K: float = 4.0            # heat transfer through cover (single film ~4-6)
    transmissivity: float = 0.70          # fraction of outdoor solar reaching inside
    solar_to_air_fraction: float = 0.45   # share of transmitted solar that heats the air
    heat_capacity_J_K: float = 3.0e5      # air + benches + floor, effective
    infiltration_ach: float = 0.5         # air changes per hour with fans off
    condensation_rate: float = 2.0e-3     # m/s, vapour loss to a cold cover when saturated


@dataclass
class ActuatorConfig:
    # Fans: each moves fan_flow_m3h; one fan alone is pressure-limited
    fan_flow_m3h: float = 300.0
    single_fan_efficiency: float = 0.6
    fan_power_W: float = 40.0             # per fan
    heater_power_W: float = 1500.0
    lamp_power_W: float = 200.0
    lamp_par_W_m2: float = 90.0           # PAR on the crop with the lamp on
    # Dosing pumps fire one pulse per step when on
    dose_pulse_ml: float = 5.0            # per pump per pulse
    dosing_pump_power_W: float = 4.0
    dosing_pulse_s: float = 3.0
    acid_strength_mmol_ml: float = 1.0    # pH-down concentrate
    base_strength_mmol_ml: float = 1.0    # pH-up concentrate
    # Water top-up
    refill_pulse_L: float = 2.0
    water_pump_power_W: float = 20.0
    refill_pulse_s: float = 60.0
    # Evaporative cooler (wet pad + its own blower): supplies outside air cooled toward
    # its wet-bulb temperature. Works best in dry heat; adds humidity and uses water.
    cooler_flow_m3h: float = 900.0        # ~1 air change per minute for this house
    cooler_effectiveness: float = 0.75    # saturation efficiency of a cellulose pad
    cooler_power_W: float = 150.0         # blower + pad pump


@dataclass
class ReservoirConfig:
    capacity_L: float = 60.0
    pump_intake_L: float = 10.0           # below this the roots are not irrigated
    ec_per_ml_per_L: float = 0.29         # mS/cm added per ml of each part per litre
    ec_pulse_acidity_mmol: float = 1.0    # acidity added per nutrient pulse (all 3 parts)
    buffer_mmol_L_pH: float = 1.5         # pH buffer capacity of the solution
    ph_equilibrium: float = 6.5           # pH the solution relaxes to (CO2 exchange)
    ph_relax_h: float = 48.0
    source_ec: float = 0.2                # top-up water
    source_ph: float = 7.2
    source_buffer_mmol_L_pH: float = 2.0
    water_temp_tau_h: float = 18.0        # for a full reservoir; scales with volume
    salt_g_per_ec_L: float = 0.7          # grams of dissolved salts per (mS/cm x L)


@dataclass
class CropConfig:
    """Lettuce growth after Van Henten (1994), per m2 of crop area."""
    n_plants: int = 24
    crop_area_m2: float = 1.2             # 20 plants/m2
    # Van Henten (1994) parameters
    c_alpha: float = 0.68                 # CO2 -> sugar
    c_beta: float = 0.80                  # growth respiration efficiency
    c_gr_max: float = 5.0e-6              # 1/s
    c_gamma: float = 1.0
    c_Q10_gr: float = 1.6
    c_K: float = 0.9                      # light extinction
    c_lar: float = 75.0                   # m2 leaf / kg structural dry weight
    c_tau: float = 0.15                   # root fraction
    c_eps: float = 17.0e-9                # kg CO2 / J light use efficiency
    par_sat_W_m2: float = 100.0           # canopy light saturation scale (PAR, ~460 umol/m2/s)
    c_Gamma: float = 7.32e-5              # kg/m3 CO2 compensation point at 20 C
    c_Q10_Gamma: float = 2.0
    g_bnd: float = 0.007                  # m/s boundary layer conductance
    g_stm: float = 0.005                  # m/s stomatal conductance
    c_car1: float = -1.32e-5
    c_car2: float = 5.94e-4
    c_car3: float = -2.64e-3
    c_resp_sht: float = 3.47e-7           # 1/s
    c_resp_rt: float = 1.16e-7            # 1/s
    c_Q10_resp: float = 2.0
    init_nsdw: float = 0.72e-3            # kg/m2 at transplant
    init_sdw: float = 2.7e-3              # kg/m2 at transplant
    dry_matter_fraction: float = 0.06     # fresh weight = dry / this (lettuce ~4-7%)
    # Water and nutrient use
    transp_g_day: float = 3.6e-3          # m/s canopy vapour conductance in light
    transp_g_night_frac: float = 0.25
    transp_rad_coeff: float = 0.25        # fraction of absorbed PAR-equivalent energy used to transpire
    mineral_fraction: float = 0.12        # mineral mass / dry mass
    alkalinity_mmol_per_gDW: float = 1.0  # OH- released per g DW grown (nitrate uptake)
    # Health
    health_damage_per_h: float = 0.02     # at stress = 1 (~2 days from healthy to lost)
    health_recovery_per_h: float = 0.01
    greenness_tau_h: float = 24.0


@dataclass
class SensorConfig:
    noise_std: dict = field(default_factory=lambda: {
        "co2": 20.0,           # ppm
        "humidity": 2.0,       # %RH
        "temperature": 0.3,    # C
        "pH": 0.03,
        "EC": 0.03,            # mS/cm
        "water_temp": 0.2,     # C
        "ldr_rel": 0.05,       # multiplicative
        "volume": 0.5,         # L
        "pixel_area": 0.02,
        "greenness": 0.02,
        "health_index": 0.03,
        "tipburn_index": 0.01,  # fraction of leaf margin browned
    })
    camera_interval_h: float = 1.0
    camera_min_par_W_m2: float = 15.0     # too dark to segment below this


@dataclass
class QualityConfig:
    """Harvest quality model (see quality.py). Thresholds are literature-informed defaults."""
    tipburn_dli_mol: float = 42.0         # mol/m2/day: above sunny-season sun-only DLI (~40 here)
    tipburn_dli_span_mol: float = 20.0    # full risk at threshold + span
    tipburn_rh: float = 85.0              # %RH in the dark above which Ca transport fails
    tipburn_ec: float = 2.2               # mS/cm above which salinity suppresses Ca uptake
    tipburn_ec_span: float = 1.0
    tipburn_vpd_kPa: float = 1.5          # marginal leaf burn under high evaporative demand
    tipburn_vpd_span_kPa: float = 1.5
    tipburn_rgr_ref_per_day: float = 0.15 # relative growth rate counted as "fast"
    tipburn_rate_per_h: float = 6.0e-4    # hazard at full risk and reference growth
    bolting_base_C: float = 24.0          # air temperature above which bolting pressure builds
    bolting_degree_hours_scale: float = 4000.0
    grade_reject_below: float = 0.5       # quality below which a head is unsellable
    grade_premium_from: float = 0.8       # quality from which a head is fully marketable


@dataclass
class ResourceConfig:
    """How the consumables are combined into one objective, without any currency.

    ``relative_cost`` is each resource's unit cost relative to 1 ml of nutrient
    concentrate, from global-average retail prices of hydroponic supplies (only
    the ratios matter: a currency or a national price level cancels out). One
    "resource unit" is therefore what 1 ml of nutrient concentrate costs anywhere.
    Electricity is kept separate as energy (kWh), its own objective.
    """
    relative_cost: dict = field(default_factory=lambda: {
        "nutrient_ml": 1.0,      # multi-part concentrate, per ml dosed (all parts together)
        "acid_ml": 1.0,          # pH-down concentrate
        "base_ml": 1.0,          # pH-up concentrate
        "water_L": 0.1,          # mains water, per litre (reservoir top-up and cooler pad)
    })


@dataclass
class SimConfig:
    dt_minutes: float = 15.0
    substep_s: float = 180.0
    cycle_days: float = 35.0              # transplant -> harvest
    outdoor_co2_ppm: float = 420.0
    health_dead: float = 0.1              # crop lost below this
    domain_randomization: bool = True
    randomization_scale: float = 0.15     # +/- fraction on randomised parameters


@dataclass
class EnvConfig:
    greenhouse: GreenhouseConfig = field(default_factory=GreenhouseConfig)
    actuators: ActuatorConfig = field(default_factory=ActuatorConfig)
    reservoir: ReservoirConfig = field(default_factory=ReservoirConfig)
    crop: CropConfig = field(default_factory=CropConfig)
    sensors: SensorConfig = field(default_factory=SensorConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    resources: ResourceConfig = field(default_factory=ResourceConfig)
    sim: SimConfig = field(default_factory=SimConfig)


# (section, attribute) pairs scaled by domain randomization
RANDOMIZED = [
    ("greenhouse", "cover_U_W_m2K"),
    ("greenhouse", "transmissivity"),
    ("greenhouse", "infiltration_ach"),
    ("actuators", "fan_flow_m3h"),
    ("actuators", "cooler_effectiveness"),
    ("reservoir", "buffer_mmol_L_pH"),
    ("crop", "c_eps"),
    ("crop", "transp_g_day"),
    ("crop", "mineral_fraction"),
    ("crop", "alkalinity_mmol_per_gDW"),
]
