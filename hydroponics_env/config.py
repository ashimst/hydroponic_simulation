"""Every physical parameter of the simulator, with unit, source and uncertainty range.

Each parameter is declared with ``p(value, unit, source, lo, hi, dr)``:

  value   nominal value (the Dhulikhel rig, or the literature when the rig has no number)
  unit    physical unit
  source  where the value comes from (short citation; full list in docs/SIMULATOR.md)
  lo, hi  plausible range (literature spread or engineering tolerance)
  dr      True if domain randomisation samples it (within the range scaled by
          ``SimConfig.randomization_scale``, see ``randomize``)

``docs/SIMULATOR.md`` is generated from these declarations
(``python -m hydroponics_env.docs``), so the table and the code cannot disagree.
``EnvConfig`` bundles all sections.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, fields


def p(value, unit="-", source="", lo=None, hi=None, dr=False):
    return field(default=value, metadata={"unit": unit, "source": source, "lo": lo, "hi": hi, "dr": dr})


# ---------------------------------------------------------------- site
@dataclass
class SiteConfig:
    name: str = p("dhulikhel", source="rig location")
    latitude_deg: float = p(27.62, "deg N", "rig location")
    longitude_deg: float = p(85.55, "deg E", "rig location")
    elevation_m: float = p(1550.0, "m", "rig location (SRTM)")
    utc_offset_h: float = p(5.75, "h", "Nepal Standard Time")
    outdoor_co2_ppm: float = p(420.0, "ppm", "NOAA global mean 2023", 410.0, 440.0)
    weather_csv: str = p("", source="data/weather/<name>_hourly.csv when empty")

    @property
    def pressure_kPa(self) -> float:
        """Standard-atmosphere pressure at the site's elevation (ICAO barometric formula)."""
        return 101.325 * (1.0 - 2.25577e-5 * self.elevation_m) ** 5.25588


# ---------------------------------------------------------------- greenhouse structure
@dataclass
class GreenhouseConfig:
    floor_area_m2: float = p(6.0, "m2", "rig (2 m x 3 m)")
    volume_m3: float = p(15.0, "m3", "rig")
    cover_area_m2: float = p(30.0, "m2", "rig (roof + walls)")
    transmissivity: float = p(0.70, "-", "single PE film, aged; Giacomelli & Roberts 1993", 0.55, 0.80, True)
    cover_U_W_m2K: float = p(4.0, "W/m2/K", "single PE film, still air; Papadakis et al. 2000", 3.0, 6.0, True)
    cover_U_wind_W_m2K_per_ms: float = p(0.5, "W/m2/K per m/s", "wind term of film U-value; Papadakis et al. 2000", 0.2, 1.0, True)
    sky_loss_W_m2K: float = p(2.0, "W/m2/K", "net long-wave exchange floor-sky through LW-transparent PE (linearised)", 1.0, 4.0, True)
    infiltration_ach: float = p(0.5, "1/h", "tight small house, calm; ASABE EP406", 0.3, 1.0, True)
    infiltration_wind_ach_per_ms: float = p(0.15, "1/h per m/s", "wind-driven leakage; Baptista et al. 1999", 0.05, 0.3, True)
    air_heat_capacity_J_K: float = p(4.0e4, "J/K", "air (15.5 kJ/K at 1550 m) + light frame, film, canopy", 3.0e4, 6.0e4, True)
    mass_heat_capacity_J_K: float = p(4.0e5, "J/K", "floor surface layer, benches, channels (lumped)", 2.0e5, 8.0e5, True)
    mass_air_W_K: float = p(100.0, "W/K", "convection 8 W/m2/K on ~12 m2 of floor + benches", 60.0, 150.0, True)
    ground_U_W_m2K: float = p(1.0, "W/m2/K", "floor slab to deep soil", 0.5, 2.0, True)
    solar_to_air_fraction: float = p(0.10, "-", "share of non-canopy transmitted sun absorbed by frame/film (to air)", 0.05, 0.25, True)
    condensation_rate_m_s: float = p(2.0e-3, "m/s", "mass-transfer coefficient to a cold film", 1.0e-3, 4.0e-3)


# ---------------------------------------------------------------- actuators
@dataclass
class ActuatorConfig:
    fan_flow_m3h: float = p(300.0, "m3/h", "rig fan rating (free air)", 240.0, 360.0, True)
    single_fan_efficiency: float = p(0.6, "-", "one fan against closed opposite side (pressure-limited)", 0.4, 0.8)
    fan_power_W: float = p(40.0, "W", "rig fan rating, per fan")
    heater_power_W: float = p(1500.0, "W", "rig heater rating")
    lamp_power_W: float = p(200.0, "W", "rig LED rating")
    lamp_efficacy_umol_J: float = p(2.5, "umol/J", "white/red LED fixture; DLC 2023 list median", 1.8, 3.0, True)
    dose_pulse_ml: float = p(5.0, "ml", "rig peristaltic pump, per nutrient part per pulse")
    acid_pulse_ml: float = p(1.0, "ml", "rig peristaltic pump, pH-down per pulse")
    base_pulse_ml: float = p(1.0, "ml", "rig peristaltic pump, pH-up per pulse")
    acid_strength_mmol_ml: float = p(1.5, "mmol H+/ml", "diluted HNO3/H3PO4 pH-down (~10 %)", 1.0, 2.5)
    base_strength_mmol_ml: float = p(1.5, "mmol OH-/ml", "diluted KOH pH-up", 1.0, 2.5)
    dosing_pump_power_W: float = p(4.0, "W", "rig pump rating")
    dosing_pulse_s: float = p(3.0, "s", "rig pump, pulse length")
    refill_pulse_L: float = p(2.0, "L", "rig top-up valve, per pulse")
    water_pump_power_W: float = p(20.0, "W", "rig pump rating")
    refill_pulse_s: float = p(60.0, "s", "rig top-up, pulse length")
    cooler_flow_m3h: float = p(900.0, "m3/h", "rig evaporative cooler rating", 700.0, 1000.0, True)
    cooler_effectiveness: float = p(0.75, "-", "cellulose pad saturation efficiency; ASHRAE HVAC Apps ch. 52", 0.6, 0.85, True)
    cooler_power_W: float = p(150.0, "W", "rig cooler blower + pad pump")
    air_speed_base_m_s: float = p(0.1, "m/s", "still greenhouse air; Stanghellini 1987", 0.05, 0.2)
    air_speed_per_fan_m_s: float = p(0.25, "m/s", "canopy air speed added per running fan", 0.1, 0.4, True)
    air_speed_cooler_m_s: float = p(0.4, "m/s", "canopy air speed added by the cooler", 0.2, 0.6)

    def lamp_par_W_m2(self, crop_area_m2: float) -> float:
        """PAR from the lamp on the crop (W/m2): photon output spread over the crop area."""
        return self.lamp_power_W * self.lamp_efficacy_umol_J / 4.57 / crop_area_m2


# ---------------------------------------------------------------- reservoir and solution chemistry
@dataclass
class ReservoirConfig:
    capacity_L: float = p(60.0, "L", "rig reservoir")
    pump_intake_L: float = p(10.0, "L", "rig: below this the circulation pump runs dry")
    float_valve_fraction: float = p(0.4, "-", "low-level float valve: top-up forced on below this share of capacity "
                                    "(standard mechanical safeguard; acts on the true level, independent of firmware)")
    initial_fill_fraction: float = p(0.9, "-", "protocol: reservoir filled to 90 % at transplant")
    initial_ec: float = p(1.4, "mS/cm", "protocol: fresh solution at transplant")
    initial_ph: float = p(6.0, "-", "protocol: solution adjusted at transplant")
    ec_per_ml_per_L: float = p(0.29, "mS/cm per (ml/L)", "3-part concentrate, label dilution", 0.25, 0.33)
    salt_g_per_ec_L: float = p(0.7, "g per (mS/cm L)", "TDS/EC ~0.7 g/L per mS/cm; Resh 2013")
    phosphate_mmol_per_ec_L: float = p(0.8, "mmol P per (mS/cm L)", "~1.2 mM P at EC 1.5; Resh 2013 lettuce formula", 0.5, 1.0, True)
    nutrient_acidity_mmol_per_ec_L: float = p(0.15, "mmol H+ per (mS/cm L)", "acidic A/B concentrate (NH4+, H3PO4)", 0.0, 0.4, True)
    source_ec: float = p(0.15, "mS/cm", "Dhulikhel tap/groundwater (background salts)", 0.05, 0.4)
    source_alkalinity_meq_L: float = p(1.5, "meq/L", "Kathmandu-valley groundwater HCO3-", 0.5, 4.0, True)
    root_zone_co2_factor: float = p(2.0, "-", "dissolved CO2 above air equilibrium from root respiration", 1.0, 5.0, True)
    water_air_UA_W_K: float = p(3.9, "W/K", "gives an 18 h time constant at 60 L", 2.0, 8.0, True)


# ---------------------------------------------------------------- crop
@dataclass
class CropConfig:
    """Lettuce growth after Van Henten (1994); transpiration after Stanghellini (1987)."""
    n_plants: int = p(24, "plants", "rig")
    plant_density_m2: float = p(20.0, "plants/m2", "rig channel spacing")
    c_alpha: float = p(0.68, "-", "Van Henten 1994")
    c_beta: float = p(0.80, "-", "Van Henten 1994")
    c_gr_max: float = p(5.0e-6, "1/s", "Van Henten 1994")
    c_gamma: float = p(1.0, "-", "Van Henten 1994")
    c_Q10_gr: float = p(1.6, "-", "Van Henten 1994")
    c_K: float = p(0.9, "-", "Van Henten 1994")
    c_lar: float = p(75.0, "m2/kg", "Van Henten 1994")
    c_tau: float = p(0.15, "-", "Van Henten 1994 (root share of structural dry weight)")
    c_eps: float = p(17.0e-9, "kg CO2/J", "Van Henten 1994", 14.0e-9, 20.0e-9, True)
    par_sat_W_m2: float = p(100.0, "W/m2 PAR", "lettuce canopy saturation ~460 umol/m2/s; Both 1997", 80.0, 130.0, True)
    c_Gamma: float = p(7.32e-5, "kg/m3", "Van Henten 1994 (CO2 compensation at 20 C)")
    c_Q10_Gamma: float = p(2.0, "-", "Van Henten 1994")
    g_bnd: float = p(0.007, "m/s", "Van Henten 1994")
    g_stm: float = p(0.005, "m/s", "Van Henten 1994")
    c_car1: float = p(-1.32e-5, "m/s/K2", "Van Henten 1994")
    c_car2: float = p(5.94e-4, "m/s/K", "Van Henten 1994")
    c_car3: float = p(-2.64e-3, "m/s", "Van Henten 1994")
    c_resp_sht: float = p(3.47e-7, "1/s", "Van Henten 1994")
    c_resp_rt: float = p(1.16e-7, "1/s", "Van Henten 1994")
    c_Q10_resp: float = p(2.0, "-", "Van Henten 1994")
    init_nsdw: float = p(0.72e-3, "kg/m2", "Van Henten 1994 (transplant)")
    init_sdw: float = p(2.7e-3, "kg/m2", "Van Henten 1994 (transplant)")
    dry_matter_fraction: float = p(0.05, "-", "butterhead/leaf lettuce 4-6 % DM; USDA SR", 0.04, 0.065, True)
    par_fraction: float = p(0.47, "-", "PAR share of global radiation; McCree 1972")
    canopy_absorptance: float = p(0.80, "-", "short-wave absorptance of a closed canopy")
    leaf_dimension_m: float = p(0.10, "m", "lettuce leaf characteristic size")
    lai_max_transp: float = p(3.0, "m2/m2", "LAI exchanging with the air; inner leaves of a closed head do not (Stanghellini 1987)", 2.5, 4.0)
    rs_min_s_m: float = p(82.0, "s/m", "Stanghellini 1987; Vanthoor 2011", 60.0, 110.0, True)
    mineral_fraction: float = p(0.12, "-", "ash/minerals per dry mass; lettuce", 0.09, 0.15)
    p_uptake_mmol_per_gDW: float = p(0.12, "mmol/g DW", "0.37 % P in lettuce DW (range 0.3-0.8 %)", 0.09, 0.2, True)
    alkalinity_mmol_per_gDW: float = p(0.3, "mmol OH-/g DW", "net anion excess uptake on nitrate; Bar-Yosef 1999", 0.1, 0.6, True)
    # root-zone response
    ph_opt_lo: float = p(5.5, "-", "lettuce optimum; Resh 2013")
    ph_opt_hi: float = p(6.2, "-", "lettuce optimum; Resh 2013")
    ph_zero_lo: float = p(3.8, "-", "growth extrapolates to 0")
    ph_zero_hi: float = p(9.5, "-", "growth extrapolates to 0 (lettuce at pH 8 grows at ~half rate)")
    fe_onset_ph: float = p(6.6, "-", "Fe-EDTA availability falls above ~6.5; chelate-dependent", 6.3, 7.0, True)
    fe_span_ph: float = p(1.0, "pH", "from onset to full Fe-deficiency effect")
    fe_min: float = p(0.4, "-", "greenness factor at full Fe deficiency")
    # health
    health_damage_per_h: float = p(0.02, "1/h", "stress 1 -> lost in ~2 days")
    health_recovery_per_h: float = p(0.01, "1/h", "recovery rate")
    greenness_tau_h: float = p(48.0, "h", "chlorophyll turnover, days")

    @property
    def crop_area_m2(self) -> float:
        return self.n_plants / self.plant_density_m2


# ---------------------------------------------------------------- quality
@dataclass
class QualityConfig:
    """Harvest quality model (see quality.py)."""
    tipburn_rate_per_h: float = p(2.0e-3, "1/h", "calibrated: default rules ~5-15 % tipburn in spring (G0 band)", 1.0e-3, 4.0e-3, True)
    tipburn_rgr_ref_per_day: float = p(0.15, "1/day", "relative growth rate counted as fast")
    ca_transp_ref_kg_m2s: float = p(1.2e-5, "kg/m2 leaf/s", "leaf transpiration that meets Ca demand; Frantz et al. 2004", 0.8e-5, 1.8e-5, True)
    ca_night_rh_lo: float = p(70.0, "%RH", "night RH below which root-pressure supply is nil; Collier & Tibbitts 1984")
    ca_night_rh_hi: float = p(95.0, "%RH", "night RH giving full root-pressure supply")
    ca_salinity_ec: float = p(2.0, "mS/cm", "EC above which Ca uptake is suppressed; Lee et al. 2013")
    ca_salinity_span: float = p(1.5, "mS/cm", "EC span to the full salinity effect")
    ca_salinity_max_loss: float = p(0.6, "-", "Ca supply lost at full salinity")
    bolting_base_C: float = p(24.0, "C", "lettuce bolting/bitterness temperature; Waycott 1995", 22.0, 26.0)
    bolting_onset_degree_h: float = p(500.0, "C h", "thermal time before visible bolting")
    bolting_span_degree_h: float = p(2500.0, "C h", "thermal time from onset to a fully bolted head")
    necrosis_stress: float = p(0.5, "-", "stress level above which damage is permanent")
    necrosis_rate_per_h: float = p(0.02, "1/h", "permanent leaf damage rate at stress 1")
    grade_reject_below: float = p(0.5, "-", "quality below which a head is unsellable")
    grade_premium_from: float = p(0.8, "-", "quality from which a head is fully marketable")


# ---------------------------------------------------------------- sensors
@dataclass
class SensorConfig:
    noise_std: dict = field(default_factory=lambda: {
        "co2": 20.0, "humidity": 2.0, "temperature": 0.3, "pH": 0.03, "EC": 0.03,
        "water_temp": 0.2, "ldr_rel": 0.05, "volume": 0.5,
        "outdoor_temperature": 0.3, "outdoor_humidity": 3.0,
        "pixel_area": 0.03, "greenness": 0.03, "health_index": 0.05, "tipburn_index": 0.015,
    }, metadata={"unit": "sensor units", "source": "datasheets (SCD30, SHT31, DFRobot pH/EC, DS18B20); CV error from segmentation studies"})
    camera_bias_rel: float = p(0.05, "-", "per-cycle multiplicative bias of CV estimates (lighting, lens)")
    tipburn_detect_min: float = p(0.02, "-", "browned-margin fraction below which CV sees nothing")
    camera_interval_h: float = p(1.0, "h", "rig")
    camera_min_par_W_m2: float = p(15.0, "W/m2", "too dark to segment below this")
    lamp_ldr_calibration: float = p(1.0, "-", "lamp contribution the controller assumes (x nominal lamp PAR)")


# ---------------------------------------------------------------- resources (no currency)
@dataclass
class ResourceConfig:
    """Consumables combined into one objective without any currency.

    ``relative_cost`` is each resource's unit cost relative to 1 ml of nutrient
    concentrate (global-average retail ratios; currency and price level cancel).
    """
    relative_cost: dict = field(default_factory=lambda: {
        "nutrient_ml": 1.0, "acid_ml": 1.0, "base_ml": 1.0, "water_L": 0.1,
    }, metadata={"unit": "units per ml or L", "source": "global retail price ratios of hydroponic supplies"})


# ---------------------------------------------------------------- simulation
@dataclass
class SimConfig:
    dt_minutes: float = p(15.0, "min", "control period")
    substep_s: float = p(180.0, "s", "RK4 sub-step (shortened automatically for stiff air exchange)")
    cycle_days: float = p(35.0, "d", "transplant -> harvest")
    health_dead: float = p(0.1, "-", "crop lost below this health")
    domain_randomization: bool = p(True, "-", "sample DR parameters at each reset")
    randomization_scale: float = p(0.5, "-", "fraction of each parameter's range sampled (1 = full range, DR-wide)")


@dataclass
class EnvConfig:
    site: SiteConfig = field(default_factory=SiteConfig)
    greenhouse: GreenhouseConfig = field(default_factory=GreenhouseConfig)
    actuators: ActuatorConfig = field(default_factory=ActuatorConfig)
    reservoir: ReservoirConfig = field(default_factory=ReservoirConfig)
    crop: CropConfig = field(default_factory=CropConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    sensors: SensorConfig = field(default_factory=SensorConfig)
    resources: ResourceConfig = field(default_factory=ResourceConfig)
    sim: SimConfig = field(default_factory=SimConfig)


SECTIONS = ("site", "greenhouse", "actuators", "reservoir", "crop", "quality", "sensors", "resources", "sim")


def parameters(cfg: EnvConfig | None = None):
    """Yield (section, name, value, metadata) for every declared parameter."""
    cfg = cfg or EnvConfig()
    for sec in SECTIONS:
        obj = getattr(cfg, sec)
        for f in fields(obj):
            yield sec, f.name, getattr(obj, f.name), f.metadata


def randomized_parameters():
    return [(s, n, m["lo"], m["hi"]) for s, n, v, m in parameters() if m.get("dr")]


def randomize(cfg: EnvConfig, rng, scale: float | None = None) -> EnvConfig:
    """Sample every DR parameter uniformly in [nominal - scale*(nominal-lo), nominal + scale*(hi-nominal)].

    Sampling is log-uniform when the range spans more than a factor of 2.
    """
    cfg = copy.deepcopy(cfg)
    s = cfg.sim.randomization_scale if scale is None else scale
    for sec, name, lo, hi in randomized_parameters():
        obj = getattr(cfg, sec)
        v = getattr(obj, name)
        a, b = v - s * (v - lo), v + s * (hi - v)
        if a > 0 and b / a > 2.0:
            setattr(obj, name, float(math.exp(rng.uniform(math.log(a), math.log(b)))))
        else:
            setattr(obj, name, float(rng.uniform(a, b)))
    return cfg


def geometric_scale(cfg: EnvConfig, area_x: float) -> EnvConfig:
    """A physically scaled rig: floor area x ``area_x`` with the same shape and planting density.

    Lengths scale with sqrt(area_x), so volume and cover area scale with area_x^1.5 and
    area_x (approx., same height-to-span ratio kept for the walls). Plants, reservoir,
    dosing pulses, lamp, heater, fans and cooler scale with their loads.
    """
    cfg = copy.deepcopy(cfg)
    gh, act, res, c = cfg.greenhouse, cfg.actuators, cfg.reservoir, cfg.crop
    vol_x = area_x ** 1.5
    gh.floor_area_m2 *= area_x
    gh.volume_m3 *= vol_x
    gh.cover_area_m2 *= area_x
    gh.air_heat_capacity_J_K *= vol_x
    gh.mass_heat_capacity_J_K *= area_x
    gh.mass_air_W_K *= area_x
    c.n_plants = max(1, int(round(c.n_plants * area_x)))
    plant_x = c.n_plants / CropConfig().n_plants if c.n_plants else area_x
    res.capacity_L *= plant_x
    res.pump_intake_L *= plant_x
    res.water_air_UA_W_K *= plant_x ** (2.0 / 3.0)
    act.dose_pulse_ml *= plant_x
    act.acid_pulse_ml *= plant_x
    act.base_pulse_ml *= plant_x
    act.refill_pulse_L *= plant_x
    act.lamp_power_W *= plant_x
    act.heater_power_W *= area_x
    act.fan_flow_m3h *= vol_x
    act.fan_power_W *= vol_x
    act.cooler_flow_m3h *= vol_x
    act.cooler_power_W *= vol_x
    return cfg


def replicate(cfg: EnvConfig, k: int) -> EnvConfig:
    """k identical rigs side by side as one: every extensive quantity x k (a per-plant invariance test)."""
    cfg = copy.deepcopy(cfg)
    gh, act, res, c = cfg.greenhouse, cfg.actuators, cfg.reservoir, cfg.crop
    for obj, names in (
        (gh, ("floor_area_m2", "volume_m3", "cover_area_m2", "air_heat_capacity_J_K", "mass_heat_capacity_J_K",
              "mass_air_W_K")),
        (act, ("fan_flow_m3h", "fan_power_W", "heater_power_W", "lamp_power_W", "dose_pulse_ml", "acid_pulse_ml",
               "base_pulse_ml", "refill_pulse_L", "water_pump_power_W", "dosing_pump_power_W", "cooler_flow_m3h",
               "cooler_power_W")),
        (res, ("capacity_L", "pump_intake_L", "water_air_UA_W_K")),
    ):
        for n in names:
            setattr(obj, n, getattr(obj, n) * k)
    c.n_plants *= k
    return cfg
