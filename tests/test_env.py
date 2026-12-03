"""Simulator acceptance tests (gate G0, part 1).

Closure (energy, water, CO2, nutrients, phosphate) is exact bookkeeping: the
accumulator states integrate the same flux expressions as the physical states,
so a mismatch means a flux is missing or counted twice.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", message=".*SYNTHETIC.*")

from controllers import DoNothing, RuleBased  # noqa: E402
from hydroponics_env import EnvConfig, HydroponicsEnv, OBS_NAMES  # noqa: E402
from hydroponics_env import climate, dynamics as dyn, objectives, reservoir  # noqa: E402
from hydroponics_env.config import SiteConfig, geometric_scale, replicate  # noqa: E402
from hydroponics_env.env import SPLITS, config_hash  # noqa: E402
from hydroponics_env.site import SitePhysics  # noqa: E402


def cfg_fixed(days=2.0, **sim):
    cfg = EnvConfig()
    cfg.sim.domain_randomization = False
    cfg.sim.cycle_days = days
    for k, v in sim.items():
        setattr(cfg.sim, k, v)
    return cfg


def short_env(days=2.0, seed=0, cfg=None, **kw):
    kw.setdefault("split", "train")
    return HydroponicsEnv(cfg or cfg_fixed(days), seed=seed, **kw)


def rollout(env, ctrl, seed=0, options=None, mutate=None):
    obs, _ = env.reset(seed=seed, options=options)
    infos, n = [], 0
    while True:
        a = ctrl.act(obs, n)
        if mutate is not None:
            a = mutate(a, n)
        obs, r, te, tr, info = env.step(a)
        assert np.all(np.isfinite(obs)) and np.all(np.abs(obs) <= 1.0)
        assert np.isfinite(r)
        infos.append(info)
        n += 1
        if te or tr:
            return infos, te


# ---------------------------------------------------------------- basics
def test_exact_episode_length_and_obs_layout():
    env = short_env(days=1.0)
    infos, dead = rollout(env, RuleBased())
    assert not dead and len(infos) == 96
    assert env.observation_space.shape == (len(OBS_NAMES),) == (47 - 9,)


def test_determinism():
    a, _ = rollout(short_env(seed=3), RuleBased(), seed=3)
    b, _ = rollout(short_env(seed=3), RuleBased(), seed=3)
    assert [i["reward_total"] for i in a] == [i["reward_total"] for i in b]


def test_domain_randomization_varies_and_is_seeded():
    cfg = EnvConfig()
    cfg.sim.cycle_days = 0.5
    env = HydroponicsEnv(cfg, seed=0, split="train")
    env.reset(seed=1)
    t1 = env.cfg.greenhouse.transmissivity
    env.reset(seed=2)
    t2 = env.cfg.greenhouse.transmissivity
    env.reset(seed=1)
    assert env.cfg.greenhouse.transmissivity == t1 != t2


# ---------------------------------------------------------------- closure
def _storage(env, x):
    gh = env.cfg.greenhouse
    return gh.air_heat_capacity_J_K * x[dyn.T_AIR] + gh.mass_heat_capacity_J_K * x[dyn.T_MASS] + x[dyn.H_W]


def test_exact_closure_energy_water_co2_nutrients():
    env = short_env(days=3.0)
    obs, _ = env.reset(seed=2, options={"year": 2020, "start_doy": 120})
    ctrl = RuleBased()
    x0, s0 = list(env.x), _storage(env, env.x)
    gh, res, act = env.cfg.greenhouse, env.cfg.reservoir, env.cfg.actuators
    water_in = n_in = p_in = 0.0
    n = 0
    while True:
        a = ctrl.act(obs, n)
        a[8] = 1 if n % 7 == 0 else a[8]                 # exercise the cooler too
        a[2] = 1 if n % 50 == 0 else a[2]                # and nutrient dosing
        obs, _, te, tr, info = env.step(a)
        water_in += info["water_L"] - info["cooler_water_L"] + (info["acid_ml"] + info["base_ml"] + info["nutrient_ml"]) / 1000
        dN = info["nutrient_ml"] * res.ec_per_ml_per_L
        n_in += dN + (info["water_L"] - info["cooler_water_L"]) * res.source_ec
        p_in += dN * res.phosphate_mmol_per_ec_L
        n += 1
        if te or tr:
            break
    x = env.x
    heat = x[dyn.A_HEAT] - x0[dyn.A_HEAT]
    assert _storage(env, x) - s0 == pytest.approx(heat, rel=1e-9, abs=1.0)
    water = x[dyn.VOL] + x[dyn.CHI] * gh.volume_m3 - x0[dyn.VOL] - x0[dyn.CHI] * gh.volume_m3
    assert water == pytest.approx(water_in + x[dyn.A_WATER], abs=1e-6)
    assert (x[dyn.CO2] - x0[dyn.CO2]) * gh.volume_m3 == pytest.approx(
        x[dyn.A_CO2_EXCH] - x[dyn.A_CO2_UPTAKE], rel=1e-9, abs=1e-12)
    assert x[dyn.NEC] - x0[dyn.NEC] == pytest.approx(n_in + x[dyn.A_MINERAL], abs=1e-6)
    assert x[dyn.PHOS] - x0[dyn.PHOS] == pytest.approx(p_in + x[dyn.A_PHOS], abs=1e-6)
    assert act.lamp_power_W > climate.lamp_radiant_W(act, 1.0) > 0


def test_objective_increments_sum_to_cycle_totals():
    env = short_env(days=2.0)
    infos, _ = rollout(env, RuleBased())
    total = np.sum([i["objectives"] for i in infos], axis=0)
    t = infos[-1]["totals"]
    m0 = infos[0]["totals"]["marketable_g"] - infos[0]["objectives"][0]
    q0 = infos[0]["totals"]["quality"] - infos[0]["objectives"][1]
    assert total[0] == pytest.approx(t["marketable_g"] - m0)
    assert total[1] == pytest.approx(t["quality"] - q0)
    assert -total[2] == pytest.approx(t["energy_kwh"])
    assert -total[3] == pytest.approx(t["resource_units"])
    assert sum(i["reward_total"] for i in infos) == pytest.approx(objectives.scalarise(total, env.weights))


# ---------------------------------------------------------------- chemistry
def test_charge_balance_titration():
    co2 = reservoir.dissolved_co2_M(EnvConfig().reservoir, 420.0, 84.0)
    P, V = 60.0, 50.0
    phs = np.linspace(4.0, 8.5, 19)
    alks = [reservoir.alkalinity_for_ph(ph, P, V, co2) for ph in phs]
    assert np.all(np.diff(alks) > 0)                                       # monotone titration curve
    for ph, a in zip(phs, alks):
        assert reservoir.solve_ph(a, P, V, co2, guess=6.0) == pytest.approx(ph, abs=1e-6)
    grid = np.linspace(5.0, 9.0, 41)
    betas = [reservoir.buffer_capacity(ph, P, V, 0.0) for ph in grid]           # phosphate alone
    assert 6.9 < grid[int(np.argmax(betas))] < 7.5                              # pKa2 ~7.2
    # the open carbonate system adds buffering that grows with pH
    assert reservoir.buffer_capacity(7.5, P, V, co2) > reservoir.buffer_capacity(7.5, P, V, 0.0)


def test_ph_down_and_up_pulses():
    env = short_env()
    env.reset(seed=0)
    ph0 = env.model.pH
    env.step(np.array([0, 1, 0, 0, 0, 0, 0, 0, 0]))
    ph1 = env.model.pH
    assert ph1 < ph0 - 0.05
    env.step(np.array([1, 0, 0, 0, 0, 0, 0, 0, 0]))
    assert env.model.pH > ph1 + 0.05


def test_unmanaged_solution_drifts_alkaline():
    """No pH control: nitrate uptake and alkaline top-up water raise the pH (acid has value)."""
    env = short_env(days=14.0)
    rules = RuleBased()

    def no_ph(a, n):
        a[0] = a[1] = 0
        return a
    infos, _ = rollout(env, rules, options={"year": 2020, "start_doy": 100}, mutate=no_ph)
    assert infos[-1]["pH"] > 6.6


# ---------------------------------------------------------------- site physics
def test_psychrometrics_and_pressure():
    sea = SitePhysics(SiteConfig(elevation_m=0.0))
    site = SitePhysics(SiteConfig())
    assert sea.P_kPa == pytest.approx(101.325)
    assert site.P_kPa == pytest.approx(84.2, abs=0.3)
    assert sea.gamma_kPa_K == pytest.approx(0.0665, abs=0.0015)       # FAO-56 table 2.2
    assert sea.wet_bulb_C(30.0, 50.0) == pytest.approx(22.0, abs=0.3)   # psychrometric chart
    assert site.wet_bulb_C(30.0, 50.0) < sea.wet_bulb_C(30.0, 50.0)
    assert site.ppm_to_kg_m3 == pytest.approx(1.83e-6 * site.P_kPa / 101.325 * 1.0, rel=0.03)


def test_evaporative_cooler_cools_dry_air_and_uses_water():
    from hydroponics_env.config import ActuatorConfig
    act, sp = ActuatorConfig(), SitePhysics(SiteConfig())
    Q, T_sup, chi_sup = climate.cooler_supply(act, sp, 1.0, 32.0, 30.0)
    assert Q > 0 and 21.0 < T_sup < 26.0
    assert chi_sup > climate.vapour_density(32.0, 30.0)
    assert climate.cooler_supply(act, sp, 1.0, 32.0, 90.0)[1] > 30.0

    midday = {}
    for cooler in (0, 1):
        env = short_env(days=1.0)
        env.reset(seed=0, options={"year": 2021, "start_doy": 110})
        a = np.zeros(9, dtype=int)
        a[3] = a[4] = 1
        a[8] = cooler
        temps, water = [], 0.0
        for _ in range(96):
            _, _, _, _, info = env.step(a)
            water += info["cooler_water_L"]
            if 10 <= info["hour"] < 15:
                temps.append(info["temperature"])
            assert 0 < info["humidity"] <= 100
        midday[cooler] = np.mean(temps)
        assert (water > 3.0) == bool(cooler) and (info["energy_cooler_kWh"] > 0) == bool(cooler)
    assert midday[1] < midday[0] - 1.5


def test_night_inversion_possible():
    """Clear calm nights: the closed house can fall below outdoor (long-wave loss to the sky)."""
    env = short_env(days=10.0)
    infos, _ = rollout(env, DoNothing(), options={"year": 2019, "start_doy": 330})
    night = [i["temperature"] - i["outdoor_temp"] for i in infos if i["hour"] < 5 and i["cloud"] < 0.2]
    assert len(night) > 0 and min(night) < 0.0


# ---------------------------------------------------------------- invariances and hooks
def test_replication_invariance():
    base = cfg_fixed(1.0)
    a, _ = rollout(short_env(cfg=base), RuleBased(capacity_L=60.0), seed=4)
    b, _ = rollout(short_env(cfg=replicate(base, 2)), RuleBased(capacity_L=120.0), seed=4)
    ta, tb = a[-1]["totals"], b[-1]["totals"]
    for k in ta:
        assert tb[k] == pytest.approx(ta[k], rel=1e-6, abs=1e-9)


def test_geometric_scale_runs_and_keeps_per_plant_scale():
    cfg = geometric_scale(cfg_fixed(1.0), 4.0)
    assert cfg.crop.n_plants == 96
    infos, dead = rollout(short_env(cfg=cfg), RuleBased(capacity_L=cfg.reservoir.capacity_L))
    assert not dead and 0 < infos[-1]["totals"]["energy_kwh"] < 5.0


def test_snapshot_restore_is_exact():
    env = short_env(days=1.0)
    env.reset(seed=5)
    a = np.array([0, 0, 1, 1, 1, 1, 0, 1, 0])
    for _ in range(20):
        env.step(a)
    snap = env.get_state()
    first = [env.step(a)[1] for _ in range(10)]
    env.set_state(snap)
    second = [env.step(a)[1] for _ in range(10)]
    assert first == second


def test_zero_disturbance_is_bit_identical():
    a, _ = rollout(short_env(), RuleBased(), seed=6)
    env = short_env()
    env.set_disturbance()
    b, _ = rollout(env, RuleBased(), seed=6)
    assert [i["reward_total"] for i in a] == [i["reward_total"] for i in b]
    env = short_env()
    env.set_disturbance(heat_W=300.0)
    c, _ = rollout(env, RuleBased(), seed=6)
    assert np.mean([i["temperature"] for i in c]) > np.mean([i["temperature"] for i in a])


def test_availability_masking():
    env = short_env(days=0.5)
    env.set_availability([1, 1, 1, 1, 1, 1, 0, 1, 1])
    obs, _ = env.reset(seed=0)
    assert obs[OBS_NAMES.index("avail_heater")] == -1.0
    _, _, _, _, info = env.step(np.ones(9))
    assert info["act_heater"] == 0 and info["energy_heater_kWh"] == 0.0


def test_lamp_compensation_prevents_self_blinding():
    """At night in the lamp window, lamp-compensated rules keep the lamp on instead of toggling it."""
    env = short_env(days=1.0)
    infos, _ = rollout(env, RuleBased(), options={"year": 2020, "start_doy": 30})
    window = [i["act_light"] for i in infos if 19.0 <= i["hour"] < 21.0]
    assert len(window) >= 6 and all(window)


def test_quality_cues_come_from_noisy_readings():
    env = short_env(days=4.0)
    obs, _ = env.reset(seed=0, options={"year": 2020, "start_doy": 150})
    for _ in range(96 * 3):
        obs, *_ = env.step(np.array([0, 0, 0, 0, 0, 1, 0, 0, 0]))
    log = env.rig_log
    assert obs[OBS_NAMES.index("dli_24h")] == pytest.approx(min((log.dli_mol - 25) / 25, 1.0), abs=1e-5)
    assert log.degree_hours != env.quality.degree_hours          # computed from noisy temperature readings
    assert abs(log.degree_hours - env.quality.degree_hours) < 0.1 * env.quality.degree_hours + 5.0


def test_splits_keep_episodes_inside_their_years():
    env = short_env(days=35.0, split="val")
    rec = env.weather_record
    starts = env.valid_starts()
    assert len(starts) > 300
    assert set(rec.year[starts]) == set(SPLITS["val"]) and set(rec.year[starts + env.n_hours]) == set(SPLITS["val"])
    env = short_env(days=35.0, split="train")
    starts = env.valid_starts()
    assert set(rec.year[starts + env.n_hours]) <= set(SPLITS["train"])


def test_lost_crop_is_worth_nothing_and_costs_the_penalty():
    env = short_env(days=0.5)
    env.reset(seed=0)
    env.x[dyn.HEALTH] = 0.05
    _, r, te, _, info = env.step(np.zeros(9))
    assert te and info["crop_dead"]
    assert info["totals"]["marketable_g"] == 0.0 and info["totals"]["quality"] == 0.0
    assert r == pytest.approx(objectives.scalarise(info["objectives"], env.weights) - objectives.CROP_LOSS_PENALTY)


def test_weights_validated():
    env = short_env()
    with pytest.raises(ValueError):
        env.set_weights([-1, 1, 1, 1])
    env.set_weights([2, 0, 0, 0])
    assert env.weights.tolist() == [1.0, 0.0, 0.0, 0.0]


def test_rules_beat_do_nothing():
    rules, _ = rollout(short_env(days=10.0), RuleBased(), options={"year": 2020, "start_doy": 140})
    nothing, _ = rollout(short_env(days=10.0), DoNothing(), options={"year": 2020, "start_doy": 140})
    assert rules[-1]["fresh_weight_g_per_plant"] > nothing[-1]["fresh_weight_g_per_plant"]


def test_config_hash_tracks_parameters():
    a, b = EnvConfig(), EnvConfig()
    assert config_hash(a) == config_hash(b)
    b.greenhouse.transmissivity = 0.6
    assert config_hash(a) != config_hash(b)
