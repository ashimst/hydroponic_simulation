"""Simulator checks: bounds, determinism, mass balance, pulses, objectives."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", message=".*SYNTHETIC.*")

from controllers import DoNothing, RuleBased  # noqa: E402
from hydroponics_env import EnvConfig, HydroponicsEnv  # noqa: E402
from hydroponics_env import dynamics as dyn  # noqa: E402
from hydroponics_env import objectives  # noqa: E402
from hydroponics_env.config import SimConfig  # noqa: E402


def short_env(days=2.0, seed=0, **kw):
    return HydroponicsEnv(EnvConfig(sim=SimConfig(cycle_days=days)), seed=seed, **kw)


def rollout(env, ctrl, seed=0, options=None):
    obs, _ = env.reset(seed=seed, options=options)
    infos, n = [], 0
    while True:
        obs, r, te, tr, info = env.step(ctrl.act(obs, n))
        assert np.all(np.isfinite(obs)) and np.all(np.abs(obs) <= 1.0)
        assert np.isfinite(r)
        infos.append(info)
        n += 1
        if te or tr:
            return infos, te


def test_exact_episode_length():
    env = short_env(days=1.0)
    infos, dead = rollout(env, RuleBased())
    assert not dead and len(infos) == 96


def test_determinism():
    a, _ = rollout(short_env(seed=3), RuleBased(), seed=3)
    b, _ = rollout(short_env(seed=3), RuleBased(), seed=3)
    assert [i["reward_total"] for i in a] == [i["reward_total"] for i in b]


def test_water_mass_balance():
    env = short_env(days=1.0)
    env.reset(seed=0)
    v0 = env.x[dyn.VOL]
    added = transpired = 0.0
    for _ in range(96):
        _, _, _, _, info = env.step(np.array([0, 0, 0, 0, 0, 0, 0, 1, 0]))
        added += info["water_L"]
        transpired += info["transpiration_L_h"] * 0.25
    assert env.x[dyn.VOL] == pytest.approx(v0 + added - transpired, abs=0.5)


def test_acid_pulse_lowers_ph():
    env = short_env()
    env.reset(seed=0)
    ph0 = env.x[dyn.PH]
    env.step(np.array([0, 1, 0, 0, 0, 0, 0, 0, 0]))
    assert env.x[dyn.PH] < ph0 - 0.03


def test_objective_increments_sum_to_cycle_totals():
    env = short_env(days=2.0)
    infos, _ = rollout(env, RuleBased())
    total = np.sum([i["objectives"] for i in infos], axis=0)
    t = infos[-1]["totals"]
    m0 = infos[0]["totals"]["marketable_g"] - infos[0]["objectives"][0]   # marketable weight at transplant
    q0 = infos[0]["totals"]["quality"] - infos[0]["objectives"][1]
    assert total[0] == pytest.approx(t["marketable_g"] - m0)
    assert total[1] == pytest.approx(t["quality"] - q0)
    assert -total[2] == pytest.approx(t["energy_kwh"])
    assert -total[3] == pytest.approx(t["resource_units"])
    assert sum(i["reward_total"] for i in infos) == pytest.approx(objectives.scalarise(total, env.weights))


def test_lost_crop_is_worth_nothing():
    env = short_env(days=10.0)
    env.reset(seed=0)
    while True:
        env.x[dyn.HEALTH] = min(env.x[dyn.HEALTH], 0.05)   # force a crop loss
        _, _, te, tr, info = env.step(np.zeros(9))
        if te or tr:
            break
    assert te and info["crop_dead"]
    assert info["totals"]["marketable_g"] == 0.0 and info["totals"]["quality"] == 0.0


def test_weights_validated_and_change_reward():
    env = short_env()
    with pytest.raises(ValueError):
        env.set_weights([-1, 1, 1, 1])
    env.set_weights([2, 0, 0, 0])
    assert env.weights.tolist() == [1.0, 0.0, 0.0, 0.0]


def test_rules_beat_do_nothing_in_summer():
    env = short_env(days=10.0)
    rules, _ = rollout(env, RuleBased(), options={"start_doy": 140})
    nothing, _ = rollout(short_env(days=10.0), DoNothing(), options={"start_doy": 140})
    assert rules[-1]["fresh_weight_g_per_plant"] > nothing[-1]["fresh_weight_g_per_plant"]


def test_year_restricted_starts():
    env = short_env()
    years = env.weather_record.years
    if len(years) < 2:
        pytest.skip("weather record has a single year")
    env = short_env(years=years[:1])
    for s in range(5):
        env.reset(seed=s)
        assert env.weather.start_year == years[0]
    env.reset(seed=0, options={"start_doy": 100, "year": years[-1]})
    assert env.weather.start_year == years[-1] and env.weather.start_doy == 100


def test_quality_cues_are_observed():
    """Camera tipburn index, 24 h light integral and heat dose track the hidden quality state."""
    from hydroponics_env import OBS_NAMES
    env = HydroponicsEnv(seed=0)
    env.reset(seed=0, options={"start_doy": 150})
    lamp = np.zeros(9, dtype=int)
    lamp[5] = 1
    for _ in range(96 * 4):
        obs, *_ = env.step(lamp)
    q = env.quality
    assert obs[OBS_NAMES.index("heat_dose")] == pytest.approx(2 * q.bolting - 1, abs=1e-5)
    assert obs[OBS_NAMES.index("dli_24h")] == pytest.approx(min((q.dli_mol - 25) / 25, 1.0), abs=1e-5)
    assert abs(env.camera.readings["tipburn_index"] - q.tipburn) < 0.05


def test_evaporative_cooler_cools_dry_air_and_uses_water():
    """Pad cooler: supply air near the wet bulb in dry heat, adds vapour, costs energy and water."""
    from hydroponics_env import climate
    from hydroponics_env.config import ActuatorConfig
    act = ActuatorConfig()
    Q, T_sup, chi_sup = climate.cooler_supply(act, 1.0, 32.0, 30.0)
    assert Q > 0 and 22.0 < T_sup < 26.0                     # wet bulb of 32 C / 30 % is ~19.6 C
    assert chi_sup > climate.vapour_density(32.0, 30.0)
    assert climate.cooler_supply(act, 1.0, 32.0, 90.0)[1] > 30.0   # humid air barely cools

    midday = {}
    for cooler in (0, 1):
        env = HydroponicsEnv(seed=0)
        env.reset(seed=0, options={"start_doy": 110})
        a = np.zeros(9, dtype=int)
        a[3] = a[4] = 1                                        # fans on in both runs
        a[8] = cooler
        temps, water = [], 0.0
        for _ in range(96):
            _, _, _, _, info = env.step(a)
            water += info["cooler_water_L"]
            if 10 <= info["hour"] < 15:
                temps.append(info["temperature"])
            assert 0 < info["humidity"] <= 100
        midday[cooler] = np.mean(temps)
        assert (water > 5.0) == bool(cooler) and (info["energy_cooler_kWh"] > 0) == bool(cooler)
    assert midday[1] < midday[0] - 2.0


def test_crop_loss_costs_the_fixed_penalty():
    env = short_env(days=0.5)
    env.reset(seed=0)
    env.x[dyn.HEALTH] = 0.05
    _, r, te, _, info = env.step(np.zeros(9))
    assert te and r == pytest.approx(objectives.scalarise(info["objectives"], env.weights) - objectives.CROP_LOSS_PENALTY)
