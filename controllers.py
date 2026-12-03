"""Non-learning on/off controllers for HydroponicsEnv.

``RuleBased`` sees only the observation, as the rig's firmware would; its
setpoints are parameters so a search over them gives a *tuned* rules baseline.
``Privileged`` applies the same rules to the noise-free true state.
``DoNothing`` keeps every actuator off.

Every classical controller is told two facts about its rig (controller
parameters, as a technician would configure them): the reservoir capacity and
the lamp's PAR contribution at the light sensor. With the latter it subtracts
its own lamp from the LDR reading (lamp compensation), so it never mistakes
its lamp for daylight. The outdoor T/RH sensor lets it vent or pad-cool only
when outdoor air can actually help.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from hydroponics_env import climate
from hydroponics_env.sensors import N_ACT, decode_observation, lamp_compensated_par

NOMINAL_LAMP_PAR = 91.2          # W/m2 at the LDR from the nominal rig lamp (EnvConfig default)


@dataclass(frozen=True)
class RuleSetpoints:
    heater_on_C: float = 16.0             # heater on below, off 2 C higher
    cooling_on_C: float = 26.0            # both fans on above, off 2 C lower
    evap_cool_on_C: float = 29.0          # evaporative cooler on above, off 2 C lower ...
    evap_cool_max_rh: float = 80.0        # ... and only while the air is dry enough to evaporate into
    dehumidify_on_rh: float = 85.0        # both fans on above, off 10 %RH lower
    light_start_h: float = 5.0            # lamp allowed in [start, end) when it's dark
    light_end_h: float = 21.0
    supplement_below_par: float = 60.0    # W/m2 sunlight PAR (lamp-compensated LDR) below which the lamp tops up
    ec_low: float = 1.3                   # dose nutrients below
    ph_low: float = 5.6                   # dose pH up below
    ph_high: float = 6.2                  # dose pH down above
    refill_fraction: float = 0.75         # top up below this share of capacity

    def as_dict(self):
        return asdict(self)


class _Hysteresis:
    def __init__(self, on_at, off_at):
        self.on_at, self.off_at, self.state = on_at, off_at, False
        self.rising = off_at > on_at      # heater: on at 16, off at 18

    def __call__(self, value):
        if self.rising:
            self.state = value < self.on_at or (self.state and value < self.off_at)
        else:
            self.state = value > self.on_at or (self.state and value > self.off_at)
        return self.state


class Controller:
    def reset(self):
        pass

    def act(self, obs, step):
        raise NotImplementedError


def outdoor_cooler(s: dict, margin: float = 1.0) -> bool:
    return s["outdoor_temperature"] < s["temperature"] - margin


def outdoor_drier(s: dict) -> bool:
    return (climate.vapour_density(s["outdoor_temperature"], s["outdoor_humidity"])
            < climate.vapour_density(s["temperature"], s["humidity"]))


class RuleBased(Controller):
    def __init__(self, capacity_L: float = 60.0, setpoints: RuleSetpoints | None = None,
                 lamp_par_W_m2: float = NOMINAL_LAMP_PAR):
        self.capacity_L = capacity_L
        self.lamp_par = lamp_par_W_m2
        self.sp = setpoints or RuleSetpoints()
        self.reset()

    def reset(self):
        sp = self.sp
        self.heater = _Hysteresis(sp.heater_on_C, sp.heater_on_C + 2.0)
        self.cooling = _Hysteresis(sp.cooling_on_C, sp.cooling_on_C - 2.0)
        self.dehumidify = _Hysteresis(sp.dehumidify_on_rh, sp.dehumidify_on_rh - 10.0)
        self.evap = _Hysteresis(sp.evap_cool_on_C, sp.evap_cool_on_C - 2.0)

    def decide(self, s: dict) -> np.ndarray:
        sp = self.sp
        heater = self.heater(s["temperature"])
        cool_vent = self.cooling(s["temperature"]) and outdoor_cooler(s)
        dehum = self.dehumidify(s["humidity"]) and s["temperature"] > 14.0 and not heater and outdoor_drier(s)
        fans = cool_vent or dehum
        sun = lamp_compensated_par(s, self.lamp_par)
        light = sp.light_start_h <= s["hour"] < sp.light_end_h and sun < sp.supplement_below_par
        # the pad cools outdoor air: useful only when outdoor air is dry enough
        cooler = self.evap(s["temperature"]) and s["outdoor_humidity"] < sp.evap_cool_max_rh and not heater
        return np.array([
            s["pH"] < sp.ph_low, s["pH"] > sp.ph_high, s["EC"] < sp.ec_low,
            fans, fans, light, heater,
            s["volume"] < sp.refill_fraction * self.capacity_L,
            cooler,
        ], dtype=np.int8)

    def act(self, obs, step):
        return self.decide(decode_observation(obs, self.capacity_L))


class Privileged(RuleBased):
    """Same rules on the true state (sensor-noise ceiling for the rules)."""

    def __init__(self, env, **kw):
        self.env = env
        kw.setdefault("lamp_par_W_m2", 0.0)        # the true state's ldr is already sunlight + lamp
        super().__init__(**kw)

    def act(self, obs, step):
        e = self.env.unwrapped
        s = dict(e.state)
        s["ldr"] = s["ldr"] - e.diag["lamp_par"]           # exact compensation
        return self.decide(s)


class DoNothing(Controller):
    def act(self, obs, step):
        return np.zeros(N_ACT, dtype=np.int8)


# ---- PID (time-proportioning) -------------------------------------------------------------
@dataclass(frozen=True)
class PIDGains:
    """Setpoints and gains of the PID baseline. Gains: Kp in duty per unit error, Ti/Td in hours.

    Loops (all actuators are on/off; each loop's duty u in [0, 1] becomes on/off steps by
    sigma-delta modulation, i.e. time-proportioning over consecutive 15-min steps):
      heat  : heater         <- PID on T_heat - T            (derivative on measurement)
      vent  : inlet+exhaust  <- PI on T - T_vent, max with P on RH - rh_max (split range)
      evap  : cooler         <- PI on T - T_evap, only while RH < evap_max_rh
      ec    : EC-up pulses   <- PI on ec_sp - EC             (integrating process)
      ph    : pH up / down   <- PI on pH - ph_sp outside a deadband
      level : water top-up   <- P on level_sp - volume fraction
      dli   : grow light     <- PI on dli_sp - DLI(24 h), inside the lamp window, when dim
    """
    T_heat: float = 16.0
    T_vent: float = 25.0
    T_evap: float = 28.0
    rh_max: float = 85.0
    evap_max_rh: float = 80.0
    ec_sp: float = 1.5
    ph_sp: float = 5.9
    ph_band: float = 0.15
    level_sp: float = 0.8
    dli_sp: float = 14.0
    light_start_h: float = 5.0
    light_end_h: float = 21.0
    dim_par: float = 60.0
    heat_kp: float = 0.5
    heat_ti: float = 1.0
    heat_td: float = 0.0
    vent_kp: float = 0.3
    vent_ti: float = 1.0
    rh_kp: float = 0.05
    evap_kp: float = 0.3
    evap_ti: float = 1.0
    ec_kp: float = 2.0
    ec_ti: float = 6.0
    ph_kp: float = 2.0
    ph_ti: float = 6.0
    level_kp: float = 5.0
    dli_kp: float = 0.1
    dli_ti: float = 12.0

    def as_dict(self):
        return asdict(self)


class _PI:
    """Positional PI(D) with conditional-integration anti-windup; output clamped to [0, 1]."""

    def __init__(self, kp, ti_h, td_h=0.0, dt_h=0.25):
        self.kp, self.ti, self.td, self.dt = kp, ti_h, td_h, dt_h
        self.reset()

    def reset(self):
        self.i, self.prev_y = 0.0, None

    def __call__(self, e, y=None):
        d = 0.0
        if self.td > 0 and y is not None and self.prev_y is not None:
            d = -self.td * (y - self.prev_y) / self.dt          # derivative on measurement (no kick)
        self.prev_y = y
        u = self.kp * (e + self.i + d)
        if self.ti > 0 and (0.0 < u < 1.0 or (u >= 1.0 and e < 0) or (u <= 0.0 and e > 0)):
            self.i += e * self.dt / self.ti            # conditional integration (anti-windup)
        return min(max(self.kp * (e + self.i + d), 0.0), 1.0)


class _SigmaDelta:
    """Turns a duty u in [0, 1] into on/off steps whose running mean tracks u."""

    def __init__(self):
        self.acc = 0.0

    def __call__(self, u):
        self.acc += u
        if self.acc >= 0.5:
            self.acc -= 1.0
            return 1
        return 0


class PIDController(Controller):
    def __init__(self, gains: PIDGains | None = None, capacity_L: float = 60.0, dt_h: float = 0.25,
                 lamp_par_W_m2: float = NOMINAL_LAMP_PAR):
        self.g, self.capacity_L, self.dt, self.lamp_par = gains or PIDGains(), capacity_L, dt_h, lamp_par_W_m2
        self.reset()

    def reset(self):
        g, dt = self.g, self.dt
        self.heat = _PI(g.heat_kp, g.heat_ti, g.heat_td, dt)
        self.vent = _PI(g.vent_kp, g.vent_ti, 0.0, dt)
        self.evap = _PI(g.evap_kp, g.evap_ti, 0.0, dt)
        self.ec = _PI(g.ec_kp, g.ec_ti, 0.0, dt)
        self.ph_up = _PI(g.ph_kp, g.ph_ti, 0.0, dt)
        self.ph_down = _PI(g.ph_kp, g.ph_ti, 0.0, dt)
        self.dli = _PI(g.dli_kp, g.dli_ti, 0.0, dt)
        self.mod = {k: _SigmaDelta() for k in ("heat", "vent", "evap", "ec", "ph_up", "ph_down", "level", "light")}
        self.last = {}

    def duties(self, s: dict) -> dict:
        g = self.g
        T, rh = s["temperature"], s["humidity"]
        u = {"heat": self.heat(g.T_heat - T, T)}
        vent_T = self.vent(T - g.T_vent) if outdoor_cooler(s) else 0.0
        if not outdoor_cooler(s):
            self.vent.i = 0.0
        vent_rh = (min(max(g.rh_kp * (rh - g.rh_max), 0.0), 1.0)
                   if (T > 14.0 and u["heat"] < 0.05 and outdoor_drier(s)) else 0.0)
        u["vent"] = max(vent_T, vent_rh)
        u["evap"] = (self.evap(T - g.T_evap) if (s["outdoor_humidity"] < g.evap_max_rh and T > 18.0
                                                 and u["heat"] < 0.05) else 0.0)
        u["ec"] = self.ec(g.ec_sp - s["EC"])
        e_ph = s["pH"] - g.ph_sp
        u["ph_down"] = self.ph_down(e_ph - g.ph_band) if e_ph > g.ph_band else 0.0
        u["ph_up"] = self.ph_up(-e_ph - g.ph_band) if e_ph < -g.ph_band else 0.0
        if e_ph <= g.ph_band:
            self.ph_down.i = 0.0
        if e_ph >= -g.ph_band:
            self.ph_up.i = 0.0
        u["level"] = min(max(g.level_kp * (g.level_sp - s["volume"] / self.capacity_L), 0.0), 1.0)
        window = g.light_start_h <= s["hour"] < g.light_end_h and lamp_compensated_par(s, self.lamp_par) < g.dim_par
        dli_u = self.dli(g.dli_sp - s.get("dli_24h", g.dli_sp))
        u["light"] = dli_u if window else 0.0
        self.last = u
        return u

    def decide(self, s: dict) -> np.ndarray:
        u = self.duties(s)
        on = {k: self.mod[k](v) for k, v in u.items()}
        return np.array([on["ph_up"], on["ph_down"], on["ec"], on["vent"], on["vent"], on["light"], on["heat"],
                         on["level"], on["evap"]], dtype=np.int8)

    def act(self, obs, step):
        return self.decide(decode_observation(obs, self.capacity_L))
