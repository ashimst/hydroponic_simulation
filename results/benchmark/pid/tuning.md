# PID baseline: identification and tuning

Tuned on 12 transplant dates of training year 2023 (the held-out year is never used). All actuators are on/off, so each loop's duty u in [0, 1] is turned into on/off steps by sigma-delta (time-proportioning) modulation over 15-min steps.

## 1. Open-loop identification (step tests in the simulator, stepped minus unstepped run)

| Loop | Actuator | Measured | Model | K or k' | tau (h) | theta (h) |
|---|---|---|---|---|---|---|
| heat | heater | temperature | FOPDT | 12 | 0.67 | 0.00 |
| vent | inlet_fan+exhaust_fan | temperature | FOPDT | -6.19 | 0.26 | 0.05 |
| evap | cooler | temperature | FOPDT | -13.5 | 0.16 | 0.05 |
| ec | ec_up | EC | integrating | 0.321 /h | – | 0.00 |
| ph | ph_down | pH | integrating | -0.25 /h | – | 0.00 |
| level | water_up | volume_L | integrating | 5.72 /h | – | 0.00 |
| dli | light | dli_mol | integrating | 1.36 /h | – | 0.25 |

## 2. SIMC tuning (Skogestad 2003)

FOPDT: Kc = tau / (K (tau_c + theta)), Ti = min(tau, 4 (tau_c + theta)). Integrating: Kc = 1 / (k' (tau_c + theta)), Ti = 4 (tau_c + theta). theta_eff adds half a step for sampling and half a step for time-proportioning. tau_c = theta_eff for thermal loops, 1 h for pH and EC, 0.5 h for level, 3 h for the light integral.

| Loop | theta_eff (h) | tau_c (h) | Kc | Ti (h) |
|---|---|---|---|---|
| heat | 0.25 | 0.25 | 0.111 | 0.67 |
| vent | 0.30 | 0.30 | 0.069 | 0.26 |
| evap | 0.30 | 0.30 | 0.0201 | 0.16 |
| ec | 0.25 | 1.00 | 2.49 | 5.00 |
| ph | 0.25 | 1.00 | 3.2 | 5.00 |
| level | 0.25 | 0.50 | 14 | 3.00 |
| dli | 0.50 | 3.00 | 0.211 | 14.00 |

## 3. Refinement (CMA-ES on the w* score, crop loss as a hard constraint)

Training-year w* score: hand-set defaults 1.428 -> SIMC 1.393 -> CMA-ES 1.745.

| Parameter | Default | SIMC | Tuned |
|---|---|---|---|
| T_heat | 16 | 16 | 12 |
| T_vent | 25 | 25 | 22.7 |
| T_evap | 28 | 28 | 23 |
| rh_max | 85 | 85 | 93.8 |
| evap_max_rh | 80 | 80 | 80 |
| ec_sp | 1.5 | 1.5 | 1 |
| ph_sp | 5.9 | 5.9 | 6.3 |
| ph_band | 0.15 | 0.15 | 0.4 |
| level_sp | 0.8 | 0.8 | 0.6 |
| dli_sp | 14 | 14 | 7.25 |
| light_start_h | 5 | 5 | 5 |
| light_end_h | 21 | 21 | 21 |
| dim_par | 60 | 60 | 60 |
| heat_kp | 0.5 | 0.111 | 0.0279 |
| heat_ti | 1 | 0.668 | 0.668 |
| heat_td | 0 | 0 | 0 |
| vent_kp | 0.3 | 0.069 | 0.276 |
| vent_ti | 1 | 0.257 | 0.257 |
| rh_kp | 0.05 | 0.05 | 0.2 |
| evap_kp | 0.3 | 0.0201 | 0.0804 |
| evap_ti | 1 | 0.163 | 0.163 |
| ec_kp | 2 | 2.49 | 0.681 |
| ec_ti | 6 | 5 | 5 |
| ph_kp | 2 | 3.2 | 0.843 |
| ph_ti | 6 | 5 | 5 |
| level_kp | 5 | 14 | 14 |
| dli_kp | 0.1 | 0.211 | 0.0527 |
| dli_ti | 12 | 14 | 14 |
