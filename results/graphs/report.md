# Graph sources: structural comparison

| Graph | Edges | Density | Mean actuator reach, L=2 (of 20 nodes) | Mean actuator reach, L=3 |
|---|---|---|---|---|
| mechanism | 41 | 0.108 | 9.9 | 14.7 |
| causal_sim | 34 | 0.089 | 9.4 | 15.1 |
| causal_data | 35 | 0.092 | 10.6 | 16.4 |
| complete | 380 | 1.000 | 20.0 | 20.0 |

| A vs B | SHD | Precision of A | Recall of B | Common |
|---|---|---|---|---|
| mechanism vs causal_sim | 21 | 0.66 | 0.79 | 27 |
| mechanism vs causal_data | 30 | 0.56 | 0.66 | 23 |
| causal_sim vs causal_data | 27 | 0.62 | 0.60 | 21 |

## Edges unique to each graph

- **mechanism** (10): a_cooler→co2, co2→plant, ec→plant, ph→plant, plant→co2, plant→ec, plant→humidity, reservoir→ec, reservoir→ph, reservoir→plant
- **causal_sim** (5): a_light→plant, humidity→air_temp, light→humidity, light→reservoir, plant→water_temp
- **causal_data** (10): a_ec_up→plant, a_heater→humidity, a_heater→light, a_inlet_fan→light, a_light→co2, a_ph_down→co2, a_ph_down→ec, a_ph_down→plant, a_ph_down→reservoir, reservoir→water_temp

## Slow mechanisms (expected in causal_sim at 24 h)

- plant→reservoir: mechanism yes, causal_sim yes, causal_data no
- plant→ph: mechanism yes, causal_sim yes, causal_data no
- plant→ec: mechanism yes, causal_sim no, causal_data no
- reservoir→ec: mechanism yes, causal_sim no, causal_data no

## causal_sim: threshold sweep (edge count, knowledge edges included)

| m \ q | 0.05 | 0.10 | 0.25 |
|---|---|---|---|
| 0.5 | 51 | 51 | 39 |
| 1.0 | 42 | 35 | 26 |
| 2.0 | 25 | 22 | 17 |

## PCMCI+ recovery of the causal_sim graph

| Logs | SHD | Precision | Recall |
|---|---|---|---|
| cycles1_dither0.0 | 29 | 0.63 | 0.35 |
| cycles2_dither0.0 | 32 | 0.54 | 0.44 |
| cycles4_dither0.0 | 36 | 0.47 | 0.44 |
| cycles1_dither0.02 | 28 | 0.62 | 0.47 |
| cycles2_dither0.02 | 31 | 0.54 | 0.59 |
| cycles4_dither0.02 | 31 | 0.54 | 0.56 |
| cycles1_dither0.05 | 27 | 0.63 | 0.50 |
| cycles2_dither0.05 | 31 | 0.55 | 0.53 |
| cycles4_dither0.05 | 30 | 0.57 | 0.50 |
