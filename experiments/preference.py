"""The preferences that trace the Pareto front.

Each preference w over (yield, quality, electricity, consumables) gets its own
fixed-weight training run (arms ``front_00`` .. ``front_14``). A single
preference-conditioned policy was tried first and collapsed to one behaviour
for every w, while fixed-weight runs at the corners behaved very differently,
so the front is traced with one run per preference.

Quality is the user's highest priority, so the set is denser near quality.
"""
from __future__ import annotations

import numpy as np

from hydroponics_env.objectives import N_OBJ, validate_weights

def _eval_preferences():
    prefs = []
    for i in range(N_OBJ):                           # each objective emphasised
        w = np.full(N_OBJ, 0.15)
        w[i] = 0.55
        prefs.append(w)
    prefs.append(np.full(N_OBJ, 0.25))              # balanced
    for i in range(N_OBJ):                           # every pair emphasised
        for j in range(i + 1, N_OBJ):
            w = np.full(N_OBJ, 0.1)
            w[[i, j]] = 0.4
            prefs.append(w)
    prefs += [np.array(w) for w in ((0.1, 0.7, 0.1, 0.1), (0.3, 0.4, 0.15, 0.15),   # quality-heavy
                                    (0.2, 0.5, 0.2, 0.1), (0.2, 0.5, 0.1, 0.2))]
    return [validate_weights(w) for w in prefs]


EVAL_PREFERENCES = _eval_preferences()               # 15 points
SMOKE_FRONT = (1, 4, 11)                             # quality-emphasised, balanced, quality-heavy
