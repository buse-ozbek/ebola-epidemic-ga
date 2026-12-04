"""
Shared experiment settings, so every script uses the same values.

``beta`` is NOT hard-coded: it is read from ``results/calibration.json``, which
``calibrate.py`` writes. Run ``calibrate.py`` first.
"""

from __future__ import annotations

import os

from calibrate import load_beta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "figures")

SIZE = 50
# Safety limit only. Outbreaks are run until no E, I or unsafe-D cell is left;
# every result file records how many runs (if any) reached this limit.
MAX_STEPS = 5000

BUDGET_FRACTIONS = [0.05, 0.10, 0.15]
PRIMARY_FRACTION = 0.10

# Three disjoint seed sets (seed j of a set uses base + j).
TRAIN_BASE, N_TRAIN = 1000, 12
SCENARIO_BASE, N_SCENARIO = 2000, 30
HOLDOUT_BASE, N_HOLDOUT = 9000, 30

# GA settings (Table 3 of the paper).
GA_POPULATION = 24
GA_GENERATIONS = 25

# Fixed ring policy used by the ring-only scenario (the GA tunes its own).
RING_RADIUS = 3
RING_RESPONSE_INTENSITY = 0.5


def beta_for(neighbourhood: str) -> float:
    return load_beta(neighbourhood)
