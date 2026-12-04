"""
Live, interactive three-panel Ebola visualization using the PyCX GUI.

Run it from the project root:
    ./.venv/bin/python src/run_pycx.py

A small control window opens (Run / Step Once / Reset) plus a figure window
with the three panels. Press Run to watch the Ebola outbreak spread day by day.

Optional scenario flags (choose what to watch):
    --scenario none        no intervention (default)
    --scenario random      random vaccination of --budget fraction of cells
                           (90% efficacy, same as the paper's baseline)
    --neighbourhood moore  or von_neumann
    --budget 0.10          vaccination budget (fraction of cells)
    --beta B               default: calibrated beta (results/calibration.json)

This is for exploring interactively. To SAVE shareable images/GIFs for your
groupmates, use src/make_figures.py instead.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

# make the PyCX framework (at the project root) importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pycxsimulator

from ebola_ca import EbolaCA, I
import interventions as iv
from calibrate import load_beta
from fitness import seed_streams, draw_initial_sites
from panels import draw_grid_panel, draw_curve_panel, draw_stack_panel


# ---- scenario configuration (set from the command line in __main__) ----
CONFIG = {
    "size": 50,
    "beta": None,  # set from results/calibration.json in __main__
    "neighbourhood": "moore",
    "scenario": "none",
    "budget": 0.10,
    "seed": 2000,
}

TOTAL = CONFIG["size"] ** 2
ca = None
history = None


def initialize():
    """
    Ebola SEIRD+V outbreak. Green=Susceptible, orange=Exposed, red=Infectious,
    blue=Recovered, black=Dead(infectious), purple=Vaccinated, grey=Buried.
    Press Run to watch the outbreak spread.

    Uses the experiments' seed streams: index cases, random-vaccination draws
    (90% efficacy, as in the paper's baseline) and disease draws match
    fitness.run_seed for the same --seed.
    """
    global ca, history, TOTAL
    size = CONFIG["size"]
    TOTAL = size * size
    sites_rng, policy_rng, disease_rng = seed_streams(CONFIG["seed"])
    sites = draw_initial_sites(sites_rng, size)

    immune_mask = None
    if CONFIG["scenario"] == "random":
        immune_mask = iv.random_vaccination_mask(
            size, iv.budget_cells(size, CONFIG["budget"]),
            iv.VACCINE_EFFICACY, policy_rng)

    ca = EbolaCA(
        size=size, beta=CONFIG["beta"], neighbourhood=CONFIG["neighbourhood"],
        n_initial_infected=0, immune_mask=immune_mask, rng=disease_rng,
    )
    for r, c in sites:
        ca.grid[r, c] = I
    c = ca.counts()
    history = {k: [c[k]] for k in ("S", "E", "I", "R", "D", "V", "B")}


def observe():
    fig = plt.gcf()
    fig.clf()
    fig.set_size_inches(14, 4.6)
    ax1 = fig.add_subplot(1, 3, 1)
    ax2 = fig.add_subplot(1, 3, 2)
    ax3 = fig.add_subplot(1, 3, 3)
    draw_grid_panel(ax1, ca.grid, ca.step_count)
    draw_curve_panel(ax2, history, ca.step_count)
    draw_stack_panel(ax3, history, TOTAL)
    fig.tight_layout()


def update():
    """Advance the Ebola outbreak by one day and record the new counts."""
    if ca.is_over():
        return
    ca.step()
    c = ca.counts()
    for k in history:
        history[k].append(c[k])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", choices=["none", "random"], default="none")
    p.add_argument("--neighbourhood", choices=["moore", "von_neumann"],
                   default="moore")
    p.add_argument("--beta", type=float, default=None,
                   help="default: calibrated beta for the neighbourhood")
    p.add_argument("--budget", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=2000)
    args = p.parse_args()

    if args.beta is None:
        args.beta = load_beta(args.neighbourhood)
    CONFIG.update(scenario=args.scenario, neighbourhood=args.neighbourhood,
                  beta=args.beta, budget=args.budget, seed=args.seed)

    pycxsimulator.GUI(title="Ebola SEIRD+V outbreak").start(
        func=[initialize, observe, update]
    )
