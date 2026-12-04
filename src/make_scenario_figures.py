"""
Spatial snapshot figure of the four main scenarios (PyCX colour scheme).

Every panel is produced by ``fitness.run_seed`` -> ``interventions.run_reactive``
with ``record=True``: the SAME code that scores the policies, so the figure
cannot drift from the model. beta comes from results/calibration.json and the
evolved policy from results/ebola_ea_results_realistic_<nb>.json.

All four panels use the same outbreak seed (same index cases, same disease
random numbers). The snapshot day is the day of peak infectious count in the
no-intervention run; a run that ended earlier shows its final grid.

Writes figures/ea_pycx_scenarios_<nb>.png (2x2) and one PNG per scenario.

Usage (from src/):  python make_scenario_figures.py [--seed 2001]
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import config as cfg
import interventions as iv
from evolve_ebola import decode_genome
from fitness import run_seed
from panels import draw_grid_panel, STATE_COLOURS, STATE_ORDER, STATE_LABELS

TITLES = {"none": "No intervention",
          "random": "Random vaccination",
          "ring": "Ring vaccination (reactive)",
          "combined-evolved": "Combined (evolved policy)"}
ORDER = ["none", "random", "ring", "combined-evolved"]


def legend_handles():
    return [Line2D([0], [0], marker="s", color="none",
                   markerfacecolor=STATE_COLOURS[s], markersize=9,
                   label=STATE_LABELS[s]) for s in STATE_ORDER]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--neighbourhood", default="moore",
                   choices=["moore", "von_neumann"])
    p.add_argument("--seed", type=int, default=2001)
    args = p.parse_args()
    nb = args.neighbourhood
    beta = cfg.beta_for(nb)
    budget = iv.budget_cells(cfg.SIZE, cfg.PRIMARY_FRACTION)

    with open(os.path.join(cfg.RESULTS_DIR,
                           f"ebola_ea_results_realistic_{nb}.json")) as fh:
        genome = json.load(fh)["ga"]["genome"]
    evolved, _ = decode_genome(genome, cfg.SIZE, budget)

    policies = {name: iv.scenario_policy(
        name, cfg.SIZE, budget, radius=cfg.RING_RADIUS,
        response_intensity=cfg.RING_RESPONSE_INTENSITY)
        for name in ("none", "random", "ring")}
    policies["combined-evolved"] = evolved

    runs = {name: run_seed(pol, args.seed, size=cfg.SIZE, beta=beta,
                           neighbourhood=nb, max_steps=cfg.MAX_STEPS,
                           record=True)
            for name, pol in policies.items()}
    peak_day = int(np.argmax(runs["none"]["history"]["I"]))
    for name, out in runs.items():
        print(f"{name:16s} deaths {out['total_deaths']:4d} "
              f"duration {out['steps']:4d}")
    print(f"snapshot day {peak_day} (peak I of 'none', seed {args.seed})")

    def frame(name):
        frames = runs[name]["frames"]
        idx = min(peak_day, len(frames) - 1)
        return frames[idx], idx

    for name in ORDER:
        grid, idx = frame(name)
        fig, ax = plt.subplots(figsize=(4.4, 4.6))
        draw_grid_panel(ax, grid, idx)
        ax.set_title(f"{TITLES[name]}\n(day {idx}, {nb}, beta={beta})",
                     fontsize=10)
        fig.legend(handles=legend_handles(), fontsize=6, loc="lower center",
                   ncol=4, frameon=False)
        fig.tight_layout(rect=[0, 0.08, 1, 1])
        fig.savefig(os.path.join(cfg.FIG_DIR, f"ea_pycx_{name}_{nb}.png"),
                    dpi=130)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 8.8))
    for ax, name in zip(axes.ravel(), ORDER):
        grid, idx = frame(name)
        draw_grid_panel(ax, grid, idx)
        ax.set_title(f"{TITLES[name]} (day {idx})", fontsize=11)
    fig.suptitle(f"Scenarios at the no-intervention peak (day {peak_day})\n"
                 f"10% budget ({budget} cells), {nb}, beta={beta}, "
                 f"seed {args.seed}", fontsize=12)
    fig.legend(handles=legend_handles(), fontsize=8, loc="lower center",
               ncol=7, frameon=False)
    fig.tight_layout(rect=[0, 0.05, 1, 0.92])
    fig.subplots_adjust(hspace=0.28)
    path = os.path.join(cfg.FIG_DIR, f"ea_pycx_scenarios_{nb}.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
