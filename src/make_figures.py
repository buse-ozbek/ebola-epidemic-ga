"""
Make SHAREABLE three-panel figures and animations (no GUI needed).

This is the script to use when you want to SHOW the scenarios to your
groupmates: it writes image/GIF files into figures/ that anyone can open.

Run from the project root:
    ./.venv/bin/python src/make_figures.py                 # all default scenarios
    ./.venv/bin/python src/make_figures.py --scenario random --budget 0.15

For each scenario it writes:
    figures/ebola_<scenario>_<nbhd>.gif   -- the 3 panels, animated over time
    figures/ebola_<scenario>_<nbhd>.png   -- the final-state 3 panels (one image)

Scenarios available now:
    none    -- no intervention
    random  -- random vaccination of --budget fraction of cells (90% efficacy)
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

import config as cfg
import interventions as iv
from fitness import run_seed
from panels import draw_grid_panel, draw_curve_panel, draw_stack_panel

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def run_scenario(scenario, *, size, beta, neighbourhood, budget, seed):
    """Run one outbreak with the SAME code path the experiments use.

    Index cases, random-vaccination draws (90% efficacy) and disease draws all
    come from ``fitness.run_seed``'s seed streams, so seed 2000 here is
    scenario seed 0 of the experiments.
    """
    policy = iv.scenario_policy(scenario, size, iv.budget_cells(size, budget),
                                radius=cfg.RING_RADIUS,
                                response_intensity=cfg.RING_RESPONSE_INTENSITY)
    return run_seed(policy, seed, size=size, beta=beta,
                    neighbourhood=neighbourhood, max_steps=cfg.MAX_STEPS,
                    record=True)


def history_up_to(full_history, day):
    """Slice the history dict up to (and including) the given day index."""
    return {k: v[:day + 1] for k, v in full_history.items()}


def make_gif(scenario, out, *, size, neighbourhood, label):
    frames = out["frames"]
    history = out["history"]
    total = size * size

    fig = plt.figure(figsize=(14, 4.6))
    ax1 = fig.add_subplot(1, 3, 1)
    ax2 = fig.add_subplot(1, 3, 2)
    ax3 = fig.add_subplot(1, 3, 3)

    # animate at most ~80 frames to keep the GIF small
    n = len(frames)
    stride = max(1, n // 80)
    frame_days = list(range(0, n, stride))
    if frame_days[-1] != n - 1:
        frame_days.append(n - 1)

    def draw(day):
        draw_grid_panel(ax1, frames[day], day)
        draw_curve_panel(ax2, history_up_to(history, day), day)
        draw_stack_panel(ax3, history_up_to(history, day), total)
        fig.suptitle(label, fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.96])

    anim = animation.FuncAnimation(
        fig, draw, frames=frame_days, interval=120, repeat=False
    )
    path = os.path.join(FIG_DIR, f"ebola_{scenario}_{neighbourhood}.gif")
    anim.save(path, writer="pillow", fps=8)
    plt.close(fig)
    print(f"saved {path}")


def make_final_png(scenario, out, *, size, neighbourhood, label):
    total = size * size
    fig = plt.figure(figsize=(14, 4.6))
    ax1 = fig.add_subplot(1, 3, 1)
    ax2 = fig.add_subplot(1, 3, 2)
    ax3 = fig.add_subplot(1, 3, 3)
    draw_grid_panel(ax1, out["frames"][-1], out["steps"])
    draw_curve_panel(ax2, out["history"], out["steps"])
    draw_stack_panel(ax3, out["history"], total)
    fig.suptitle(label, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    path = os.path.join(FIG_DIR, f"ebola_{scenario}_{neighbourhood}.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"saved {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", choices=["none", "random", "all"],
                   default="all")
    p.add_argument("--neighbourhood", choices=["moore", "von_neumann"],
                   default="moore")
    p.add_argument("--beta", type=float, default=None,
                   help="default: calibrated beta from results/calibration.json")
    p.add_argument("--budget", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--size", type=int, default=50)
    p.add_argument("--no-gif", action="store_true", help="only save PNGs")
    args = p.parse_args()
    if args.beta is None:
        args.beta = cfg.beta_for(args.neighbourhood)

    scenarios = (["none", "random"] if args.scenario == "all"
                 else [args.scenario])

    for scenario in scenarios:
        label = {
            "none": f"Ebola, no intervention  (R0~1.8, {args.neighbourhood})",
            "random": (f"Ebola, random vaccination {int(args.budget*100)}%  "
                       f"(R0~1.8, {args.neighbourhood})"),
        }[scenario]
        print(f"\n=== scenario: {scenario} ===")
        out = run_scenario(scenario, size=args.size, beta=args.beta,
                           neighbourhood=args.neighbourhood,
                           budget=args.budget, seed=args.seed)
        print(f"  total infected {out['total_infected']}, "
              f"deaths {out['total_deaths']}, "
              f"peak I {out['peak_infectious']}, "
              f"duration {out['steps']} days")
        make_final_png(scenario, out, size=args.size,
                       neighbourhood=args.neighbourhood, label=label)
        if not args.no_gif:
            make_gif(scenario, out, size=args.size,
                     neighbourhood=args.neighbourhood, label=label)


if __name__ == "__main__":
    main()
