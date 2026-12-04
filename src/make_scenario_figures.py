"""
Make PyCX-style SPATIAL SNAPSHOT figures of the four intervention scenarios.

Visualization-only: the disease model (ebola_ca.py), the interventions
(interventions.py) and the GA are NOT touched. This script only READS their
APIs and draws grid snapshots with the shared PyCX-style colour scheme
(green=S, orange=E, red=I, blue=R, black=D, purple=V, grey=B via
panels.draw_grid_panel).

It writes, into figures/, one snapshot per scenario taken near the outbreak
PEAK so the spatial pattern of infection and intervention is visible, plus a
combined 2x2 figure for the report:

    figures/ea_pycx_none_moore.png
    figures/ea_pycx_random_moore.png
    figures/ea_pycx_ring_moore.png
    figures/ea_pycx_combined-evolved_moore.png
    figures/ea_pycx_scenarios_moore.png          (combined 2x2)

Calibrated disease setting: beta=0.0288, Moore neighbourhood, 10% budget
(250 cells on a 50x50 grid). A single fixed seed is used for all four panels so
the index cases land in the SAME place and the panels are directly comparable.
The snapshot day is the day of peak infectious count in the 'none' scenario and
is reused (and stated in every title) across scenarios.

Run from the project root:
    ./.venv/bin/python src/make_scenario_figures.py
"""

from __future__ import annotations

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")           # no GUI, image files only
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from ebola_ca import EbolaCA, S, I
import interventions as iv
from fitness import draw_initial_sites, _build_ca
from panels import (draw_grid_panel, STATE_COLOURS, STATE_ORDER,
                    STATE_LABELS)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# calibrated disease setting (see results/ebola_ea_results_realistic.json)
SIZE = 50
BETA = 0.0288
NEIGHBOURHOOD = "moore"
MAX_STEPS = 365
BUDGET_FRACTION = 0.10          # 10% budget -> 250 cells on 50x50
SEED = 2001                     # single fixed seed: comparable index location

# scenario-table ring policy (experiments.scenario_kwargs_fn defaults)
RING_WEIGHTS = [0, 1, 0]
RING_RADIUS = 3
RING_RESPONSE_INTENSITY = 0.5

# evolved best policy, verbatim from results/ebola_ea_results_realistic.json -> ga_best.decoded
EVOLVED_WEIGHTS = [0.558, 0.339, 0.102]
EVOLVED_RADIUS = 2
EVOLVED_RESPONSE_INTENSITY = 0.757

SCENARIO_TITLES = {
    "none": "No intervention",
    "random": "Random vaccination (250 cells)",
    "ring": "Ring vaccination (reactive)",
    "combined-evolved": "Combined (evolved policy)",
}


def run_nonreactive_frames(kwargs, sites, *, rng):
    """Run a pre-outbreak-policy CA (none / random) and RECORD grid frames.

    Reuses fitness._build_ca (known index-case placement) and EbolaCA.run with
    record=True so we get one grid snapshot per day. Returns the run-result dict
    (contains 'frames' and 'history').
    """
    ca = _build_ca(kwargs, sites, size=SIZE, beta=BETA,
                   neighbourhood=NEIGHBOURHOOD, rng=rng)
    return ca.run(max_steps=MAX_STEPS, record=True)


def run_reactive_frames(policy, sites, *, rng):
    """Run a ReactivePolicy exactly like interventions.run_reactive, but RECORD
    the grid each day so we can draw a spatial snapshot.

    This mirrors interventions.run_reactive step-for-step (the reactive ring is
    applied through the same model hooks; the disease update ca.step() is
    untouched) and only adds a frame capture. Returns a dict with 'frames' and
    the infectious-count 'history' (keys match EbolaCA.run()).
    """
    size = SIZE
    immune_mask = np.zeros((size, size), dtype=bool)
    if policy.b_random > 0:
        immune_mask = iv.random_vaccination(
            size, policy.b_random, rng, efficacy=policy.efficacy)["immune_mask"]

    ca = EbolaCA(size=size, beta=BETA, neighbourhood=NEIGHBOURHOOD,
                 n_initial_infected=0,
                 rel_infectious_dead=policy.rel_infectious_dead(),
                 immune_mask=immune_mask, rng=rng)
    for (r, c) in sites:
        if ca.grid[r, c] == S:
            ca.grid[r, c] = I

    first_I_day = np.full((size, size), -1, dtype=np.int32)
    detected = np.zeros((size, size), dtype=bool)
    ring_budget_left = policy.b_ring
    per_wave_cap = (max(1, int(round(policy.response_intensity * policy.b_ring)))
                    if policy.b_ring > 0 else 0)

    history = {k: [] for k in ("S", "E", "I", "R", "D", "V", "B")}
    frames = []

    for _ in range(MAX_STEPS):
        now_I = ca.grid == I
        newly_I = now_I & (first_I_day < 0)
        first_I_day[newly_I] = ca.step_count

        if ring_budget_left > 0:
            detectable = now_I & (~detected) & (first_I_day >= 0) & \
                (ca.step_count - first_I_day >= policy.detection_delay)
            new_detected = np.argwhere(detectable)
            if len(new_detected) > 0:
                detected[detectable] = True
                centres = [(int(r), int(c)) for r, c in new_detected]
                ring = iv._chebyshev_ring_cells(size, centres, policy.radius)
                targetable = ring & (ca.grid == S)
                coords = np.argwhere(targetable)
                if len(coords) > 0:
                    cap = min(per_wave_cap, ring_budget_left)
                    chosen = coords[:cap]
                    for r, c in chosen:
                        if rng.random() < policy.efficacy:
                            ca.grid[r, c] = iv.V
                        ring_budget_left -= 1
                        if ring_budget_left <= 0:
                            break

        c = ca.counts()
        for key in history:
            history[key].append(c[key])
        frames.append(ca.grid.copy())
        if ca.is_over():
            break
        ca.step()

    return {"frames": frames, "history": history, "steps": ca.step_count}


def run_scenario_frames(scenario, sites, seed):
    """Return the recorded frames + history for a named scenario (fixed seed)."""
    rng = np.random.default_rng(seed)
    # redraw the common index sites from this scenario's own rng so the infection
    # draws that follow stay on the shared common-random-numbers stream.
    _ = draw_initial_sites(rng, SIZE)
    budget = iv.budget_cells(SIZE, BUDGET_FRACTION)

    if scenario == "none":
        return run_nonreactive_frames({}, sites, rng=rng)
    if scenario == "random":
        kwargs = iv.random_vaccination(SIZE, budget, rng)
        return run_nonreactive_frames(kwargs, sites, rng=rng)
    if scenario == "ring":
        policy = iv.build_reactive_policy(
            SIZE, budget, weights=RING_WEIGHTS, radius=RING_RADIUS,
            response_intensity=RING_RESPONSE_INTENSITY)
        return run_reactive_frames(policy, sites, rng=rng)
    if scenario == "combined-evolved":
        policy = iv.build_reactive_policy(
            SIZE, budget, weights=EVOLVED_WEIGHTS, radius=EVOLVED_RADIUS,
            response_intensity=EVOLVED_RESPONSE_INTENSITY)
        return run_reactive_frames(policy, sites, rng=rng)
    raise ValueError(f"unknown scenario {scenario!r}")


def frame_at(out, day):
    """Grid snapshot at the target day, clamped to the frames the run produced.

    A controlled outbreak can end before the 'none' peak day; in that case we
    clamp to the last recorded day so every panel still shows a real grid.
    """
    frames = out["frames"]
    idx = min(day, len(frames) - 1)
    return frames[idx], idx


def legend_handles():
    return [Line2D([0], [0], marker="s", color="none",
                   markerfacecolor=STATE_COLOURS[s], markersize=9,
                   label=STATE_LABELS[s]) for s in STATE_ORDER]


def main():
    sites = draw_initial_sites(np.random.default_rng(SEED), SIZE)

    # run all four scenarios on the SAME fixed seed (comparable index location)
    runs = {scn: run_scenario_frames(scn, sites, SEED)
            for scn in ("none", "random", "ring", "combined-evolved")}

    # snapshot day = day of peak infectious count in the 'none' scenario
    none_I = runs["none"]["history"]["I"]
    peak_day = int(np.argmax(none_I))
    print(f"snapshot day = {peak_day} (peak infectious in 'none' scenario, "
          f"seed {SEED}, beta={BETA}, {NEIGHBOURHOOD}, "
          f"{int(BUDGET_FRACTION*100)}% budget)")

    # per-scenario individual PNGs
    for scn, out in runs.items():
        grid, idx = frame_at(out, peak_day)
        fig, ax = plt.subplots(figsize=(4.4, 4.6))
        draw_grid_panel(ax, grid, idx)
        ax.set_title(f"{SCENARIO_TITLES[scn]}\n(day {peak_day}, "
                     f"{NEIGHBOURHOOD}, beta={BETA})", fontsize=10)
        fig.legend(handles=legend_handles(), fontsize=6, loc="lower center",
                   ncol=4, frameon=False)
        fig.tight_layout(rect=[0, 0.08, 1, 1])
        path = os.path.join(FIG_DIR, f"ea_pycx_{scn}_{NEIGHBOURHOOD}.png")
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print(f"saved {path}")

    # combined 2x2 figure for the two-column paper
    order = ["none", "random", "ring", "combined-evolved"]
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 8.8))
    for ax, scn in zip(axes.ravel(), order):
        grid, idx = frame_at(runs[scn], peak_day)
        draw_grid_panel(ax, grid, idx)
        ax.set_title(SCENARIO_TITLES[scn], fontsize=11)
    fig.suptitle(
        f"Ebola spatial scenarios at outbreak peak (day {peak_day})\n"
        f"{int(BUDGET_FRACTION*100)}% budget (250 cells), {NEIGHBOURHOOD}, "
        f"beta={BETA}, seed {SEED}", fontsize=12)
    fig.legend(handles=legend_handles(), fontsize=8, loc="lower center",
               ncol=7, frameon=False)
    fig.tight_layout(rect=[0, 0.05, 1, 0.92])
    fig.subplots_adjust(hspace=0.22)
    combined = os.path.join(FIG_DIR, f"ea_pycx_scenarios_{NEIGHBOURHOOD}.png")
    fig.savefig(combined, dpi=130)
    plt.close(fig)
    print(f"saved {combined}")


if __name__ == "__main__":
    main()
