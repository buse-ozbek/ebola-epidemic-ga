"""
Experiment runner for the Ebola EA-intervention study.

Produces, end-to-end:
  * the scenario table (none / random / ring / safe burial) over 30 common
    random seeds at budget fractions 0.05, 0.10, 0.15, reporting mean +/- std
    of total deaths, peak infectious and duration;
  * a full GA run at the primary budget (0.10) evolving the combined policy,
    with a per-generation convergence history, and a ``combined-evolved`` row
    scored on the SAME 30 scenario seeds;
  * a HOLD-OUT evaluation: the evolved policy and the random baseline scored on
    30 fresh unseen seeds (disjoint from GA-training and scenario sets), so the
    reported improvement is honest and not over-fit;
  * a machine-readable results file ``results/ebola_ea_results.json``;
  * three figures under ``figures/`` using the ``panels.py`` colour scheme.

Run with the repo venv python from ``src/``:
    "/Users/buseozbek/complex systems/.venv/bin/python" experiments.py
    "/Users/buseozbek/complex systems/.venv/bin/python" experiments.py --quick

CHOICES (recorded in the results file as choices, not claims):
  * budget fractions 0.05 / 0.10 / 0.15 (light sweep, 5-15%); primary = 0.10.
  * GA training on 12 common seeds (base 1000); population 24, 25 generations.
  * scenario table on 30 seeds (base 2000); hold-out on 30 seeds (base 9000).
  * ring vaccination is REACTIVE and literature-grounded: it keys off DETECTED
    infectious cells (a case is detectable only ``detection_delay`` days after
    it turns Infectious; WHO 2014) and uses an imperfect vaccine (efficacy 0.90;
    Henao-Restrepo et al. 2015/2017). Safe burial lowers unsafe-corpse
    infectiousness, calibrated to ~2.58 secondary cases per unsafe burial
    (Tiffany et al. 2017). See ``docs/related_work.md`` and the
    ``parameter_citations`` block in the results file.

This is the REALISTIC run; it writes ``*_realistic*`` outputs. The previous
omniscient-ring run is preserved under ``*_perfect_information*`` names for
contrast.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import interventions as iv
from fitness import evaluate_kwargs
from evolve_ebola import run_ga, evaluate_policy_on_seeds
from panels import STATE_COLOURS
from ebola_ca import S, V, D

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

SIZE = 50
BETA = 0.0288
NEIGHBOURHOOD = "moore"
MAX_STEPS = 365

# figure colours drawn from the shared palette for consistency
C_SUSCEPTIBLE = STATE_COLOURS[S]   # green
C_VACCINATED = STATE_COLOURS[V]    # purple
C_DEAD = STATE_COLOURS[D]          # black


def scenario_kwargs_fn(scenario, budget, radius=3, response_intensity=0.5):
    """Return a ``ca_kwargs_fn(rng, sites)`` for a named scenario at a budget.

    ``none`` / ``random`` / ``safe_burial`` are pre-outbreak and return plain
    CA-kwargs dicts. ``ring`` is REACTIVE: it returns a ``ReactivePolicy`` that
    spends the whole budget on reactive ring vaccination (detection delay,
    imperfect vaccine), scored via ``run_reactive`` in the fitness layer.
    """
    if scenario == "none":
        return lambda rng, sites: {}
    if scenario == "random":
        return lambda rng, sites: iv.random_vaccination(SIZE, budget, rng)
    if scenario == "ring":
        return lambda rng, sites: iv.build_reactive_policy(
            SIZE, budget, weights=[0, 1, 0], radius=radius,
            response_intensity=response_intensity)
    if scenario == "safe_burial":
        return lambda rng, sites: iv.safe_burial(SIZE, budget)
    raise ValueError(f"unknown scenario {scenario!r}")


def build_scenario_table(fractions, scenarios, *, n_seeds, base_seed):
    table = {}
    for frac in fractions:
        budget = iv.budget_cells(SIZE, frac)
        table[f"{frac:.2f}"] = {}
        for scn in scenarios:
            fn = scenario_kwargs_fn(scn, budget)
            res = evaluate_kwargs(fn, size=SIZE, beta=BETA,
                                  neighbourhood=NEIGHBOURHOOD, n_seeds=n_seeds,
                                  base_seed=base_seed, max_steps=MAX_STEPS)
            table[f"{frac:.2f}"][scn] = res
            print(f"  budget {frac:.2f} ({budget:4d} cells) {scn:12s}: "
                  f"deaths {res['total_deaths']['mean']:6.1f} "
                  f"+/- {res['total_deaths']['std']:5.1f}  "
                  f"peakI {res['peak_infectious']['mean']:5.1f}  "
                  f"dur {res['duration']['mean']:5.1f}")
    return table


def fig_scenario_comparison(table, scenarios, fractions, path):
    """Grouped bar chart of mean deaths +/- std per scenario across budgets."""
    palette = {
        "none": C_DEAD,
        "random": C_SUSCEPTIBLE,
        "ring": C_VACCINATED,
        "safe_burial": "#999999",      # grey (buried)
        "combined-evolved": STATE_COLOURS[2],  # red
    }
    labels = {
        "none": "no intervention", "random": "random vacc",
        "ring": "ring vacc", "safe_burial": "safe burial",
        "combined-evolved": "combined (evolved)",
    }
    fig, ax = plt.subplots(figsize=(10, 5.5))
    n_groups = len(fractions)
    n_bars = len(scenarios)
    x = np.arange(n_groups)
    width = 0.8 / n_bars
    for i, scn in enumerate(scenarios):
        means = [table[f"{f:.2f}"][scn]["total_deaths"]["mean"]
                 for f in fractions]
        stds = [table[f"{f:.2f}"][scn]["total_deaths"]["std"]
                for f in fractions]
        ax.bar(x + i * width, means, width, yerr=stds, capsize=3,
               color=palette.get(scn, "#333333"), label=labels.get(scn, scn))
    ax.set_xticks(x + width * (n_bars - 1) / 2)
    ax.set_xticklabels([f"{int(f*100)}% budget" for f in fractions])
    ax.set_ylabel("mean total deaths")
    ax.set_title(f"Ebola intervention scenarios (30 seeds, beta={BETA}, "
                 f"{NEIGHBOURHOOD})")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved {path}")


def fig_ga_convergence(history, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    gens = np.arange(1, len(history) + 1)
    ax.plot(gens, history, color=STATE_COLOURS[2], marker="o", linewidth=1.8)
    ax.set_xlabel("generation")
    ax.set_ylabel("best mean total deaths")
    ax.set_title(f"GA convergence (budget 10%, beta={BETA}, {NEIGHBOURHOOD})")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved {path}")


def fig_baseline_vs_evolved(random_res, evolved_res, path):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    labels = ["random vacc\n(baseline)", "combined\n(evolved)"]
    means = [random_res["total_deaths"]["mean"],
             evolved_res["total_deaths"]["mean"]]
    stds = [random_res["total_deaths"]["std"],
            evolved_res["total_deaths"]["std"]]
    colours = [C_SUSCEPTIBLE, STATE_COLOURS[2]]
    ax.bar(labels, means, yerr=stds, capsize=5, color=colours)
    ax.set_ylabel("mean total deaths")
    ax.set_title(f"Hold-out: baseline vs evolved\n(30 unseen seeds, same 10% "
                 f"budget, beta={BETA}, {NEIGHBOURHOOD})")
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + 0.5, f"{m:.1f}", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true",
                   help="fewer seeds/generations for a fast smoke test")
    args = p.parse_args()

    if args.quick:
        fractions = [0.10]
        n_scenario_seeds = 5
        n_holdout_seeds = 5
        ga_kwargs = dict(n_seeds=4, num_generations=3, population=8)
    else:
        fractions = [0.05, 0.10, 0.15]
        n_scenario_seeds = 30
        n_holdout_seeds = 30
        ga_kwargs = dict(n_seeds=12, num_generations=25, population=24)

    primary_fraction = 0.10
    base_scenarios = ["none", "random", "ring", "safe_burial"]

    print("=== Scenario table (base scenarios) ===")
    table = build_scenario_table(fractions, base_scenarios,
                                  n_seeds=n_scenario_seeds, base_seed=2000)

    print("\n=== Full GA (primary budget 10%) ===")
    (best_genome, best_policy_fn, best_decoded, best_score,
     history) = run_ga(fraction=primary_fraction, size=SIZE, beta=BETA,
                        neighbourhood=NEIGHBOURHOOD, base_seed=1000,
                        ga_seed=0, max_steps=MAX_STEPS, verbose=True,
                        **ga_kwargs)
    print(f"GA best decoded: {best_decoded}")
    print(f"GA best training score (mean deaths): {best_score:.2f}")

    # score evolved policy on the SAME 30 scenario seeds -> combined-evolved row
    evolved_on_scenario = evaluate_kwargs(
        best_policy_fn, size=SIZE, beta=BETA, neighbourhood=NEIGHBOURHOOD,
        n_seeds=n_scenario_seeds, base_seed=2000, max_steps=MAX_STEPS)
    table[f"{primary_fraction:.2f}"]["combined-evolved"] = evolved_on_scenario
    print(f"  combined-evolved on scenario seeds: deaths "
          f"{evolved_on_scenario['total_deaths']['mean']:.1f} +/- "
          f"{evolved_on_scenario['total_deaths']['std']:.1f}")

    print("\n=== Hold-out evaluation (fresh unseen seeds) ===")
    budget = iv.budget_cells(SIZE, primary_fraction)
    holdout_random = evaluate_kwargs(
        lambda rng, sites: iv.random_vaccination(SIZE, budget, rng),
        size=SIZE, beta=BETA, neighbourhood=NEIGHBOURHOOD,
        n_seeds=n_holdout_seeds, base_seed=9000, max_steps=MAX_STEPS)
    holdout_evolved = evaluate_policy_on_seeds(
        best_policy_fn, n_seeds=n_holdout_seeds, base_seed=9000, size=SIZE,
        beta=BETA, neighbourhood=NEIGHBOURHOOD, max_steps=MAX_STEPS)
    diff_mean = (holdout_evolved["total_deaths"]["mean"]
                 - holdout_random["total_deaths"]["mean"])
    print(f"  hold-out random : {holdout_random['total_deaths']['mean']:.1f} "
          f"+/- {holdout_random['total_deaths']['std']:.1f}")
    print(f"  hold-out evolved: {holdout_evolved['total_deaths']['mean']:.1f} "
          f"+/- {holdout_evolved['total_deaths']['std']:.1f}")
    print(f"  evolved - random = {diff_mean:+.1f} deaths "
          f"(negative = evolved better)")

    # ---- results file ----
    results = {
        "params": {
            "beta": BETA,
            "neighbourhood": NEIGHBOURHOOD,
            "size": SIZE,
            "max_steps": MAX_STEPS,
            "budget_fractions": fractions,
            "primary_budget_fraction": primary_fraction,
            "budget_cells": {f"{f:.2f}": iv.budget_cells(SIZE, f)
                             for f in fractions},
            "scenario_seeds": {"n": n_scenario_seeds, "base_seed": 2000},
            "holdout_seeds": {"n": n_holdout_seeds, "base_seed": 9000},
            "ga": {"training_seeds_n": ga_kwargs["n_seeds"],
                   "training_base_seed": 1000,
                   "num_generations": ga_kwargs["num_generations"],
                   "population": ga_kwargs["population"],
                   "ga_seed": 0,
                   "selection": "tournament",
                   "crossover": "uniform",
                   "mutation": "random ~25% of genes"},
            "choices": {
                "objective": "minimize mean total deaths (common random seeds)",
                "genome": "[w_random, w_ring, w_burial, radius_raw, "
                          "response_raw]; weights normalized to the fixed "
                          "budget (cells); radius in [1,5]; response intensity "
                          "in [0.2,1.0]; NO disease parameters in the genome",
                "ring_keys_off": "DETECTED infectious cells only: a cell is "
                                 "targetable detection_delay days after it "
                                 "enters state I (never the seeded index "
                                 "cells). This removes the previous omniscience.",
                "detection_granularity": "per-infectious-cell (ring grown "
                                         "around each detected I cell)",
                "safe_burial_map": "rel_infectious_dead = 1 - burial_budget / "
                                   "(size*size), clipped to [0,1]; full-grid "
                                   "burial -> 0, linear in between",
                "quick": bool(args.quick),
            },
        },
        "parameter_citations": {
            "detection_delay_days": {
                "value": int(iv.DETECTION_DELAY_DAYS),
                "citation": "WHO Ebola Response Team 2014 (NEJM), ref 8; "
                            "related_work.md s2. Incubation ~11.4 d, mean "
                            "onset-to-death ~7.5 d, infectious period ~9 d -- "
                            "cases are found late. 4 days is a mid-range CHOICE "
                            "within the onset-to-death window so a ring keyed "
                            "to detection acts about halfway through a case's "
                            "infectious life.",
            },
            "vaccine_efficacy": {
                "value": float(iv.VACCINE_EFFICACY),
                "citation": "Henao-Restrepo et al. 2015/2017 (Lancet), "
                            "refs 17-18; related_work.md s4 and s8 table. Trial "
                            "point estimate 100% with wide CI; project's "
                            "adopted honest reading is very high but not "
                            "certain, default 0.90. Each dose protects its cell "
                            "with probability 0.90.",
            },
            "safe_burial_scaling": {
                "mapping": "rel_infectious_dead = 1 - burial_budget_cells / "
                           "(size*size), clipped to [0,1]",
                "citation": "Tiffany et al. 2017 (PLoS NTD), ref 13; "
                            "related_work.md s3. ~2.58 secondary cases per "
                            "unsafe burial. The unsafe corpse is the sole "
                            "driver of post-death transmission here, so scaling "
                            "its infectiousness down by a fraction f removes ~f "
                            "of those per-burial secondary cases; a 5-15% "
                            "burial share removes a literature-consistent "
                            "fraction without touching the frozen disease "
                            "model.",
            },
        },
        "scenario_table": table,
        "ga_convergence_history": [float(h) for h in history],
        "ga_best": {
            "genome": [float(g) for g in best_genome],
            "decoded": best_decoded,
            "training_score_mean_deaths": float(best_score),
        },
        "holdout": {
            "random_baseline": holdout_random,
            "combined_evolved": holdout_evolved,
            "evolved_minus_random_mean": float(diff_mean),
            "evolved_minus_random_std_random": float(
                holdout_random["total_deaths"]["std"]),
            "evolved_minus_random_std_evolved": float(
                holdout_evolved["total_deaths"]["std"]),
        },
    }
    results_path = os.path.join(RESULTS_DIR, "ebola_ea_results_realistic.json")
    with open(results_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nsaved {results_path}")

    # ---- figures ----
    # The grouped bar chart shows the base scenarios across all budgets;
    # combined-evolved only exists at the primary budget, so the baseline-vs-
    # evolved figure covers that comparison separately.
    plot_scenarios = base_scenarios
    fig_scenario_comparison(
        table, plot_scenarios, fractions,
        os.path.join(FIG_DIR, "ea_scenario_comparison_realistic_moore.png"))
    fig_ga_convergence(
        history,
        os.path.join(FIG_DIR, "ea_ga_convergence_realistic_moore.png"))
    fig_baseline_vs_evolved(
        holdout_random, holdout_evolved,
        os.path.join(FIG_DIR, "ea_baseline_vs_evolved_realistic_moore.png"))

    print("\nDone.")


if __name__ == "__main__":
    main()
