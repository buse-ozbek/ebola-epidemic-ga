"""
Experiment runner for the Ebola GA-intervention study.

One invocation produces, for one lattice and one information setting:
  * the scenario table (none / random / ring / safe_burial) at 5%, 10% and 15%
    budgets on the 30 scenario seeds, with per-seed outcomes;
  * a GA run at the primary 10% budget (12 training seeds), its convergence
    history, and the evolved policy re-scored on the scenario seeds;
  * a hold-out evaluation on 30 unseen seeds of random, ring and the evolved
    policy;
  * paired comparisons (bootstrap CI + sign-flip permutation test) between
    evolved, ring and random on both seed sets;
  * ``results/ebola_ea_results_<tag>.json`` and three figures tagged the same.

Usage (from src/):
    python experiments.py                                   # realistic, Moore
    python experiments.py --neighbourhood von_neumann       # realistic, VN
    python experiments.py --perfect-information             # ablation, Moore
    python experiments.py --quick                           # smoke test

Settings: config.py. beta: results/calibration.json (run calibrate.py first).

Perfect-information ablation: identical except detection_delay = 0 (cases,
including the index cases, are visible the day they become infectious) and
vaccine efficacy = 1.0 for every dose (random and ring).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
import interventions as iv
from fitness import evaluate, paired_comparison
from evolve_ebola import run_ga, decode_genome
from panels import STATE_COLOURS
from ebola_ca import S, V, D

BASE_SCENARIOS = ["none", "random", "ring", "safe_burial"]
LABELS = {"none": "no intervention", "random": "random vacc",
          "ring": "ring vacc", "safe_burial": "safe burial",
          "combined-evolved": "combined (evolved)"}
COLOURS = {"none": STATE_COLOURS[D], "random": STATE_COLOURS[S],
           "ring": STATE_COLOURS[V], "safe_burial": "#999999",
           "combined-evolved": STATE_COLOURS[2]}


def fig_scenarios(table, fractions, title, path):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(fractions))
    width = 0.8 / len(BASE_SCENARIOS)
    for i, scn in enumerate(BASE_SCENARIOS):
        means = [table[f"{f:.2f}"][scn]["total_deaths"]["mean"] for f in fractions]
        stds = [table[f"{f:.2f}"][scn]["total_deaths"]["std"] for f in fractions]
        ax.bar(x + i * width, means, width, yerr=stds, capsize=3,
               color=COLOURS[scn], label=LABELS[scn])
    ax.set_xticks(x + width * (len(BASE_SCENARIOS) - 1) / 2)
    ax.set_xticklabels([f"{int(round(f * 100))}% budget" for f in fractions])
    ax.set_ylabel("mean total deaths (error bar = 1 sd)")
    ax.set_title(title)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_convergence(history, title, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(len(history)), history, color=STATE_COLOURS[2],
            marker="o", linewidth=1.8)
    ax.set_xlabel("generation (0 = initial population)")
    ax.set_ylabel("best mean training deaths")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_holdout(holdout, title, path):
    names = ["random", "ring", "combined-evolved"]
    means = [holdout[n]["total_deaths"]["mean"] for n in names]
    stds = [holdout[n]["total_deaths"]["std"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar([LABELS[n] for n in names], means, yerr=stds, capsize=5,
           color=[COLOURS[n] for n in names])
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + 0.5, f"{m:.1f}", ha="center", fontsize=10)
    ax.set_ylabel("mean total deaths (error bar = 1 sd)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--neighbourhood", choices=["moore", "von_neumann"],
                   default="moore")
    p.add_argument("--perfect-information", action="store_true")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()

    nb = args.neighbourhood
    beta = cfg.beta_for(nb)
    info = "perfect_information" if args.perfect_information else "realistic"
    tag = f"{info}_{nb}" + ("_quick" if args.quick else "")
    delay = 0 if args.perfect_information else iv.DETECTION_DELAY_DAYS
    eff = 1.0 if args.perfect_information else iv.VACCINE_EFFICACY

    if args.quick:
        fractions, n_scen, n_hold = [0.10], 5, 5
        ga_kw = dict(n_seeds=4, num_generations=3, population=8)
    else:
        fractions, n_scen, n_hold = cfg.BUDGET_FRACTIONS, cfg.N_SCENARIO, cfg.N_HOLDOUT
        ga_kw = dict(n_seeds=cfg.N_TRAIN, num_generations=cfg.GA_GENERATIONS,
                     population=cfg.GA_POPULATION)
    common = dict(size=cfg.SIZE, beta=beta, neighbourhood=nb,
                  max_steps=cfg.MAX_STEPS)

    def scen_policy(name, budget):
        return iv.scenario_policy(name, cfg.SIZE, budget,
                                  radius=cfg.RING_RADIUS,
                                  response_intensity=cfg.RING_RESPONSE_INTENSITY,
                                  detection_delay=delay, efficacy=eff)

    t0 = time.time()
    print(f"=== {tag}: beta={beta}, delay={delay}, efficacy={eff} ===", flush=True)
    table = {}
    for frac in fractions:
        budget = iv.budget_cells(cfg.SIZE, frac)
        key = f"{frac:.2f}"
        table[key] = {}
        for scn in BASE_SCENARIOS:
            res = evaluate(scen_policy(scn, budget), n_seeds=n_scen,
                           base_seed=cfg.SCENARIO_BASE, **common)
            table[key][scn] = res
            print(f"  {key} {scn:12s} deaths {res['total_deaths']['mean']:6.2f}"
                  f" +/- {res['total_deaths']['std']:6.2f}  "
                  f"dur {res['duration']['mean']:6.1f}  "
                  f"ring doses {res['ring_doses_used']['mean']:6.1f}", flush=True)

    print("=== GA ===", flush=True)
    ga = run_ga(fraction=cfg.PRIMARY_FRACTION, base_seed=cfg.TRAIN_BASE,
                ga_seed=0, detection_delay=delay, efficacy=eff, **ga_kw,
                **common)
    budget = iv.budget_cells(cfg.SIZE, cfg.PRIMARY_FRACTION)
    evolved, _ = decode_genome(ga["genome"], cfg.SIZE, budget,
                               detection_delay=delay, efficacy=eff)
    pkey = f"{cfg.PRIMARY_FRACTION:.2f}"
    table[pkey]["combined-evolved"] = evaluate(
        evolved, n_seeds=n_scen, base_seed=cfg.SCENARIO_BASE, **common)
    print(f"  GA best {ga['decoded']} train {ga['training_score_mean_deaths']:.3f}")
    print(f"  evolved on scenario seeds: "
          f"{table[pkey]['combined-evolved']['total_deaths']['mean']:.2f}",
          flush=True)

    print("=== hold-out ===", flush=True)
    holdout = {
        "random": evaluate(scen_policy("random", budget), n_seeds=n_hold,
                           base_seed=cfg.HOLDOUT_BASE, **common),
        "ring": evaluate(scen_policy("ring", budget), n_seeds=n_hold,
                         base_seed=cfg.HOLDOUT_BASE, **common),
        "combined-evolved": evaluate(evolved, n_seeds=n_hold,
                                     base_seed=cfg.HOLDOUT_BASE, **common),
    }
    for k, v in holdout.items():
        print(f"  {k:16s} {v['total_deaths']['mean']:6.2f} +/- "
              f"{v['total_deaths']['std']:6.2f}", flush=True)

    def deaths(r):
        return r["per_seed"]["total_deaths"]

    pairs = [("combined-evolved", "random"), ("combined-evolved", "ring"),
             ("ring", "random")]
    paired = {
        "scenario_10pct": {f"{a} - {b}": paired_comparison(
            deaths(table[pkey][a]), deaths(table[pkey][b])) for a, b in pairs},
        "holdout": {f"{a} - {b}": paired_comparison(
            deaths(holdout[a]), deaths(holdout[b])) for a, b in pairs},
        # every single lever against no intervention, at every budget
        "vs_none_by_budget": {
            key: {f"{s} - none": paired_comparison(
                deaths(table[key][s]), deaths(table[key]["none"]))
                for s in ("random", "ring", "safe_burial")}
            for key in table},
    }
    for setname in ("scenario_10pct", "holdout"):
        for k, v in paired[setname].items():
            print(f"  paired {setname} {k}: {v['mean_diff']:+.2f} "
                  f"CI {v['boot_ci95']} p={v['perm_p']:.4f}")

    n_hit = sum(r["runs_hit_max_steps"] for f in table.values() for r in f.values())
    n_hit += sum(r["runs_hit_max_steps"] for r in holdout.values())
    results = {
        "tag": tag,
        "params": {
            "neighbourhood": nb, "beta": beta,
            "beta_source": "results/calibration.json (calibrate.py)",
            "size": cfg.SIZE, "max_steps_safety_limit": cfg.MAX_STEPS,
            "runs_hit_max_steps_total": int(n_hit),
            "information": info, "detection_delay_days": delay,
            "vaccine_efficacy": eff,
            "budget_fractions": fractions,
            "budget_cells": {f"{f:.2f}": iv.budget_cells(cfg.SIZE, f)
                             for f in fractions},
            "ring_scenario": {"radius": cfg.RING_RADIUS,
                              "response_intensity": cfg.RING_RESPONSE_INTENSITY},
            "seeds": {"training": {"base": cfg.TRAIN_BASE, "n": ga_kw["n_seeds"]},
                      "scenario": {"base": cfg.SCENARIO_BASE, "n": n_scen},
                      "holdout": {"base": cfg.HOLDOUT_BASE, "n": n_hold}},
            "ga": {"population": ga_kw["population"],
                   "generations": ga_kw["num_generations"],
                   "parents_mating": ga_kw["population"] // 2,
                   "selection": "tournament, K=3",
                   "crossover": "uniform",
                   "mutation": "random, mutation_percent_genes=20",
                   "keep_elitism": 1, "ga_seed": 0,
                   "pygad_version": ga["pygad_version"]},
            "safe_burial_map": "rel_infectious_dead = 1 - burial_cells/(size*size)",
            "std_convention": "sample standard deviation (ddof=1)",
        },
        "scenario_table": table,
        "ga": ga,
        "holdout": holdout,
        "paired_comparisons": paired,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    out = os.path.join(cfg.RESULTS_DIR, f"ebola_ea_results_{tag}.json")
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"saved {out}")

    os.makedirs(cfg.FIG_DIR, exist_ok=True)
    nice = {"moore": "Moore", "von_neumann": "von Neumann"}[nb]
    fig_scenarios(table, fractions,
                  f"Scenarios ({info.replace('_', ' ')}, {nice}, beta={beta}, "
                  f"{n_scen} seeds)",
                  os.path.join(cfg.FIG_DIR, f"ea_scenario_comparison_{tag}.png"))
    fig_convergence(ga["history"],
                    f"GA convergence ({info.replace('_', ' ')}, {nice}, 10% budget)",
                    os.path.join(cfg.FIG_DIR, f"ea_ga_convergence_{tag}.png"))
    fig_holdout(holdout,
                f"Hold-out ({n_hold} unseen seeds, 10% budget, {nice})",
                os.path.join(cfg.FIG_DIR, f"ea_baseline_vs_evolved_{tag}.png"))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
