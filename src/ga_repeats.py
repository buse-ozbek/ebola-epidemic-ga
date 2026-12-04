"""
Repeat the GA across independent GA seeds to measure the optimiser's own
randomness (realistic setting, 10% budget).

Every setting except ``ga_seed`` is identical to the main run in
``experiments.py`` (same 12 training seeds, population, generations), and
ga_seed 0 IS the main run. Each evolved policy is also scored on the 30
hold-out seeds, so run-to-run spread is reported on unseen outbreaks too.

Writes results/ga_repeats_<neighbourhood>.json and
figures/ea_ga_repeats_<neighbourhood>.png.

Usage (from src/):  python ga_repeats.py [--neighbourhood moore] [--runs 10]
"""

from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
import interventions as iv
from evolve_ebola import run_ga, decode_genome
from fitness import evaluate


def one_run(args):
    nb, ga_seed = args
    beta = cfg.beta_for(nb)
    common = dict(size=cfg.SIZE, beta=beta, neighbourhood=nb,
                  max_steps=cfg.MAX_STEPS)
    ga = run_ga(fraction=cfg.PRIMARY_FRACTION, n_seeds=cfg.N_TRAIN,
                base_seed=cfg.TRAIN_BASE, num_generations=cfg.GA_GENERATIONS,
                population=cfg.GA_POPULATION, ga_seed=ga_seed, verbose=False,
                **common)
    policy, _ = decode_genome(ga["genome"], cfg.SIZE,
                              iv.budget_cells(cfg.SIZE, cfg.PRIMARY_FRACTION))
    hold = evaluate(policy, n_seeds=cfg.N_HOLDOUT, base_seed=cfg.HOLDOUT_BASE,
                    **common)
    ga["holdout_total_deaths"] = hold["total_deaths"]
    ga["holdout_per_seed"] = hold["per_seed"]
    ga["holdout_runs_ring_share_exhausted"] = int(sum(
        u >= policy.b_ring for u in hold["per_seed"]["ring_doses_used"]))
    print(f"ga_seed {ga_seed}: train {ga['training_score_mean_deaths']:.3f} "
          f"holdout {hold['total_deaths']['mean']:.2f} {ga['decoded']['radius']}",
          flush=True)
    return ga


def mean_sd(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "std": float(x.std(ddof=1))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--neighbourhood", default="moore",
                   choices=["moore", "von_neumann"])
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--procs", type=int, default=10)
    p.add_argument("--plot-only", action="store_true",
                   help="redraw the figure from the saved JSON")
    args = p.parse_args()
    nb = args.neighbourhood
    path = os.path.join(cfg.RESULTS_DIR, f"ga_repeats_{nb}.json")
    if args.plot_only:
        with open(path) as fh:
            plot(json.load(fh)["runs"], nb)
        return

    with Pool(args.procs) as pool:
        runs = pool.map(one_run, [(nb, s) for s in range(args.runs)])

    w = np.array([r["decoded"]["weights_fraction"] for r in runs])
    summary = {
        "training_score": mean_sd([r["training_score_mean_deaths"] for r in runs]),
        "holdout_mean_deaths": mean_sd([r["holdout_total_deaths"]["mean"] for r in runs]),
        "w_random": mean_sd(w[:, 0]), "w_ring": mean_sd(w[:, 1]),
        "w_burial": mean_sd(w[:, 2]),
        "radius": mean_sd([r["decoded"]["radius"] for r in runs]),
        "radius_values": [r["decoded"]["radius"] for r in runs],
        "response_intensity": mean_sd([r["decoded"]["response_intensity"] for r in runs]),
    }
    out = {"neighbourhood": nb, "beta": cfg.beta_for(nb),
           "ga_seeds": list(range(args.runs)),
           "std_convention": "sample standard deviation (ddof=1)",
           "summary": summary, "runs": runs}
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"saved {path}")
    plot(runs, nb)


def plot(runs, nb):
    w = np.array([r["decoded"]["weights_fraction"] for r in runs])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    seeds = np.array([r["ga_seed"] for r in runs])
    tr = np.array([r["training_score_mean_deaths"] for r in runs])
    ho = np.array([r["holdout_total_deaths"]["mean"] for r in runs])
    a1.plot(seeds, tr, "o", label="training (12 seeds)")
    a1.plot(seeds, ho, "s", label="hold-out (30 seeds)")
    for y, c in ((tr, "C0"), (ho, "C1")):
        a1.axhline(y.mean(), color=c, lw=1)
        a1.axhspan(y.mean() - y.std(ddof=1), y.mean() + y.std(ddof=1),
                   color=c, alpha=0.15)
    a1.set_xlabel("GA seed"); a1.set_ylabel("mean deaths of best policy")
    a1.set_xticks(seeds); a1.legend(fontsize=8, loc="center right")
    a1.set_title("Final score per GA run")
    a2.boxplot([w[:, 0], w[:, 1], w[:, 2]])
    a2.set_xticks([1, 2, 3], ["random", "ring", "burial"])
    a2.set_ylabel("budget fraction"); a2.set_title("Evolved budget split")
    fig.tight_layout()
    fpath = os.path.join(cfg.FIG_DIR, f"ea_ga_repeats_{nb}.png")
    fig.savefig(fpath, dpi=130)
    plt.close(fig)
    print(f"saved {fpath}")


if __name__ == "__main__":
    main()
