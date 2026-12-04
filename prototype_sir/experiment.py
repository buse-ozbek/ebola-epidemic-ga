"""
Step 5: run the experiments and make the figures.

For each (beta, budget-fraction) setting we:
  * measure the RANDOM baseline (many random placements, averaged over seeds),
  * EVOLVE a placement with the GA,
  * compare them on the same yardstick,
  * draw the evolved vs random placement on the grid so we can SEE what the GA
    learned.

Run (from the src/ directory):
    ../.venv/bin/python experiment.py              # a quick single setting
    ../.venv/bin/python experiment.py --full       # the full sweep (slower)
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from ca_model import SIRCellularAutomaton
import fitness
from fitness import evaluate_strategy, random_strategy_mask
from evolve import run_ga, budget_from_fraction

STATE_CMAP = ListedColormap(["white", "#d62728", "#999999", "#1f77b4"])
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# shared epidemic settings
SIZE = 50
GAMMA = 0.1
N_INITIAL = 3
EVAL_SEEDS = 30     # seeds used to score the FINAL comparison
GA_EVAL_SEEDS = 15  # fewer seeds inside the GA loop to keep it fast
BASE_SEED = 1000    # common random numbers for a fair comparison


def best_random_baseline(size, beta, fraction, n_tries, rng_seed):
    """
    The baseline is 'random immunisation'. A single random placement is noisy,
    so we try several random placements and keep the representative (MEAN)
    outcome. We report the mean over tries as the baseline, and also keep the
    best try for a fair 'best random vs best evolved' grid picture.
    """
    budget = budget_from_fraction(size, fraction)
    rng = np.random.default_rng(rng_seed)
    scores = []
    masks = []
    for _ in range(n_tries):
        mask = random_strategy_mask(size, budget, rng)
        res = evaluate_strategy(
            mask, size=size, beta=beta, gamma=GAMMA,
            n_initial_infected=N_INITIAL, n_seeds=EVAL_SEEDS,
            base_seed=BASE_SEED, metric="total_infected",
        )
        scores.append(res["mean"])
        masks.append(mask)
    scores = np.array(scores)
    best_idx = int(scores.argmin())
    return {
        "mean_of_random": float(scores.mean()),
        "std_of_random": float(scores.std()),
        "best_random_score": float(scores[best_idx]),
        "best_random_mask": masks[best_idx],
    }


def example_final_grid(size, beta, mask, seed):
    """Run one epidemic with a given mask and return the final grid, for a
    picture. Uses a fixed seed so the figure is reproducible."""
    rng = np.random.default_rng(seed)
    ca = SIRCellularAutomaton(
        size=size, beta=beta, gamma=GAMMA, n_initial_infected=N_INITIAL,
        immune_mask=mask, neighbourhood=fitness.NEIGHBOURHOOD, rng=rng,
    )
    out = ca.run(max_steps=200)
    return ca.grid, out


def run_setting(beta, fraction, n_random_tries=8, ga_generations=25,
                ga_population=24):
    print(f"\n=== beta={beta}, budget={int(fraction*100)}% "
          f"({budget_from_fraction(SIZE, fraction)} cells) ===")

    # no intervention reference
    none_res = evaluate_strategy(
        None if False else np.zeros((SIZE, SIZE), dtype=bool),
        size=SIZE, beta=beta, gamma=GAMMA, n_initial_infected=N_INITIAL,
        n_seeds=EVAL_SEEDS, base_seed=BASE_SEED, metric="total_infected",
    )
    print(f"no intervention : {none_res['mean']:.1f} +/- {none_res['std']:.1f}")

    # random baseline
    base = best_random_baseline(SIZE, beta, fraction, n_random_tries,
                                rng_seed=7)
    print(f"random baseline : {base['mean_of_random']:.1f} "
          f"+/- {base['std_of_random']:.1f} "
          f"(best random {base['best_random_score']:.1f})")

    # evolved
    print("evolving ...")
    best_mask, best_score, history = run_ga(
        size=SIZE, beta=beta, gamma=GAMMA, n_initial_infected=N_INITIAL,
        fraction=fraction, n_seeds=GA_EVAL_SEEDS, base_seed=BASE_SEED,
        num_generations=ga_generations, population=ga_population,
        metric="total_infected", ga_seed=0, verbose=True,
    )
    # re-score the evolved mask on the FULL seed set for a fair final number
    evolved_res = evaluate_strategy(
        best_mask, size=SIZE, beta=beta, gamma=GAMMA,
        n_initial_infected=N_INITIAL, n_seeds=EVAL_SEEDS,
        base_seed=BASE_SEED, metric="total_infected",
    )
    print(f"evolved policy  : {evolved_res['mean']:.1f} "
          f"+/- {evolved_res['std']:.1f}")

    return {
        "beta": beta, "fraction": fraction,
        "none": none_res,
        "baseline": base,
        "evolved_mean": evolved_res["mean"],
        "evolved_std": evolved_res["std"],
        "evolved_mask": best_mask,
        "history": history,
    }


def figure_placements(result):
    """Grid picture: (1) evolved placement, (2) evolved final epidemic,
    (3) best-random placement, (4) best-random final epidemic."""
    beta = result["beta"]; frac = result["fraction"]
    ev_mask = result["evolved_mask"]
    rnd_mask = result["baseline"]["best_random_mask"]

    # placement-only grids (V vs S)
    ev_place = np.where(ev_mask, 3, 0)
    rnd_place = np.where(rnd_mask, 3, 0)
    # final epidemic grids
    ev_grid, _ = example_final_grid(SIZE, beta, ev_mask, seed=BASE_SEED)
    rnd_grid, _ = example_final_grid(SIZE, beta, rnd_mask, seed=BASE_SEED)

    fig, axes = plt.subplots(2, 2, figsize=(9, 9))
    panels = [
        (axes[0, 0], ev_place,  f"EVOLVED placement\n(blue = vaccinated)"),
        (axes[0, 1], ev_grid,   f"Evolved -> {result['evolved_mean']:.0f} infected"),
        (axes[1, 0], rnd_place, f"RANDOM placement\n(blue = vaccinated)"),
        (axes[1, 1], rnd_grid,  f"Random -> {result['baseline']['best_random_score']:.0f} infected"),
    ]
    for ax, data, title in panels:
        ax.imshow(data, cmap=STATE_CMAP, vmin=0, vmax=3)
        ax.set_title(title, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(
        f"beta={beta}, budget={int(frac*100)}%  "
        f"(white=S  red=I  grey=R was-infected  blue=V vaccinated)",
        fontsize=11,
    )
    fig.tight_layout()
    name = f"placements_{fitness.NEIGHBOURHOOD}_beta{beta}_budget{int(frac*100)}.png"
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"saved {path}")
    return path


def figure_convergence(result):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(1, len(result["history"]) + 1), result["history"],
            marker="o", color="#1f77b4", label="evolved (GA best)")
    ax.axhline(result["baseline"]["mean_of_random"], color="#d62728",
               linestyle="--", label="random baseline (mean)")
    ax.axhline(result["none"]["mean"], color="grey", linestyle=":",
               label="no intervention")
    ax.set_xlabel("generation")
    ax.set_ylabel("mean total infected")
    ax.set_title(f"GA convergence  (beta={result['beta']}, "
                 f"budget={int(result['fraction']*100)}%)")
    ax.legend()
    fig.tight_layout()
    name = f"convergence_{fitness.NEIGHBOURHOOD}_beta{result['beta']}_budget{int(result['fraction']*100)}.png"
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"saved {path}")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true",
                        help="run the full beta x budget sweep")
    parser.add_argument("--neighbourhood", choices=["moore", "von_neumann"],
                        default="moore")
    parser.add_argument("--betas", type=float, nargs="+", default=None)
    parser.add_argument("--budgets", type=float, nargs="+", default=None,
                        help="budget fractions, e.g. 0.10 0.15 0.20")
    args = parser.parse_args()

    fitness.NEIGHBOURHOOD = args.neighbourhood
    print(f"neighbourhood = {fitness.NEIGHBOURHOOD}")

    if args.betas and args.budgets:
        betas = args.betas
        fractions = args.budgets
    elif args.full:
        betas = [0.2, 0.3]
        fractions = [0.05, 0.10, 0.15]
    else:
        betas = [0.3]
        fractions = [0.10]

    summary = []
    for beta in betas:
        for frac in fractions:
            res = run_setting(beta, frac)
            figure_placements(res)
            figure_convergence(res)
            summary.append(res)

    # text summary table
    print("\n================ SUMMARY ================")
    print(f"{'beta':>5} {'budget':>7} {'none':>8} {'random':>14} {'evolved':>14} {'improve%':>9}")
    for r in summary:
        none_m = r["none"]["mean"]
        rnd_m = r["baseline"]["mean_of_random"]
        ev_m = r["evolved_mean"]
        improve = 100.0 * (rnd_m - ev_m) / rnd_m if rnd_m > 0 else 0.0
        print(f"{r['beta']:>5} {int(r['fraction']*100):>6}% "
              f"{none_m:>8.1f} {rnd_m:>8.1f}+/-{r['baseline']['std_of_random']:>4.1f} "
              f"{ev_m:>8.1f}+/-{r['evolved_std']:>4.1f} {improve:>8.1f}%")


if __name__ == "__main__":
    main()
