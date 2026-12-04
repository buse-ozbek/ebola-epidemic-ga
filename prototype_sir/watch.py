"""
WATCH the epidemic spread, live and side by side: random vaccination (left)
vs evolved vaccination (right). This is the script to run to *see* what the
genetic algorithm learned.

Run it from the project root:

    ./.venv/bin/python src/watch.py

Useful options (all have sensible defaults):

    --beta 0.15            how infectious the disease is (see README)
    --budget 0.20          fraction of cells we may vaccinate (0.20 = 20%)
    --neighbourhood von_neumann   or 'moore'
    --generations 25       how long the genetic algorithm searches
    --save                 also write a GIF to figures/watch.gif

Colours on the grid:
    white  = Susceptible (healthy, can catch it)
    red    = Infectious  (currently sick, spreading it)
    grey   = Recovered   (had it, now immune)
    blue   = Vaccinated  (immune from the start -- our prevention budget)
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import ListedColormap

import fitness
from ca_model import SIRCellularAutomaton
from fitness import random_strategy_mask
from evolve import run_ga, budget_from_fraction

STATE_CMAP = ListedColormap(["white", "#d62728", "#999999", "#1f77b4"])


def run_and_record(mask, *, size, beta, gamma, n_initial, neighbourhood, seed):
    """Run one epidemic and return the list of grid snapshots (frames)."""
    rng = np.random.default_rng(seed)
    ca = SIRCellularAutomaton(
        size=size, beta=beta, gamma=gamma, n_initial_infected=n_initial,
        immune_mask=mask, neighbourhood=neighbourhood, rng=rng,
    )
    out = ca.run(max_steps=200, record=True)
    return out["frames"], out["total_infected"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=50)
    p.add_argument("--beta", type=float, default=0.15)
    p.add_argument("--gamma", type=float, default=0.1)
    p.add_argument("--initial", type=int, default=3,
                   help="number of initial infectious cells")
    p.add_argument("--budget", type=float, default=0.20,
                   help="vaccination budget as a fraction of all cells")
    p.add_argument("--neighbourhood", choices=["moore", "von_neumann"],
                   default="von_neumann")
    p.add_argument("--generations", type=int, default=25)
    p.add_argument("--seed", type=int, default=1000,
                   help="which outbreak to show (same for both sides)")
    p.add_argument("--save", action="store_true")
    args = p.parse_args()

    fitness.NEIGHBOURHOOD = args.neighbourhood
    size = args.size
    budget = budget_from_fraction(size, args.budget)

    print(f"neighbourhood = {args.neighbourhood}, beta = {args.beta}, "
          f"budget = {int(args.budget*100)}% ({budget} cells)")

    # 1) random vaccination plan
    rng = np.random.default_rng(7)
    random_mask = random_strategy_mask(size, budget, rng)

    # 2) evolved vaccination plan (this runs the genetic algorithm)
    print("running the genetic algorithm to evolve a plan ...")
    evolved_mask, score, history = run_ga(
        size=size, beta=args.beta, gamma=args.gamma,
        n_initial_infected=args.initial, fraction=args.budget,
        n_seeds=15, num_generations=args.generations, population=24,
        ga_seed=0, verbose=True,
    )

    # 3) run both on the SAME outbreak so the comparison is fair
    common = dict(size=size, beta=args.beta, gamma=args.gamma,
                  n_initial=args.initial, neighbourhood=args.neighbourhood,
                  seed=args.seed)
    rnd_frames, rnd_total = run_and_record(random_mask, **common)
    evo_frames, evo_total = run_and_record(evolved_mask, **common)

    print(f"\nON THIS OUTBREAK (seed {args.seed}):")
    print(f"  random vaccination : {rnd_total} infected")
    print(f"  evolved vaccination: {evo_total} infected")

    # pad the shorter movie so both play to the same length
    n = max(len(rnd_frames), len(evo_frames))
    while len(rnd_frames) < n:
        rnd_frames.append(rnd_frames[-1])
    while len(evo_frames) < n:
        evo_frames.append(evo_frames[-1])

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 5.8))
    imgL = axL.imshow(rnd_frames[0], cmap=STATE_CMAP, vmin=0, vmax=3)
    imgR = axR.imshow(evo_frames[0], cmap=STATE_CMAP, vmin=0, vmax=3)
    for ax in (axL, axR):
        ax.set_xticks([]); ax.set_yticks([])
    axL.set_title("RANDOM vaccination")
    axR.set_title("EVOLVED vaccination")
    sup = fig.suptitle("step 0   (white=S  red=I  grey=R  blue=V)")

    def update(i):
        imgL.set_data(rnd_frames[i])
        imgR.set_data(evo_frames[i])
        sup.set_text(f"step {i}   (white=S  red=I  grey=R  blue=V)   "
                     f"final: random {rnd_total} vs evolved {evo_total}")
        return imgL, imgR, sup

    anim = animation.FuncAnimation(
        fig, update, frames=n, interval=120, blit=False, repeat=True
    )

    if args.save:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        fig_dir = os.path.join(root, "figures")
        os.makedirs(fig_dir, exist_ok=True)
        path = os.path.join(fig_dir, "watch.gif")
        anim.save(path, writer="pillow", fps=8)
        print(f"saved {path}")

    plt.show()


if __name__ == "__main__":
    main()
