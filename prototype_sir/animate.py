"""
Watch the SIR cellular automaton spread.

Usage:
    python src/animate.py                 # no intervention
    python src/animate.py --immune random # 10% random vaccination
    python src/animate.py --save           # also write figures/spread.gif

Colours:
    white  = Susceptible
    red    = Infectious
    grey   = Recovered
    blue   = Vaccinated (where the prevention budget was spent)
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import ListedColormap

from ca_model import SIRCellularAutomaton, S, I, R, V


def random_immune_mask(size: int, fraction: float, rng) -> np.ndarray:
    """Pick `fraction` of all cells uniformly at random to be vaccinated."""
    n_cells = size * size
    budget = int(round(fraction * n_cells))
    flat = np.zeros(n_cells, dtype=bool)
    chosen = rng.choice(n_cells, size=budget, replace=False)
    flat[chosen] = True
    return flat.reshape(size, size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=50)
    parser.add_argument("--beta", type=float, default=0.3)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--seeds", type=int, default=3,
                        help="number of initial infectious cells")
    parser.add_argument("--immune", choices=["none", "random"], default="none")
    parser.add_argument("--fraction", type=float, default=0.10,
                        help="vaccination budget as a fraction of all cells")
    parser.add_argument("--rng", type=int, default=42)
    parser.add_argument("--save", action="store_true",
                        help="save the animation to figures/spread.gif")
    args = parser.parse_args()

    rng = np.random.default_rng(args.rng)

    immune_mask = None
    if args.immune == "random":
        immune_mask = random_immune_mask(args.size, args.fraction, rng)

    ca = SIRCellularAutomaton(
        size=args.size, beta=args.beta, gamma=args.gamma,
        n_initial_infected=args.seeds, immune_mask=immune_mask, rng=rng,
    )
    out = ca.run(max_steps=200, record=True)
    frames = out["frames"]

    print(f"total infected : {out['total_infected']} / {args.size**2}")
    print(f"peak infectious: {out['peak_infected']}")
    print(f"duration       : {out['steps']} steps")

    # colour map indexed by state code: S, I, R, V
    cmap = ListedColormap(["white", "#d62728", "#999999", "#1f77b4"])

    fig, ax = plt.subplots(figsize=(6, 6))
    img = ax.imshow(frames[0], cmap=cmap, vmin=0, vmax=3)
    ax.set_xticks([])
    ax.set_yticks([])
    title = ax.set_title("step 0")

    def update(frame_idx):
        img.set_data(frames[frame_idx])
        title.set_text(f"step {frame_idx}")
        return img, title

    anim = animation.FuncAnimation(
        fig, update, frames=len(frames), interval=80, blit=False, repeat=False
    )

    if args.save:
        # figures/ lives at the project root, one level up from src/
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        fig_dir = os.path.join(project_root, "figures")
        os.makedirs(fig_dir, exist_ok=True)
        suffix = args.immune
        out_path = os.path.join(fig_dir, f"spread_{suffix}.gif")
        anim.save(out_path, writer="pillow", fps=12)
        print(f"saved {out_path}")

    plt.show()


if __name__ == "__main__":
    main()
