"""
Fitness / evaluation layer shared by BOTH the random baseline and the GA.

A "strategy" is just a choice of which cells to vaccinate (an immune mask).
We score a strategy by running the epidemic several times with different
random seeds and averaging the outcome, because the CA is stochastic.

Keeping this in one place guarantees the baseline and the evolved policy are
judged by exactly the same yardstick -- the fair-comparison requirement in
the brief.
"""

from __future__ import annotations

import numpy as np

from ca_model import SIRCellularAutomaton


NEIGHBOURHOOD = "moore"  # set by experiment.py; "moore" or "von_neumann"


def mask_from_indices(indices, size: int) -> np.ndarray:
    """Turn a list of flat cell indices into a size x size boolean mask."""
    flat = np.zeros(size * size, dtype=bool)
    flat[np.asarray(indices, dtype=int)] = True
    return flat.reshape(size, size)


def evaluate_strategy(
    immune_mask: np.ndarray,
    *,
    size: int,
    beta: float,
    gamma: float,
    n_initial_infected: int,
    n_seeds: int,
    base_seed: int = 0,
    metric: str = "total_infected",
    max_steps: int = 200,
) -> dict:
    """
    Run the epidemic `n_seeds` times under a fixed vaccination mask and return
    the mean and std of the chosen outcome metric.

    IMPORTANT for fairness: for a given `base_seed`, seed j is the SAME across
    every strategy we test. So two strategies face the same set of outbreaks
    (same initial infected positions, same infection draws), differing only in
    where the vaccine was placed. This is "common random numbers" and it makes
    the comparison much less noisy.
    """
    totals = np.empty(n_seeds)
    peaks = np.empty(n_seeds)

    for j in range(n_seeds):
        rng = np.random.default_rng(base_seed + j)
        ca = SIRCellularAutomaton(
            size=size, beta=beta, gamma=gamma,
            n_initial_infected=n_initial_infected,
            immune_mask=immune_mask, neighbourhood=NEIGHBOURHOOD, rng=rng,
        )
        out = ca.run(max_steps=max_steps)
        totals[j] = out["total_infected"]
        peaks[j] = out["peak_infected"]

    series = totals if metric == "total_infected" else peaks
    return {
        "mean": float(series.mean()),
        "std": float(series.std()),
        "total_infected_mean": float(totals.mean()),
        "total_infected_std": float(totals.std()),
        "peak_infected_mean": float(peaks.mean()),
        "peak_infected_std": float(peaks.std()),
    }


def random_strategy_mask(size: int, budget: int, rng) -> np.ndarray:
    """Baseline: choose `budget` cells uniformly at random to vaccinate."""
    chosen = rng.choice(size * size, size=budget, replace=False)
    return mask_from_indices(chosen, size)
