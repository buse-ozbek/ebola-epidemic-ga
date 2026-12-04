"""
Quick diagnostic: for a RANDOM 10% vaccination, how big does the epidemic get
as we lower beta? This locates the threshold where vaccination starts to
matter, so we can pick beta values that give an interesting (non-saturated)
experiment and a dramatic grid picture.
"""
import numpy as np
from fitness import evaluate_strategy, random_strategy_mask
from evolve import budget_from_fraction

SIZE = 50
GAMMA = 0.1
N_INITIAL = 3

print(f"{'beta':>5} {'none':>8} {'rand10%':>9} {'rand15%':>9} {'rand20%':>9}")
for beta in [0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20]:
    none_res = evaluate_strategy(
        np.zeros((SIZE, SIZE), dtype=bool),
        size=SIZE, beta=beta, gamma=GAMMA, n_initial_infected=N_INITIAL,
        n_seeds=15, base_seed=1000, metric="total_infected",
    )
    row = [f"{beta:>5.2f}", f"{none_res['mean']:>8.0f}"]
    for frac in [0.10, 0.15, 0.20]:
        budget = budget_from_fraction(SIZE, frac)
        rng = np.random.default_rng(7)
        mask = random_strategy_mask(SIZE, budget, rng)
        res = evaluate_strategy(
            mask, size=SIZE, beta=beta, gamma=GAMMA,
            n_initial_infected=N_INITIAL, n_seeds=15, base_seed=1000,
            metric="total_infected",
        )
        row.append(f"{res['mean']:>9.0f}")
    print(" ".join(row))
