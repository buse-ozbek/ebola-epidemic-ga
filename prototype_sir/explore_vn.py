"""Threshold scan for the von Neumann (4-neighbour) CA. We expect the grid to
fragment far more easily, so random vaccination should produce a big drop in
infections at modest budgets -- the regime where evolving placement can win."""
import numpy as np
from ca_model import SIRCellularAutomaton

SIZE, GAMMA, N_INITIAL = 50, 0.1, 3

def score(beta, frac, nb):
    budget = int(round(frac * SIZE * SIZE))
    rng0 = np.random.default_rng(7)
    chosen = rng0.choice(SIZE*SIZE, size=budget, replace=False) if budget else []
    mask = np.zeros(SIZE*SIZE, dtype=bool); 
    if budget: mask[chosen] = True
    mask = mask.reshape(SIZE, SIZE)
    totals = []
    for j in range(15):
        rng = np.random.default_rng(1000 + j)
        ca = SIRCellularAutomaton(size=SIZE, beta=beta, gamma=GAMMA,
            n_initial_infected=N_INITIAL, immune_mask=mask,
            neighbourhood=nb, rng=rng)
        totals.append(ca.run(200)["total_infected"])
    return np.mean(totals)

print("von Neumann (4 neighbours)")
print(f"{'beta':>5} {'none':>7} {'r10%':>7} {'r15%':>7} {'r20%':>7}")
for beta in [0.15, 0.20, 0.25, 0.30, 0.35]:
    print(f"{beta:>5.2f} {score(beta,0.0,'von_neumann'):>7.0f} "
          f"{score(beta,0.10,'von_neumann'):>7.0f} "
          f"{score(beta,0.15,'von_neumann'):>7.0f} "
          f"{score(beta,0.20,'von_neumann'):>7.0f}")
