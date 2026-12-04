"""
Sanity checks that the model behaves the way epidemiology says it should.
If these pass, the "lots of grey even with vaccination" result is a real
percolation effect, not a bug.
"""
import numpy as np
from ca_model import SIRCellularAutomaton
from fitness import evaluate_strategy, random_strategy_mask
import fitness

SIZE, GAMMA, N_INITIAL = 50, 0.1, 3


def random_eval(beta, frac, nb, n_seeds=20):
    fitness.NEIGHBOURHOOD = nb
    budget = int(round(frac * SIZE * SIZE))
    if budget == 0:
        mask = np.zeros((SIZE, SIZE), dtype=bool)
    else:
        rng = np.random.default_rng(7)
        mask = random_strategy_mask(SIZE, budget, rng)
    res = evaluate_strategy(mask, size=SIZE, beta=beta, gamma=GAMMA,
                            n_initial_infected=N_INITIAL, n_seeds=n_seeds,
                            base_seed=1000, metric="total_infected")
    return res["mean"]


print("CHECK 1: vaccinated cells never get infected")
# vaccinate a 3x3 block, surround with infection, confirm block stays immune
mask = np.zeros((SIZE, SIZE), dtype=bool)
mask[24:27, 24:27] = True
rng = np.random.default_rng(0)
ca = SIRCellularAutomaton(size=SIZE, beta=0.9, gamma=0.01,
                          n_initial_infected=50, immune_mask=mask,
                          neighbourhood="von_neumann", rng=rng)
ca.run(200)
vacc_block = ca.grid[24:27, 24:27]
print(f"  vaccinated 3x3 block states after epidemic: {np.unique(vacc_block)}"
      f"  (should be only [3] = still V)")

print("\nCHECK 2: more budget -> fewer infections (monotonic)")
fitness.NEIGHBOURHOOD = "von_neumann"
for frac in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
    print(f"  budget {int(frac*100):>2}% -> {random_eval(0.15, frac, 'von_neumann'):>7.0f} infected")

print("\nCHECK 3: higher beta -> more infections")
for beta in [0.05, 0.10, 0.15, 0.25, 0.50]:
    print(f"  beta {beta:.2f} (no vacc) -> {random_eval(beta, 0.0, 'von_neumann'):>7.0f} infected")

print("\nCHECK 4: very high budget should nearly stop the disease")
print(f"  von Neumann, beta 0.15, 60% random vacc -> "
      f"{random_eval(0.15, 0.6, 'von_neumann'):.0f} infected "
      f"(out of {int(0.4*SIZE*SIZE)} non-vaccinated cells)")
