"""
Check whether part of the GA's training-score gain is over-fitting to the 12
fixed training outbreaks.

In results/ga_repeats_moore.json, seven of ten GA runs evolve exactly 30
pre-outbreak random doses. Here we take GA run 2's policy (radius 4,
intensity 0.52, 5 burial cells) and vary ONLY the random share around 30
(the ring share absorbs the difference), scoring each variant on the 12
training seeds and on the 30 hold-out seeds.

Because seeds are fixed, the random-vaccination mask for a given number of
doses is the same every time a policy is scored. If 30 doses is special only
on the training seeds, the training score dips at 30 while the hold-out score
stays flat: that is over-fitting to the training realisations.

Writes results/overfit_check_moore.json.  Usage (from src/): python overfit_check.py
"""

from __future__ import annotations

import json
import os

import config as cfg
import interventions as iv
from fitness import evaluate


def main():
    nb = "moore"
    common = dict(size=cfg.SIZE, beta=cfg.beta_for(nb), neighbourhood=nb,
                  max_steps=cfg.MAX_STEPS)
    with open(os.path.join(cfg.RESULTS_DIR, "ga_repeats_moore.json")) as fh:
        run2 = json.load(fh)["runs"][2]["decoded"]
    radius, resp = run2["radius"], run2["response_intensity"]
    burial = run2["budget_split_cells"]["burial"]
    budget = run2["total_budget_cells"]

    rows = []
    for b_random in range(24, 37):
        pol = iv.ReactivePolicy(size=cfg.SIZE, total_budget=budget,
                                b_random=b_random,
                                b_ring=budget - b_random - burial,
                                b_burial=burial, radius=radius,
                                response_intensity=resp)
        tr = evaluate(pol, n_seeds=cfg.N_TRAIN, base_seed=cfg.TRAIN_BASE, **common)
        ho = evaluate(pol, n_seeds=cfg.N_HOLDOUT, base_seed=cfg.HOLDOUT_BASE, **common)
        rows.append({"b_random": b_random, "b_ring": pol.b_ring,
                     "train_mean_deaths": tr["total_deaths"]["mean"],
                     "holdout_mean_deaths": ho["total_deaths"]["mean"]})
        print(f"random {b_random:2d} ring {pol.b_ring:3d}: train "
              f"{rows[-1]['train_mean_deaths']:.3f}  holdout "
              f"{rows[-1]['holdout_mean_deaths']:.2f}")
    out = {"source_policy": "ga_repeats_moore.json runs[2] (ga_seed 2)",
           "radius": radius, "response_intensity": resp,
           "b_burial": burial, "rows": rows}
    path = os.path.join(cfg.RESULTS_DIR, "overfit_check_moore.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
