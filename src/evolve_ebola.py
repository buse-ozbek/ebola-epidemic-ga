"""
Evolve a fixed-budget intervention policy with PyGAD to minimize mean deaths.

GENOME (budget-allocation, NOT disease parameters)
--------------------------------------------------
A short real vector ``[w_random, w_ring, w_burial, radius_raw, response_raw]``,
each gene in ``[0, 1]``. The decoder:
  * normalizes ``(w_random, w_ring, w_burial)`` to sum to the total budget (in
    cells) -- this is the fixed-budget guarantee the task requires, so every
    candidate and the random baseline spend exactly the same resource;
  * maps ``radius_raw`` to an integer ring radius in ``[RADIUS_MIN, RADIUS_MAX]``
    (a larger radius spends more cells per detected case, so fewer rings are
    affordable -- the coupled trade-off the GA must balance);
  * maps ``response_raw`` to a reactive response intensity in
    ``[RESPONSE_MIN, RESPONSE_MAX]`` (the fraction of the ring budget spent on
    any single detection wave: higher front-loads the response).
It builds a realistic :class:`interventions.ReactivePolicy` (detection delay,
imperfect vaccine, burial-calibrated corpse infectiousness). The genome contains
NO beta / gamma / cfr / incubation / infectious-period or any disease parameter.

FITNESS
-------
PyGAD maximizes, so ``fitness = -mean_total_deaths`` over common random seeds
(objective = minimize deaths). ``on_generation`` records the best mean deaths
per generation for the convergence figure.

The PyGAD configuration (tournament selection, uniform crossover, random
mutation, ``suppress_warnings=True``) mirrors ``prototype_sir/evolve.py``
(reference only; not imported).
"""

from __future__ import annotations

import numpy as np
import pygad

import interventions as iv
from fitness import evaluate_kwargs

RADIUS_MIN = 1
RADIUS_MAX = 5
RESPONSE_MIN = 0.2
RESPONSE_MAX = 1.0

NUM_GENES = 5


def decode_genome(genome, size, total_budget):
    """Turn a genome into a ``ca_kwargs_fn(rng, sites)`` and its readable parts.

    ``genome`` = ``[w_random, w_ring, w_burial, radius_raw, response_raw]``.
    Returns ``(policy_fn, decoded)``. ``policy_fn`` returns a
    :class:`interventions.ReactivePolicy` (detection delay, imperfect vaccine,
    burial calibration); it does NOT depend on the seeded index cells (reactive
    ring vaccination keys off DETECTED cases inside ``run_reactive``). ``decoded``
    reports the weight fractions, ring radius, response intensity and budget
    split for recording -- NO disease parameters.
    """
    w = np.clip(np.asarray(genome[:3], dtype=float), 0.0, None)
    if w.sum() <= 0:
        w = np.ones(3)
    frac = w / w.sum()
    radius = int(RADIUS_MIN + round(float(genome[3]) * (RADIUS_MAX - RADIUS_MIN)))
    radius = int(np.clip(radius, RADIUS_MIN, RADIUS_MAX))
    response = RESPONSE_MIN + float(genome[4]) * (RESPONSE_MAX - RESPONSE_MIN)
    response = float(np.clip(response, RESPONSE_MIN, RESPONSE_MAX))

    def policy_fn(rng, sites):
        return iv.build_reactive_policy(size, total_budget, weights=w,
                                        radius=radius,
                                        response_intensity=response)

    b_random, b_ring, b_burial = iv.split_budget(total_budget, w)
    decoded = {
        "weights_fraction": [float(x) for x in frac],
        "radius": radius,
        "response_intensity": response,
        "detection_delay": int(iv.DETECTION_DELAY_DAYS),
        "vaccine_efficacy": float(iv.VACCINE_EFFICACY),
        "budget_split_cells": {"random": b_random, "ring": b_ring,
                               "burial": b_burial},
        "total_budget_cells": int(total_budget),
    }
    return policy_fn, decoded


def run_ga(*, fraction=0.10, size=50, beta=0.0288, neighbourhood="moore",
           n_seeds=12, base_seed=1000, num_generations=25, population=24,
           ga_seed=0, max_steps=365, verbose=True):
    """Evolve the combined policy. Returns (best_genome, best_policy_fn,
    best_decoded, best_score, history).

    ``best_score`` is the best mean total deaths found (lower is better).
    ``history`` is the best mean deaths per generation for the convergence plot.
    """
    total_budget = iv.budget_cells(size, fraction)
    history = []

    def fitness_func(ga_instance, solution, solution_idx):
        policy_fn, _ = decode_genome(solution, size, total_budget)
        res = evaluate_kwargs(policy_fn, size=size, beta=beta,
                              neighbourhood=neighbourhood, n_seeds=n_seeds,
                              base_seed=base_seed, max_steps=max_steps)
        return -res["total_deaths"]["mean"]

    def on_generation(ga_instance):
        best_fitness = ga_instance.best_solution()[1]
        history.append(-best_fitness)
        if verbose:
            gen = ga_instance.generations_completed
            print(f"  gen {gen:2d}: best mean deaths = {-best_fitness:.1f}")

    ga = pygad.GA(
        num_generations=num_generations,
        num_parents_mating=population // 2,
        fitness_func=fitness_func,
        sol_per_pop=population,
        num_genes=NUM_GENES,
        init_range_low=0.0,
        init_range_high=1.0,
        gene_space={"low": 0.0, "high": 1.0},
        parent_selection_type="tournament",
        crossover_type="uniform",
        mutation_type="random",
        mutation_percent_genes=20,  # ~1 of 5 genes per genome
        random_seed=ga_seed,
        on_generation=on_generation,
        suppress_warnings=True,
    )
    ga.run()

    best_solution, best_fitness, _ = ga.best_solution()
    best_policy_fn, best_decoded = decode_genome(best_solution, size,
                                                 total_budget)
    best_score = -float(best_fitness)
    return (np.asarray(best_solution, dtype=float), best_policy_fn,
            best_decoded, best_score, history)


def evaluate_policy_on_seeds(policy_fn, *, n_seeds, base_seed, size=50,
                             beta=0.0288, neighbourhood="moore", max_steps=365):
    """Score an evolved policy on a (hold-out) seed set via common random seeds."""
    return evaluate_kwargs(policy_fn, size=size, beta=beta,
                           neighbourhood=neighbourhood, n_seeds=n_seeds,
                           base_seed=base_seed, max_steps=max_steps)


if __name__ == "__main__":
    genome, policy_fn, decoded, score, history = run_ga(
        num_generations=3, population=8, n_seeds=4, verbose=True)
    print(f"best decoded: {decoded}")
    print(f"best_score (mean deaths) = {score:.1f}")
    print(f"history (len {len(history)}): {history}")
