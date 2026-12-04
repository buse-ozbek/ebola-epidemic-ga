"""
Evolve a fixed-budget intervention policy with PyGAD to minimise mean deaths.

GENOME (policy only, NO disease parameters)
-------------------------------------------
``[w_random, w_ring, w_burial, radius_raw, response_raw]``, each gene in [0, 1].
  * the three weights are clipped to >= 0, normalised, and split into integer
    cell counts that sum to the budget (``interventions.split_budget``);
  * ``radius_raw`` -> integer ring radius in [1, 5] (rounded linear map);
  * ``response_raw`` -> response intensity in [0.2, 1.0] (linear map).

GA CONFIGURATION (PyGAD 3.9.2)
------------------------------
Tournament selection (PyGAD default K=3), 12 parents mating, uniform
crossover, random mutation of 20% of genes (1 of 5) with replacement values
drawn from the gene space, and ``keep_elitism=1`` set EXPLICITLY (it is also
PyGAD's default). With ``keep_elitism > 0`` PyGAD ignores ``keep_parents``, so
each new generation is the single best solution plus 23 offspring.

Fitness is ``-mean total deaths`` over the training seeds (PyGAD maximises).
Because the seeds are fixed, fitness is a deterministic function of the
genome, so PyGAD's reuse of the elite's cached fitness is exact.
"""

from __future__ import annotations

import numpy as np
import pygad

import interventions as iv
from fitness import evaluate

RADIUS_MIN, RADIUS_MAX = 1, 5
RESPONSE_MIN, RESPONSE_MAX = 0.2, 1.0
NUM_GENES = 5


def decode_genome(genome, size, total_budget, *,
                  detection_delay=iv.DETECTION_DELAY_DAYS,
                  efficacy=iv.VACCINE_EFFICACY):
    """Genome -> (ReactivePolicy, human-readable dict)."""
    w = np.clip(np.asarray(genome[:3], dtype=float), 0.0, None)
    if w.sum() <= 0:
        w = np.ones(3)
    radius = int(np.clip(RADIUS_MIN + round(float(genome[3])
                                            * (RADIUS_MAX - RADIUS_MIN)),
                         RADIUS_MIN, RADIUS_MAX))
    response = float(np.clip(RESPONSE_MIN + float(genome[4])
                             * (RESPONSE_MAX - RESPONSE_MIN),
                             RESPONSE_MIN, RESPONSE_MAX))
    policy = iv.build_reactive_policy(size, total_budget, w, radius, response,
                                      detection_delay=detection_delay,
                                      efficacy=efficacy)
    decoded = {
        "weights_fraction": [float(x) for x in w / w.sum()],
        "radius": radius,
        "response_intensity": response,
        "detection_delay": int(detection_delay),
        "vaccine_efficacy": float(efficacy),
        "budget_split_cells": {"random": policy.b_random, "ring": policy.b_ring,
                               "burial": policy.b_burial},
        "total_budget_cells": int(total_budget),
    }
    return policy, decoded


def run_ga(*, fraction, size, beta, neighbourhood, n_seeds, base_seed,
           num_generations, population, ga_seed, max_steps,
           detection_delay=iv.DETECTION_DELAY_DAYS,
           efficacy=iv.VACCINE_EFFICACY, verbose=True):
    """Evolve the combined policy.

    Returns a dict with the best genome, its decoded policy, its training
    score, and ``history``: the best mean training deaths in the initial
    population (index 0) and after each generation (indices 1..G).
    """
    total_budget = iv.budget_cells(size, fraction)
    history = []
    n_evals = [0]

    def fitness_func(ga_instance, solution, solution_idx):
        n_evals[0] += 1
        policy, _ = decode_genome(solution, size, total_budget,
                                  detection_delay=detection_delay,
                                  efficacy=efficacy)
        res = evaluate(policy, size=size, beta=beta,
                       neighbourhood=neighbourhood, n_seeds=n_seeds,
                       base_seed=base_seed, max_steps=max_steps)
        return -res["total_deaths"]["mean"]

    def on_generation(ga_instance):
        if not history:  # initial population, evaluated before generation 1
            history.append(-float(np.max(ga_instance.previous_generation_fitness)))
        best = -float(np.max(ga_instance.last_generation_fitness))
        history.append(best)
        if verbose:
            print(f"  [ga_seed {ga_seed}] gen {ga_instance.generations_completed:2d}:"
                  f" best mean deaths = {best:.3f}", flush=True)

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
        K_tournament=3,
        crossover_type="uniform",
        mutation_type="random",
        mutation_percent_genes=20,
        keep_elitism=1,
        random_seed=ga_seed,
        on_generation=on_generation,
        suppress_warnings=True,
    )
    ga.run()

    best_solution, best_fitness, _ = ga.best_solution(
        pop_fitness=ga.last_generation_fitness)
    _, decoded = decode_genome(best_solution, size, total_budget,
                               detection_delay=detection_delay,
                               efficacy=efficacy)
    return {"genome": [float(g) for g in best_solution],
            "decoded": decoded,
            "training_score_mean_deaths": -float(best_fitness),
            "history": history,
            "fitness_evaluations": int(n_evals[0]),
            "ga_seed": int(ga_seed),
            "pygad_version": pygad.__version__}
