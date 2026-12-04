"""
Step 4: evolve WHICH cells to vaccinate, using the PyGAD genetic algorithm.

Encoding (how a candidate strategy is written as a genome)
----------------------------------------------------------
A genome is one real-valued "priority" per cell (length = size*size). To turn
a genome into an actual strategy we vaccinate the `budget` cells with the
HIGHEST priority. This "top-k" decoding has two nice properties:

  1. The budget is ALWAYS exactly `budget` cells -- it can never be violated,
     so the comparison with the random baseline is always fair.
  2. PyGAD can use ordinary real-valued mutation and crossover; the hard
     "choose exactly k" constraint is handled entirely by the decoder.

Fitness
-------
Negative mean total infected (PyGAD maximises, we want to minimise infections).
Evaluated with the shared fitness.evaluate_strategy, i.e. the SAME yardstick
as the baseline.
"""

from __future__ import annotations

import numpy as np
import pygad

from fitness import evaluate_strategy, mask_from_indices


def budget_from_fraction(size: int, fraction: float) -> int:
    return int(round(fraction * size * size))


def decode_genome(genome: np.ndarray, size: int, budget: int) -> np.ndarray:
    """Vaccinate the `budget` cells with the highest priority values."""
    top = np.argpartition(genome, -budget)[-budget:]
    return mask_from_indices(top, size)


def run_ga(
    *,
    size: int,
    beta: float,
    gamma: float,
    n_initial_infected: int,
    fraction: float,
    n_seeds: int = 20,
    base_seed: int = 1000,
    num_generations: int = 25,
    population: int = 24,
    metric: str = "total_infected",
    ga_seed: int = 0,
    verbose: bool = True,
):
    """
    Returns (best_mask, best_score, fitness_history).

    best_score is the mean metric value of the best strategy found (lower is
    better). fitness_history is the best mean-infected per generation, for the
    convergence plot.
    """
    budget = budget_from_fraction(size, fraction)
    n_genes = size * size

    history = []  # best mean-infected at each generation

    def fitness_func(ga_instance, solution, solution_idx):
        mask = decode_genome(solution, size, budget)
        res = evaluate_strategy(
            mask, size=size, beta=beta, gamma=gamma,
            n_initial_infected=n_initial_infected,
            n_seeds=n_seeds, base_seed=base_seed, metric=metric,
        )
        return -res["mean"]  # maximise negative infections

    def on_generation(ga_instance):
        best_fitness = ga_instance.best_solution()[1]
        history.append(-best_fitness)
        if verbose:
            gen = ga_instance.generations_completed
            print(f"  gen {gen:2d}: best mean {metric} = {-best_fitness:.1f}")

    ga = pygad.GA(
        num_generations=num_generations,
        num_parents_mating=population // 2,
        fitness_func=fitness_func,
        sol_per_pop=population,
        num_genes=n_genes,
        init_range_low=0.0,
        init_range_high=1.0,
        gene_space={"low": 0.0, "high": 1.0},
        parent_selection_type="tournament",
        crossover_type="uniform",
        mutation_type="random",
        mutation_percent_genes=5,
        random_seed=ga_seed,
        on_generation=on_generation,
        suppress_warnings=True,
    )

    ga.run()

    best_solution, best_fitness, _ = ga.best_solution()
    best_mask = decode_genome(best_solution, size, budget)
    best_score = -best_fitness
    return best_mask, best_score, history
