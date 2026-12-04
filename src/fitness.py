"""
Fitness / evaluation layer for the Ebola intervention experiments.

An intervention is expressed as CA constructor kwargs (an ``immune_mask`` and/or
a ``post_death_days``). We score it by running the outbreak ``n_seeds`` times
with common random numbers and averaging ``total_deaths`` (the objective is to
MINIMIZE deaths). Peak infectious and duration are reported too so the scenario
table has all three columns.

COMMON RANDOM NUMBERS (fair comparison)
---------------------------------------
For a given ``base_seed``, seed ``j`` uses ``np.random.default_rng(base_seed+j)``
and is the SAME across every strategy. Two strategies therefore face the same
set of outbreaks and differ only in the intervention applied. This mirrors the
contract in ``prototype_sir/fitness.py`` (reference only; not imported).

RING-FAIRNESS MECHANISM
-----------------------
A ring must be grown around the SAME index cases that the scored run infects.
The CA would normally seed its own index cases from its rng, which the ring
builder cannot see ahead of time. To keep them identical we:
  1. draw the index-case positions once, from a dedicated sub-stream of each
     seed's rng (``rng.spawn(1)[0]``), so they are reproducible and independent
     of later infection draws;
  2. pass those SAME positions to the ring builder AND place them manually on
     the grid with ``n_initial_infected=0`` (mirroring ``calibrate.py``'s known
     index-cell placement), so the ring sees exactly the index cells the scored
     run uses.
The remaining infection draws still come from the seed's rng, so outbreaks stay
identical across strategies under common random numbers.
"""

from __future__ import annotations

import numpy as np

from ebola_ca import EbolaCA, I, S

N_INITIAL_INFECTED = 3  # matches EbolaCA default


def draw_initial_sites(rng, size: int, n: int = N_INITIAL_INFECTED):
    """Draw ``n`` distinct index-case (row, col) positions from a sub-stream.

    Uses a spawned child so the index positions are independent of the infection
    draws the CA makes later. Returns a list of (row, col) tuples.
    """
    sub = rng.spawn(1)[0]
    flat = sub.choice(size * size, size=n, replace=False)
    return [(int(idx // size), int(idx % size)) for idx in flat]


def _build_ca(kwargs, infection_sites, *, size, beta, neighbourhood, rng):
    """Construct an EbolaCA with the index cases placed on known sites.

    ``n_initial_infected=0`` so the CA does not seed its own; we place the given
    sites manually (skipping any cell the immune_mask vaccinated, so a ring never
    accidentally silences its own index case).
    """
    ca = EbolaCA(size=size, beta=beta, neighbourhood=neighbourhood,
                 n_initial_infected=0, rng=rng, **kwargs)
    for (r, c) in infection_sites:
        if ca.grid[r, c] == S:
            ca.grid[r, c] = I
    return ca


def evaluate_kwargs(ca_kwargs_fn, *, size=50, beta=0.0288,
                    neighbourhood="moore", n_seeds, base_seed, max_steps=365):
    """Mean +/- std of total deaths (and peak I, duration) over common seeds.

    ``ca_kwargs_fn(rng, infection_sites)`` builds the seed-specific intervention
    under common random numbers. It may return EITHER:
      * a plain CA-kwargs ``dict`` (pre-outbreak policies: none / random /
        safe_burial) -> built with ``_build_ca`` and ``EbolaCA.run``; OR
      * a :class:`interventions.ReactivePolicy` -> run through
        ``interventions.run_reactive``, which steps the CA manually and grows
        rings around DETECTED cases (detection delay, imperfect vaccine). This
        is how ring vaccination and the evolved combined policy are scored.
    Returns a dict with mean/std for total_deaths, peak_infectious and duration
    (steps), plus ``n_seeds``.
    """
    from interventions import ReactivePolicy, run_reactive  # avoid import cycle

    deaths = np.empty(n_seeds)
    peaks = np.empty(n_seeds)
    durations = np.empty(n_seeds)

    for j in range(n_seeds):
        rng = np.random.default_rng(base_seed + j)
        sites = draw_initial_sites(rng, size)
        policy = ca_kwargs_fn(rng, sites)
        if isinstance(policy, ReactivePolicy):
            out = run_reactive(policy, sites, size=size, beta=beta,
                               neighbourhood=neighbourhood, rng=rng,
                               max_steps=max_steps)
        else:
            ca = _build_ca(policy, sites, size=size, beta=beta,
                           neighbourhood=neighbourhood, rng=rng)
            out = ca.run(max_steps=max_steps)
        deaths[j] = out["total_deaths"]
        peaks[j] = out["peak_infectious"]
        durations[j] = out["steps"]

    return {
        "total_deaths": {"mean": float(deaths.mean()),
                         "std": float(deaths.std())},
        "peak_infectious": {"mean": float(peaks.mean()),
                            "std": float(peaks.std())},
        "duration": {"mean": float(durations.mean()),
                     "std": float(durations.std())},
        "n_seeds": int(n_seeds),
    }


if __name__ == "__main__":
    import interventions as iv

    budget = iv.budget_cells(50, 0.10)

    def f_random(rng, sites):
        return iv.random_vaccination(50, budget, rng)

    def f_ring(rng, sites):
        # all budget on reactive ring (detection delay + imperfect vaccine)
        return iv.build_reactive_policy(50, budget, weights=[0, 1, 0],
                                        radius=3, response_intensity=0.5)

    print("random:", evaluate_kwargs(f_random, n_seeds=5, base_seed=2000))
    ring = evaluate_kwargs(f_ring, n_seeds=5, base_seed=2000)
    print("reactive ring:", ring)
    print(f"reactive ring mean deaths = {ring['total_deaths']['mean']:.1f} "
          f"(should be materially above the old omniscient ~2.4)")
