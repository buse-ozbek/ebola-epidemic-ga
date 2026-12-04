"""
Evaluation layer: score a policy over a set of outbreak seeds.

COMMON RANDOM NUMBERS
---------------------
Seed ``j`` of a set with base ``b`` is ``np.random.SeedSequence(b + j)``,
split into three independent child streams:

  1. ``sites``  -- the three index-case positions;
  2. ``policy`` -- every intervention draw (which cells random vaccination
                   picks, whether each dose works);
  3. ``disease``-- the CA (exposure, incubation, death/recovery draws).

The CA consumes the same number of random numbers every day regardless of the
policy (two grid-sized draws), so on a given seed every policy sees the same
index cases AND the same per-day random numbers for transmission and disease
progression. Policies differ only in what they do, which makes per-seed
outcomes paired.
"""

from __future__ import annotations

import numpy as np

N_INITIAL_INFECTED = 3


def seed_streams(seed: int):
    """(sites_rng, policy_rng, disease_rng) for one outbreak seed."""
    s_sites, s_policy, s_disease = np.random.SeedSequence(seed).spawn(3)
    return (np.random.default_rng(s_sites), np.random.default_rng(s_policy),
            np.random.default_rng(s_disease))


def draw_initial_sites(sites_rng, size: int, n: int = N_INITIAL_INFECTED):
    """``n`` distinct index-case (row, col) positions, uniform on the grid."""
    flat = sites_rng.choice(size * size, size=n, replace=False)
    return [(int(idx // size), int(idx % size)) for idx in flat]


def run_seed(policy, seed, *, size, beta, neighbourhood, max_steps,
             record=False):
    """Run ``policy`` (a ReactivePolicy) on one outbreak seed."""
    from interventions import run_reactive  # avoid import cycle
    sites_rng, policy_rng, disease_rng = seed_streams(seed)
    sites = draw_initial_sites(sites_rng, size)
    return run_reactive(policy, sites, size=size, beta=beta,
                        neighbourhood=neighbourhood, rng=disease_rng,
                        policy_rng=policy_rng, max_steps=max_steps,
                        record=record)


def evaluate(policy, *, size, beta, neighbourhood, n_seeds, base_seed,
             max_steps):
    """Score one policy on seeds ``base_seed .. base_seed + n_seeds - 1``.

    Returns per-seed lists and summary statistics (mean, sample std).
    """
    keys = ("total_deaths", "peak_infectious", "duration", "ring_doses_used")
    per = {k: [] for k in keys}
    hit = 0
    for j in range(n_seeds):
        out = run_seed(policy, base_seed + j, size=size, beta=beta,
                       neighbourhood=neighbourhood, max_steps=max_steps)
        per["total_deaths"].append(int(out["total_deaths"]))
        per["peak_infectious"].append(int(out["peak_infectious"]))
        per["duration"].append(int(out["steps"]))
        per["ring_doses_used"].append(int(out["ring_doses_used"]))
        hit += bool(out["hit_max_steps"])
    res = {"n_seeds": int(n_seeds), "base_seed": int(base_seed),
           "runs_hit_max_steps": int(hit), "per_seed": per}
    for k in keys:
        x = np.asarray(per[k], dtype=float)
        res[k] = {"mean": float(x.mean()),
                  "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0}
    return res


def paired_comparison(a, b, *, n_boot=10_000, n_perm=100_000, seed=0):
    """Paired comparison of per-seed outcomes ``a - b`` (same seeds).

    Returns the mean difference, a percentile-bootstrap 95% CI, and a
    two-sided sign-flip permutation p-value for "mean difference = 0".
    Negative differences mean ``a`` had fewer deaths.
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    perm = np.abs((signs * d).mean(axis=1))
    p = (1 + np.sum(perm >= obs - 1e-12)) / (n_perm + 1)
    return {"mean_diff": float(d.mean()),
            "boot_ci95": [float(np.percentile(boots, 2.5)),
                          float(np.percentile(boots, 97.5))],
            "perm_p": float(p),
            "n_a_fewer": int(np.sum(d < 0)), "n_b_fewer": int(np.sum(d > 0)),
            "n_ties": int(np.sum(d == 0))}
