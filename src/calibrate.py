"""
Calibrate the per-contact infection probability beta so that the model's
EMERGENT basic reproduction number R0 matches the Ebola literature target
(R0 ~ 1.8; WHO Ebola Response Team 2014).

Why this is needed: in a cellular automaton, beta is an internal lattice
parameter with no direct real-world meaning. R0 -- the expected number of
secondary infections caused by ONE infectious individual in a fully
susceptible population -- is a measured epidemiological quantity. So we pick
beta, MEASURE the resulting R0, and tune beta until it matches 1.8.

How R0 is measured (``measure_R0``)
-----------------------------------
One infectious cell is placed in the centre of an all-susceptible grid. Every
cell it exposes is held in state E for the rest of the measurement (the E->I
transition is switched off), so no secondary case ever becomes infectious and
EVERY exposure is attributable to the index case. We run until the index case
has left I and its corpse (if it died) has left D, then count the exposed
cells. The mean over many seeds is the index case's full first generation,
i.e. R0, including its post-death (corpse) transmission.

An earlier version of this file stopped counting as soon as a second
infectious cell appeared. Because the incubation and infectious periods have
the same mean (9 days), that cut the index case's infectious life short in
most runs and underestimated R0 (beta=0.0288 gave 1.81 with the truncated
estimator but 2.20 with the full-generation one). That estimator is kept as
``measure_R0_truncated`` only so the discrepancy can be reproduced.

Running this file writes ``results/calibration.json``, which every experiment
script reads its beta from.
"""

from __future__ import annotations

import json
import os

import numpy as np

from ebola_ca import EbolaCA, E, I, D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALIBRATION_PATH = os.path.join(ROOT, "results", "calibration.json")

CALIBRATION_SEED_BASE = 10_000


def measure_R0(beta, *, size=50, neighbourhood="moore", n_seeds=2000,
               seed_base=CALIBRATION_SEED_BASE, **ca_kwargs):
    """Full-generation R0 of a single index case (live + corpse phase).

    Returns ``(mean, standard_error)`` over ``n_seeds`` independent runs. The
    seeds are the same for every beta (common random numbers), so the measured
    R0 is monotone in beta and the binary search is well behaved.
    """
    secondary = np.empty(n_seeds)
    mid = size // 2
    for j in range(n_seeds):
        rng = np.random.default_rng(seed_base + j)
        ca = EbolaCA(size=size, beta=beta, neighbourhood=neighbourhood,
                     n_initial_infected=0, rng=rng, **ca_kwargs)
        ca.leave_E_prob = 0.0          # freeze secondaries in E
        ca.grid[mid, mid] = I
        while np.any(ca.grid == I) or np.any(ca.grid == D):
            ca.step()
        secondary[j] = np.sum(ca.grid == E)
    return float(secondary.mean()), float(secondary.std(ddof=1) / np.sqrt(n_seeds))


def measure_corpse_secondaries(beta, *, size=50, neighbourhood="moore",
                               n_seeds=2000, seed_base=CALIBRATION_SEED_BASE,
                               **ca_kwargs):
    """Secondary cases caused during the CORPSE phase, per death.

    Same set-up as ``measure_R0`` (one central index case, secondaries frozen
    in E). Exposures on days when the index cell is an unsafe corpse (D) are
    attributed to the corpse. Averaged over the runs in which the index case
    died. This is the model's analogue of "secondary cases per unsafe burial"
    (Tiffany et al. 2017 estimate ~2.58).
    """
    per_death = []
    mid = size // 2
    for j in range(n_seeds):
        rng = np.random.default_rng(seed_base + j)
        ca = EbolaCA(size=size, beta=beta, neighbourhood=neighbourhood,
                     n_initial_infected=0, rng=rng, **ca_kwargs)
        ca.leave_E_prob = 0.0
        ca.grid[mid, mid] = I
        died, corpse_cases = False, 0
        while np.any(ca.grid == I) or np.any(ca.grid == D):
            index_is_corpse = ca.grid[mid, mid] == D
            before = int(np.sum(ca.grid == E))
            ca.step()
            if index_is_corpse:
                died = True
                corpse_cases += int(np.sum(ca.grid == E)) - before
        if died:
            per_death.append(corpse_cases)
    x = np.asarray(per_death, float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))), len(x)


def measure_R0_truncated(beta, *, size=50, neighbourhood="moore", n_seeds=300,
                         **ca_kwargs):
    """The ORIGINAL (biased) estimator, kept only to reproduce the discrepancy.

    It counts the index case's exposures only while at most one I and one D
    cell exist, so it stops early once the first secondary case turns
    infectious. Do not use it for calibration.
    """
    secondary = np.empty(n_seeds)
    for j in range(n_seeds):
        rng = np.random.default_rng(CALIBRATION_SEED_BASE + j)
        ca = EbolaCA(size=size, beta=beta, neighbourhood=neighbourhood,
                     n_initial_infected=0, rng=rng, **ca_kwargs)
        mid = size // 2
        ca.grid[mid, mid] = I
        exposed_count = 0
        for _ in range(400):
            before_E = ca.grid == E
            n_I = int(np.sum(ca.grid == I))
            n_D = int(np.sum(ca.grid == D))
            if n_I == 0 and n_D == 0:
                break
            ca.step()
            newly_exposed = int(np.sum((ca.grid == E) & ~before_E))
            if n_I <= 1 and n_D <= 1:
                exposed_count += newly_exposed
            else:
                break
        secondary[j] = exposed_count
    return float(secondary.mean()), float(secondary.std())


def find_beta_for_R0(target_R0=1.8, *, size=50, neighbourhood="moore",
                     n_seeds=2000, lo=0.001, hi=0.2, iterations=16,
                     **ca_kwargs):
    """Binary-search beta so that the full-generation R0 ~= target_R0."""
    best = None
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        r0, se = measure_R0(mid, size=size, neighbourhood=neighbourhood,
                            n_seeds=n_seeds, **ca_kwargs)
        best = (mid, r0, se)
        if r0 < target_R0:
            lo = mid
        else:
            hi = mid
    return best  # (beta, measured_R0, standard_error)


def load_beta(neighbourhood: str) -> float:
    """Calibrated beta for a neighbourhood, read from results/calibration.json."""
    with open(CALIBRATION_PATH) as fh:
        return float(json.load(fh)[neighbourhood]["beta"])


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--target", type=float, default=1.8)
    p.add_argument("--seeds", type=int, default=2000)
    args = p.parse_args()

    out = {"target_R0": args.target, "n_seeds": args.seeds,
           "seed_base": CALIBRATION_SEED_BASE,
           "estimator": "full first generation of one central index case; "
                        "secondaries frozen in E; live + corpse transmission"}
    # The two betas used by the first version of the study, re-measured with
    # both estimators so the paper can state the size of the old bias.
    old_beta = {"moore": 0.0288, "von_neumann": 0.0664}
    for nb in ("moore", "von_neumann"):
        beta, r0, se = find_beta_for_R0(args.target, neighbourhood=nb,
                                        n_seeds=args.seeds)
        beta = round(beta, 4)
        r0, se = measure_R0(beta, neighbourhood=nb, n_seeds=args.seeds)
        old_full, old_full_se = measure_R0(old_beta[nb], neighbourhood=nb,
                                           n_seeds=args.seeds)
        old_trunc, _ = measure_R0_truncated(old_beta[nb], neighbourhood=nb)
        corpse, corpse_se, n_deaths = measure_corpse_secondaries(
            beta, neighbourhood=nb, n_seeds=args.seeds)
        out[nb] = {"beta": beta, "R0": r0, "R0_se": se,
                   "corpse_secondaries_per_death": corpse,
                   "corpse_secondaries_per_death_se": corpse_se,
                   "corpse_runs_with_death": n_deaths,
                   "previous_beta": old_beta[nb],
                   "previous_beta_R0_full": old_full,
                   "previous_beta_R0_full_se": old_full_se,
                   "previous_beta_R0_truncated_estimator": old_trunc}
        print(f"{nb:12s}: beta={beta:.4f} -> R0={r0:.3f} +/- {se:.3f} | "
              f"old beta {old_beta[nb]} -> full {old_full:.2f}, "
              f"truncated {old_trunc:.2f} | corpse cases/death {corpse:.3f}")

    os.makedirs(os.path.dirname(CALIBRATION_PATH), exist_ok=True)
    with open(CALIBRATION_PATH, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"saved {CALIBRATION_PATH}")
