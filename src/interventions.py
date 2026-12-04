"""
Intervention layer for the Ebola SEIRD+V cellular automaton.

Every scenario, including "no intervention", is expressed as a
:class:`ReactivePolicy` and run by :func:`run_reactive`, so all scenarios go
through exactly the same code path. The disease update in ``ebola_ca.py`` is
never modified; interventions act only through

  * the starting grid (pre-outbreak random vaccination -> state V),
  * ``rel_infectious_dead`` (safe burial lowers how infectious an unsafe
    corpse is; the corpse window itself stays fixed at ``post_death_days``),
  * writing V into susceptible cells between days (reactive ring vaccination).

BUDGET
------
The budget is a number of doses/cells, ``budget_cells(size, fraction)``. A
policy's three shares (random / ring / burial) always sum to exactly the
budget (``split_budget``). The random share is spent in full before the
outbreak. The burial share is spent in full (it sets ``rel_infectious_dead``).
The ring share is a CAP: doses are only used when a case is detected and there
are susceptible cells in its ring, so a contained outbreak can finish with
ring doses unused. ``run_reactive`` reports the doses actually used.

RANDOM STREAMS
--------------
``run_reactive`` takes two generators: ``rng`` drives the disease (the CA) and
``policy_rng`` drives every intervention draw (which cells random vaccination
picks, whether each dose works). Keeping them apart means two policies scored
on the same seed see the same per-day random numbers for transmission and
disease progression (see ``fitness.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ebola_ca import EbolaCA, S, I, V

# --- Literature-grounded realism parameters (see docs/related_work.md) ------
# DETECTION_DELAY_DAYS = 4: WHO Ebola Response Team 2014 -- mean onset-to-death
#   ~7.5 d, infectious period ~9 d; cases are found late. A CHOICE within that
#   window. A case is detected only if it is still infectious 4 days after it
#   became infectious (a case that dies or recovers sooner is never detected).
# VACCINE_EFFICACY = 0.90: Henao-Restrepo et al. 2015/2017 -- trial point
#   estimate 100% with a wide CI; we adopt "very high but not certain".
DETECTION_DELAY_DAYS = 4
VACCINE_EFFICACY = 0.90


def budget_cells(size: int, fraction: float) -> int:
    """Number of grid cells a budget fraction buys (round to nearest cell)."""
    return int(round(fraction * size * size))


def random_vaccination_mask(size: int, doses: int, efficacy: float,
                            policy_rng) -> np.ndarray:
    """Pre-outbreak random vaccination.

    ``doses`` distinct cells are chosen uniformly; each dose protects its cell
    (cell starts in V) with probability ``efficacy``. All ``doses`` are spent
    whether or not they protect.
    """
    n = size * size
    doses = min(doses, n)
    flat = np.zeros(n, dtype=bool)
    flat[policy_rng.choice(n, size=doses, replace=False)] = True
    if efficacy < 1.0:
        flat &= policy_rng.random(n) < efficacy
    return flat.reshape(size, size)


def burial_rel_infectious(size: int, burial_cells: int) -> float:
    """Corpse infectiousness after spending ``burial_cells`` on safe burial.

    rel_infectious_dead = 1 - burial_cells / (size*size), clipped to [0, 1].

    This linear mapping is a MODELLING CHOICE, not a literature value: the
    budget would have to cover the whole grid to make corpses harmless, so at
    5-15% budgets it removes at most 5-15% of corpse infectiousness. Tiffany et
    al. (2017) report ~2.58 secondary cases per unsafe burial; that figure
    motivates having a corpse-transmission lever, not the slope of this map.
    """
    n = size * size
    if n <= 0:
        return 1.0
    return float(np.clip(1.0 - burial_cells / n, 0.0, 1.0))


@dataclass
class ReactivePolicy:
    """A fixed-budget policy (contains NO disease parameters).

    * ``b_random`` / ``b_ring`` / ``b_burial``: integer split of the budget.
    * ``radius``: Chebyshev ring radius around each detected case.
    * ``response_intensity``: fraction of the ring share that may be spent on
      any single day (caps one day's detection wave).
    * ``detection_delay``: days a case must have been infectious before it is
      detected.
    * ``efficacy``: probability that one dose protects its cell.
    """
    size: int
    total_budget: int
    b_random: int
    b_ring: int
    b_burial: int
    radius: int
    response_intensity: float
    detection_delay: int = DETECTION_DELAY_DAYS
    efficacy: float = VACCINE_EFFICACY

    def rel_infectious_dead(self) -> float:
        return burial_rel_infectious(self.size, self.b_burial)


def _chebyshev_ring_cells(size, centres, radius):
    """Bool mask of all cells within Chebyshev ``radius`` of any centre."""
    mask = np.zeros((size, size), dtype=bool)
    for (sr, sc) in centres:
        r0, r1 = max(0, sr - radius), min(size, sr + radius + 1)
        c0, c1 = max(0, sc - radius), min(size, sc + radius + 1)
        mask[r0:r1, c0:c1] = True
    return mask


def _nearest_first(coords, centres):
    """Sort candidate cells by Chebyshev distance to the nearest centre.

    Ties keep row-major order (stable sort), so the order is deterministic.
    """
    c = np.asarray(centres)
    d = np.max(np.abs(coords[:, None, :] - c[None, :, :]), axis=2).min(axis=1)
    return coords[np.argsort(d, kind="stable")]


def run_reactive(policy: ReactivePolicy, infection_sites, *, size, beta,
                 neighbourhood, rng, policy_rng=None, max_steps=5000,
                 record=False):
    """Run one outbreak under ``policy``.

    The index cases in ``infection_sites`` are always placed (an index case is
    already infected, so a pre-outbreak dose that lands on it is wasted).
    Each day, before the disease update:
      * every cell that has been infectious for ``detection_delay`` days and
        is still infectious becomes detected (seeded index cases included);
      * susceptible cells within ``radius`` of that day's newly detected cases
        are vaccinated nearest-first, up to ``response_intensity * b_ring``
        doses per day and while ring doses remain; each dose protects with
        probability ``efficacy``.

    Returns the usual outcome dict plus ``ring_doses_used``,
    ``hit_max_steps`` and, if ``record``, the daily ``frames`` and
    ``history``.
    """
    if policy_rng is None:
        policy_rng = rng

    immune_mask = None
    if policy.b_random > 0:
        immune_mask = random_vaccination_mask(size, policy.b_random,
                                              policy.efficacy, policy_rng)

    ca = EbolaCA(size=size, beta=beta, neighbourhood=neighbourhood,
                 n_initial_infected=0,
                 rel_infectious_dead=policy.rel_infectious_dead(),
                 immune_mask=immune_mask, rng=rng)
    for (r, c) in infection_sites:
        ca.grid[r, c] = I

    first_I_day = np.full((size, size), -1, dtype=np.int32)
    detected = np.zeros((size, size), dtype=bool)
    ring_left = policy.b_ring
    per_day_cap = (max(1, int(round(policy.response_intensity * policy.b_ring)))
                   if policy.b_ring > 0 else 0)

    history = {k: [] for k in ("S", "E", "I", "R", "D", "V", "B")}
    frames = []

    for _ in range(max_steps):
        now_I = ca.grid == I
        first_I_day[now_I & (first_I_day < 0)] = ca.step_count

        if ring_left > 0:
            detectable = now_I & ~detected & \
                (ca.step_count - first_I_day >= policy.detection_delay)
            if detectable.any():
                detected |= detectable
                centres = [(int(r), int(c)) for r, c in np.argwhere(detectable)]
                ring = _chebyshev_ring_cells(size, centres, policy.radius)
                coords = np.argwhere(ring & (ca.grid == S))
                if len(coords) > 0:
                    coords = _nearest_first(coords, centres)
                    n = min(per_day_cap, ring_left, len(coords))
                    chosen = coords[:n]
                    works = policy_rng.random(n) < policy.efficacy
                    ca.grid[chosen[works, 0], chosen[works, 1]] = V
                    ring_left -= n

        c = ca.counts()
        for key in history:
            history[key].append(c[key])
        if record:
            frames.append(ca.grid.copy())
        if ca.is_over():
            break
        ca.step()

    c = ca.counts()
    total_deaths = c["D"] + c["B"]
    out = {
        "total_deaths": total_deaths,
        "total_infected": total_deaths + c["R"],
        "peak_infectious": max(history["I"]) if history["I"] else 0,
        "steps": ca.step_count,
        "final_counts": c,
        "ring_doses_used": int(policy.b_ring - ring_left),
        "hit_max_steps": not ca.is_over(),
    }
    if record:
        out["frames"] = frames
        out["history"] = history
    return out


def split_budget(total_budget: int, weights) -> tuple[int, int, int]:
    """Largest-remainder integer split of ``total_budget`` into 3 shares.

    ``weights`` = (w_random, w_ring, w_burial). The shares always sum to
    exactly ``total_budget``.
    """
    w = np.clip(np.asarray(weights, dtype=float), 0.0, None)
    if w.sum() <= 0:
        w = np.ones(3)
    raw = w / w.sum() * total_budget
    base = np.floor(raw).astype(int)
    remainder = total_budget - int(base.sum())
    order = np.argsort(-(raw - base), kind="stable")
    for i in range(remainder):
        base[order[i % 3]] += 1
    return int(base[0]), int(base[1]), int(base[2])


def build_reactive_policy(size, total_budget, weights, radius,
                          response_intensity, *,
                          detection_delay=DETECTION_DELAY_DAYS,
                          efficacy=VACCINE_EFFICACY) -> ReactivePolicy:
    """Decode a fixed budget + weights into a :class:`ReactivePolicy`."""
    b_random, b_ring, b_burial = split_budget(total_budget, weights)
    return ReactivePolicy(
        size=size, total_budget=total_budget,
        b_random=b_random, b_ring=b_ring, b_burial=b_burial,
        radius=int(radius), response_intensity=float(response_intensity),
        detection_delay=int(detection_delay), efficacy=float(efficacy))


# Named single-lever scenarios. Information settings (detection delay,
# efficacy) are passed in so the perfect-information ablation reuses them.
SCENARIO_WEIGHTS = {
    "none": None,
    "random": [1, 0, 0],
    "ring": [0, 1, 0],
    "safe_burial": [0, 0, 1],
}


def scenario_policy(name, size, budget, *, radius, response_intensity,
                    detection_delay=DETECTION_DELAY_DAYS,
                    efficacy=VACCINE_EFFICACY) -> ReactivePolicy:
    if name == "none":
        budget, weights = 0, [1, 1, 1]
    else:
        weights = SCENARIO_WEIGHTS[name]
    return build_reactive_policy(size, budget, weights, radius,
                                 response_intensity,
                                 detection_delay=detection_delay,
                                 efficacy=efficacy)
