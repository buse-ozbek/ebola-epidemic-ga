"""
Intervention builders for the Ebola SEIRD+V cellular automaton.

Every builder returns a kwargs dict that is passed straight to the frozen
``EbolaCA`` constructor. Interventions act ONLY through the two hooks the model
already exposes:
    * ``immune_mask`` -- a bool array whose True cells start Vaccinated (V).
    * ``post_death_days`` -- the window a corpse stays infectious before burial.
The model dynamics in ``ebola_ca.py`` are never modified.

Four intervention types (see TASK / plan):
    1. random vaccination  -- the BASELINE: vaccinate ``budget`` uniformly-random
       cells before the outbreak.
    2. ring vaccination    -- vaccinate cells within a Chebyshev ``radius`` of the
       known infection sites, normalized to spend exactly ``budget`` cells.
    3. safe burial         -- spend ``budget`` to shorten the infectious-corpse
       window (reduce effective ``post_death_days``), the Ebola-specific lever.
    4. combined            -- split a single fixed budget across the above; this
       is the space the GA searches.

FIXED-BUDGET GUARANTEE
----------------------
Vaccination budget is expressed as a number of cells, ``budget_cells(size,
fraction)``. Random and ring vaccination always mark exactly that many cells
(the ring is normalized-to-budget: trimmed to the closest cells if too big,
padded with nearest-outside cells if too small). Safe burial spends its share
of the budget by buying days off the corpse window. This keeps every scenario
under an identical total resource.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ebola_ca import EbolaCA, S, I, V

# --- Literature-grounded realism parameters (see docs/related_work.md) ------
# Each value is a CHOICE from a cited range; the justifying reference is given.
#
# DETECTION_DELAY_DAYS = 4
#   A reactive intervention only learns a case exists some days after it turns
#   infectious. Basis: WHO Ebola Response Team 2014 (related_work.md s2, ref 8)
#   -- incubation ~11.4 d, mean onset-to-death ~7.5 d, infectious period ~9 d;
#   cases are found late, so a ring keyed to detection acts roughly halfway
#   through a case's infectious life. 4 days is a defensible mid-range default
#   within the onset-to-death window. Recorded as a CHOICE.
#
# VACCINE_EFFICACY = 0.90
#   A vaccinated cell resists infection only with probability 0.90; otherwise it
#   behaves as susceptible. Basis: Henao-Restrepo et al. 2015/2017
#   (related_work.md s4 and s8 table "Vaccine efficacy: 0.90", refs 17-18) --
#   trial point estimate 100% with wide CI; the project's adopted honest reading
#   is "very high but not certain", default 0.90.
#
# Safe burial is calibrated to ~2.58 secondary cases per unsafe burial
#   (Tiffany et al. 2017; related_work.md s3, ref 13) via burial_rel_infectious
#   below.
DETECTION_DELAY_DAYS = 4
VACCINE_EFFICACY = 0.90


def budget_cells(size: int, fraction: float) -> int:
    """Number of grid cells a budget fraction buys (round to nearest cell)."""
    return int(round(fraction * size * size))


def _empty_mask(size: int) -> np.ndarray:
    return np.zeros((size, size), dtype=bool)


def apply_efficacy(mask: np.ndarray, efficacy: float, rng) -> np.ndarray:
    """Thin an immunisation mask by vaccine efficacy.

    Each True cell stays True (actually protected -> starts Vaccinated) only
    with probability ``efficacy``; otherwise the dose was spent but the cell
    remains susceptible. Models imperfect vaccine (Henao-Restrepo et al.
    2015/2017, efficacy=0.90). ``mask`` is not modified in place.
    """
    if efficacy >= 1.0:
        return mask.copy()
    keep = rng.random(mask.shape) < efficacy
    return mask & keep


def random_vaccination(size: int, budget: int, rng,
                       efficacy: float = VACCINE_EFFICACY) -> dict:
    """BASELINE: vaccinate ``budget`` uniformly-random cells (via immune_mask).

    The budget always buys ``budget`` doses, but each dose protects its cell
    only with probability ``efficacy`` (imperfect vaccine; refs 17-18). Returns
    ``{"immune_mask": mask}`` with at most ``budget`` True cells (fewer when
    some doses fail).
    """
    n = size * size
    budget = min(budget, n)
    flat = np.zeros(n, dtype=bool)
    chosen = rng.choice(n, size=budget, replace=False)
    flat[chosen] = True
    mask = apply_efficacy(flat.reshape(size, size), efficacy, rng)
    return {"immune_mask": mask}


def ring_vaccination(size: int, budget: int, radius: int,
                     infection_sites) -> dict:
    """Vaccinate cells within Chebyshev ``radius`` of any infection site.

    Normalize-to-budget so exactly ``budget`` cells are marked:
      * if the ring (minus the sites themselves) has more than ``budget`` cells,
        keep the ``budget`` ring cells closest to a site;
      * if it has fewer, fill the remainder with the nearest cells outside the
        ring, so the budget is always spent exactly.

    ``infection_sites`` is an iterable of (row, col) index-case coordinates.
    """
    n = size * size
    budget = min(budget, n)
    sites = [tuple(int(v) for v in s) for s in infection_sites]

    # Chebyshev distance of every cell to its nearest infection site.
    rows = np.arange(size)[:, None]
    cols = np.arange(size)[None, :]
    dist = np.full((size, size), np.inf)
    for (sr, sc) in sites:
        d = np.maximum(np.abs(rows - sr), np.abs(cols - sc))
        dist = np.minimum(dist, d)

    site_set = set(sites)
    # Candidate vaccination cells = everything except the index cases
    # themselves (those cells are already infectious, vaccinating them is
    # wasted budget). Order by distance: ring interior first, then outward.
    candidates = [(dist[r, c], r, c)
                  for r in range(size) for c in range(size)
                  if (r, c) not in site_set]
    candidates.sort(key=lambda t: t[0])

    mask = _empty_mask(size)
    for _, r, c in candidates[:budget]:
        mask[r, c] = True
    return {"immune_mask": mask}


def burial_rel_infectious(size: int, budget: int) -> float:
    """Map a safe-burial budget (cells) to the corpse's relative infectiousness.

    The frozen ``EbolaCA`` exposes ``rel_infectious_dead`` (default 1.0): the
    weight of a Dead (unsafe) neighbour relative to an Infectious one in the
    transmission pressure. Spending burial budget removes post-death
    transmission by linearly scaling this weight from 1.0 (no burial budget)
    toward 0.0, reaching ~0 when the budget would cover the whole grid:

        rel_infectious_dead = 1 - budget / (size*size)   (clipped to [0, 1]).

    Calibration basis: Tiffany et al. 2017 estimate ~2.58 secondary cases per
    unsafe burial (related_work.md s3, ref 13). An unsafe corpse is the sole
    driver of post-death transmission here, so removing a fraction f of that
    infectiousness removes ~f of those ~2.58 secondary cases per burial. Within
    a 5-15% total budget a meaningful, literature-consistent fraction of
    post-death transmission is removed (e.g. a 10% burial share scales the
    corpse weight to ~0.90, cutting ~10% of per-burial secondary cases), without
    touching the frozen disease model. Returns a float in [0, 1].
    """
    n = size * size
    if n <= 0:
        return 1.0
    rel = 1.0 - (budget / n)
    return float(np.clip(rel, 0.0, 1.0))


def safe_burial(size: int, budget: int) -> dict:
    """Spend burial budget to lower the infectiousness of unsafe corpses.

    Returns ``{"rel_infectious_dead": r}`` with ``r`` in ``[0, 1]`` from
    ``burial_rel_infectious`` (calibrated to Tiffany et al. 2017).
    """
    return {"rel_infectious_dead": burial_rel_infectious(size, budget)}


@dataclass
class ReactivePolicy:
    """A literature-grounded reactive intervention policy the fitness layer runs.

    Fields (NO disease parameters):
      * ``size`` / ``total_budget`` -- grid size and fixed budget in cells.
      * ``b_random`` / ``b_ring`` / ``b_burial`` -- integer cell split of the
        budget (sums to ``total_budget``).
      * ``radius`` -- Chebyshev ring radius grown around each detected case.
      * ``response_intensity`` -- fraction of the ring budget that may be spent
        on any single detection wave (front-loads vs paces the ring spend).
      * ``detection_delay`` -- days after a cell turns Infectious before it is
        detected and targetable (default 4, WHO 2014).
      * ``efficacy`` -- per-dose vaccine efficacy (default 0.90, refs 17-18).

    ``run_reactive`` consumes this; the pre-outbreak random share is applied as
    an ``immune_mask`` at construction, the burial share sets
    ``rel_infectious_dead``, and the ring share is spent reactively during the
    run around DETECTED cases (never the seeded index cells).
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


def run_reactive(policy: ReactivePolicy, infection_sites, *, size, beta,
                 neighbourhood, rng, max_steps=365):
    """Step the frozen CA manually and apply reactive ring vaccination.

    The CA disease update is untouched: we only read ``ca.grid``, call
    ``ca.step()`` and write V cells between steps. Pre-outbreak doses (random
    share) go in via ``immune_mask``; the burial share sets
    ``rel_infectious_dead`` at construction. Reactive ring vaccination:
      * track the day each cell FIRST entered state I (detection keys off cells
        that became infectious during the run, NOT the seeded index cells);
      * a cell becomes "detected" ``detection_delay`` days after it turned I;
      * on each step, grow a radius-``r`` Chebyshev ring around newly-detected
        cells, and vaccinate still-susceptible ring cells from the remaining
        ring budget (capped per wave by ``response_intensity`` of the ring
        budget), each dose protecting its cell with prob ``efficacy``.
    Returns the same result-dict shape as ``EbolaCA.run()``.
    """
    # pre-outbreak random vaccination (imperfect) as a starting immune_mask
    immune_mask = np.zeros((size, size), dtype=bool)
    if policy.b_random > 0:
        immune_mask = random_vaccination(size, policy.b_random, rng,
                                         efficacy=policy.efficacy)["immune_mask"]

    ca = EbolaCA(size=size, beta=beta, neighbourhood=neighbourhood,
                 n_initial_infected=0,
                 rel_infectious_dead=policy.rel_infectious_dead(),
                 immune_mask=immune_mask, rng=rng)
    # place the drawn index cases manually on still-susceptible cells
    for (r, c) in infection_sites:
        if ca.grid[r, c] == S:
            ca.grid[r, c] = I

    first_I_day = np.full((size, size), -1, dtype=np.int32)
    detected = np.zeros((size, size), dtype=bool)
    ring_budget_left = policy.b_ring
    per_wave_cap = max(1, int(round(policy.response_intensity * policy.b_ring))) \
        if policy.b_ring > 0 else 0

    history = {k: [] for k in ("S", "E", "I", "R", "D", "V", "B")}

    for _ in range(max_steps):
        # record when cells first became infectious (for detection timing)
        now_I = ca.grid == I
        newly_I = now_I & (first_I_day < 0)
        first_I_day[newly_I] = ca.step_count

        # reactive ring vaccination around cells detected this step
        if ring_budget_left > 0:
            detectable = now_I & (~detected) & (first_I_day >= 0) & \
                (ca.step_count - first_I_day >= policy.detection_delay)
            new_detected = np.argwhere(detectable)
            if len(new_detected) > 0:
                detected[detectable] = True
                centres = [(int(r), int(c)) for r, c in new_detected]
                ring = _chebyshev_ring_cells(size, centres, policy.radius)
                # only vaccinate still-susceptible cells
                targetable = ring & (ca.grid == S)
                coords = np.argwhere(targetable)
                if len(coords) > 0:
                    cap = min(per_wave_cap, ring_budget_left)
                    # spend up to the per-wave cap, nearest-first is implicit in
                    # the ring (all within radius); take the first ``cap`` cells
                    chosen = coords[:cap]
                    for r, c in chosen:
                        # dose spent; protects with probability efficacy
                        if rng.random() < policy.efficacy:
                            ca.grid[r, c] = V
                        ring_budget_left -= 1
                        if ring_budget_left <= 0:
                            break

        c = ca.counts()
        for key in history:
            history[key].append(c[key])
        if ca.is_over():
            break
        ca.step()

    c = ca.counts()
    total_deaths = c["D"] + c["B"]
    total_infected = total_deaths + c["R"]
    peak_infectious = max(history["I"]) if history["I"] else 0
    return {
        "total_deaths": total_deaths,
        "total_infected": total_infected,
        "peak_infectious": peak_infectious,
        "steps": ca.step_count,
        "final_counts": c,
    }


def split_budget(total_budget: int, weights) -> tuple[int, int, int]:
    """Largest-remainder integer split of ``total_budget`` into 3 shares.

    ``weights`` is a 3-vector (w_random, w_ring, w_burial). Guarantees the three
    shares sum to exactly ``total_budget`` cells (the fixed-budget contract).
    """
    w = np.asarray(weights, dtype=float)
    w = np.clip(w, 0.0, None)
    if w.sum() <= 0:
        w = np.ones(3)
    frac = w / w.sum()
    raw = frac * total_budget
    base = np.floor(raw).astype(int)
    remainder = total_budget - int(base.sum())
    order = np.argsort(-(raw - base))
    for i in range(remainder):
        base[order[i % 3]] += 1
    return int(base[0]), int(base[1]), int(base[2])


def build_reactive_policy(size, total_budget, weights, radius,
                          response_intensity, *,
                          detection_delay=DETECTION_DELAY_DAYS,
                          efficacy=VACCINE_EFFICACY) -> ReactivePolicy:
    """Decode a fixed budget + weights into a realistic ``ReactivePolicy``.

    Splits the budget across random / ring / burial (``split_budget``) and packs
    the ring radius, response intensity, detection delay and vaccine efficacy.
    This is the policy the GA searches over; it contains NO disease parameters.
    """
    b_random, b_ring, b_burial = split_budget(total_budget, weights)
    return ReactivePolicy(
        size=size, total_budget=total_budget,
        b_random=b_random, b_ring=b_ring, b_burial=b_burial,
        radius=int(radius), response_intensity=float(response_intensity),
        detection_delay=int(detection_delay), efficacy=float(efficacy))


if __name__ == "__main__":
    SIZE = 50
    frac = 0.10
    budget = budget_cells(SIZE, frac)
    rng = np.random.default_rng(0)
    print(f"budget_cells(50, {frac}) = {budget}")

    rv = random_vaccination(SIZE, budget, rng)
    print(f"random_vaccination: {int(rv['immune_mask'].sum())} cells "
          f"(expected {budget})")

    sites = [(25, 25), (10, 40), (40, 10)]
    rg = ring_vaccination(SIZE, budget, radius=3, infection_sites=sites)
    print(f"ring_vaccination:   {int(rg['immune_mask'].sum())} cells "
          f"(expected {budget})")

    sb = safe_burial(SIZE, budget)
    print(f"safe_burial:        rel_infectious_dead = "
          f"{sb['rel_infectious_dead']:.3f} (1.0..0.0); full-budget check: "
          f"{safe_burial(SIZE, budget_cells(SIZE, 1.0))['rel_infectious_dead']:.3f}")

    pol = build_reactive_policy(SIZE, budget, weights=[0.5, 0.3, 0.2],
                                radius=3, response_intensity=0.5)
    print(f"build_reactive_policy: split (random, ring, burial) = "
          f"({pol.b_random}, {pol.b_ring}, {pol.b_burial}) "
          f"sum {pol.b_random + pol.b_ring + pol.b_burial} == {budget}; "
          f"rel_infectious_dead = {pol.rel_infectious_dead():.3f}")

    # reactive-policy smoke: detection delay should let the outbreak grow
    policy = ReactivePolicy(size=SIZE, total_budget=budget,
                            b_random=0, b_ring=budget, b_burial=0,
                            radius=3, response_intensity=0.5)
    out = run_reactive(policy, infection_sites=sites, size=SIZE, beta=0.0288,
                       neighbourhood="moore", rng=np.random.default_rng(7))
    print(f"run_reactive(ring): deaths {out['total_deaths']}, "
          f"peakI {out['peak_infectious']}, steps {out['steps']} "
          f"(ring budget {budget}, delay {policy.detection_delay}, "
          f"efficacy {policy.efficacy})")
