"""
SEIRD+V cellular automaton for an Ebola outbreak ("zombie outbreak" theme).

This is the core complex-systems model. Each cell on a 2-D grid is one person.
The disease is Ebola; the "zombie" framing is just a label on a real SEIRD
model in which the DEAD remain infectious until safely buried -- which is the
defining epidemiological feature of Ebola (Legrand et al. 2007; Tiffany et al.
2017). See docs/related_work.md for all cited parameters.

States (integers stored in the grid):
    S = 0  Susceptible  -- healthy, can be infected
    E = 1  Exposed      -- infected but NOT yet infectious (incubation period)
    I = 2  Infectious   -- symptomatic, infects susceptible neighbours
    R = 3  Recovered    -- survived, now immune
    D = 4  Dead         -- died AND still infectious (unsafe body) for a short
                           window, then becomes "buried" (inert)
    V = 5  Vaccinated    -- immune from the start (the prevention budget)
    B = 6  Buried        -- safely buried dead; no longer infectious (inert)

Local update rule, applied to every cell each synchronous time step
(1 step = 1 day):
    S -> E : with probability 1 - (1-beta)^k, where k = number of infectious
             neighbours. Infectious neighbours are those in state I, plus
             state D (unsafe dead) with weight rel_infectious_dead.
    E -> I : with probability 1/incubation_days per day, so the incubation
             period is geometric with mean incubation_days.
    I -> D : with probability cfr      at the moment of leaving I (dies)
    I -> R : with probability 1 - cfr  at the moment of leaving I (recovers)
             (an infectious cell leaves I with probability 1/infectious_days
             per day: a geometric infectious period with mean infectious_days)
    D -> B : exactly post_death_days after death (a fixed window). Safe
             burial does not shorten this window; it lowers
             rel_infectious_dead, the corpse's infectiousness.

The lattice has hard (non-periodic) edges: cells on the border simply have
fewer neighbours.
    R, V, B : never change.

Only the corpse window uses a timer; E and I durations are memoryless.
"""

from __future__ import annotations

import numpy as np

# State codes
S, E, I, R, D, V, B = 0, 1, 2, 3, 4, 5, 6
STATE_NAMES = {S: "Susceptible", E: "Exposed", I: "Infectious",
               R: "Recovered", D: "Dead (infectious)", V: "Vaccinated",
               B: "Buried (safe)"}


class EbolaCA:
    def __init__(
        self,
        size: int = 50,
        beta: float = 0.12,            # per-infectious-neighbour infection prob
        incubation_days: int = 9,      # mean E duration (WHO 2014: ~6-12 d)
        infectious_days: int = 9,      # mean I duration (~1-2 weeks)
        cfr: float = 0.70,             # case fatality rate (WHO 2014: ~70.8%)
        post_death_days: int = 3,      # days a corpse stays infectious if unsafe
        rel_infectious_dead: float = 1.0,  # infectiousness of a corpse vs an I
        n_initial_infected: int = 3,
        neighbourhood: str = "moore",  # "moore" (8) or "von_neumann" (4)
        immune_mask: np.ndarray | None = None,  # True cells start Vaccinated
        rng: np.random.Generator | None = None,
    ):
        self.size = size
        self.beta = beta
        self.incubation_days = incubation_days
        self.infectious_days = infectious_days
        self.cfr = cfr
        self.post_death_days = post_death_days
        self.rel_infectious_dead = rel_infectious_dead
        self.n_initial_infected = n_initial_infected
        self.neighbourhood = neighbourhood
        self.rng = rng if rng is not None else np.random.default_rng()

        # per-step recovery/death probability derived from mean duration:
        # leaving I is a geometric process with mean = infectious_days.
        self.leave_I_prob = 1.0 / infectious_days
        self.leave_E_prob = 1.0 / incubation_days

        self.grid = np.full((size, size), S, dtype=np.int8)
        self.timer = np.zeros((size, size), dtype=np.int16)  # steps in D state

        if immune_mask is not None:
            self.grid[immune_mask] = V

        self._seed_infections()
        self.step_count = 0

    def _seed_infections(self) -> None:
        """Place initial infectious cells on currently-susceptible cells."""
        if self.n_initial_infected <= 0:
            return  # consume no random numbers (keeps seed streams aligned)
        susceptible = np.argwhere(self.grid == S)
        if len(susceptible) == 0:
            return
        n = min(self.n_initial_infected, len(susceptible))
        chosen = self.rng.choice(len(susceptible), size=n, replace=False)
        for idx in chosen:
            r, c = susceptible[idx]
            self.grid[r, c] = I

    def _neighbour_offsets(self):
        if self.neighbourhood == "von_neumann":
            return [(-1, 0), (1, 0), (0, -1), (0, 1)]
        return [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                if not (dr == 0 and dc == 0)]

    def _infectious_pressure(self) -> np.ndarray:
        """
        For each cell, the effective number of infectious neighbours:
        count of I neighbours + rel_infectious_dead * count of D neighbours.
        """
        infectious_I = (self.grid == I).astype(np.float32)
        infectious_D = (self.grid == D).astype(np.float32)
        source = infectious_I + self.rel_infectious_dead * infectious_D

        counts = np.zeros_like(source)
        for dr, dc in self._neighbour_offsets():
            shifted = np.zeros_like(source)
            r_src = slice(max(0, -dr), source.shape[0] - max(0, dr))
            c_src = slice(max(0, -dc), source.shape[1] - max(0, dc))
            r_dst = slice(max(0, dr), source.shape[0] - max(0, -dr))
            c_dst = slice(max(0, dc), source.shape[1] - max(0, -dc))
            shifted[r_dst, c_dst] = source[r_src, c_src]
            counts += shifted
        return counts

    def step(self) -> None:
        """Advance the simulation by one synchronous day."""
        grid = self.grid
        draws = self.rng.random(grid.shape)

        # effective infectious neighbour count (I + weighted D)
        k = self._infectious_pressure()
        p_infect = 1.0 - (1.0 - self.beta) ** k

        is_S = grid == S
        is_E = grid == E
        is_I = grid == I
        is_D = grid == D

        new_grid = grid.copy()

        # S -> E (newly exposed)
        new_grid[is_S & (draws < p_infect)] = E

        # E -> I (incubation ends)
        leave_E = is_E & (draws < self.leave_E_prob)
        new_grid[leave_E] = I

        # I -> D or R (infectious period ends; split by CFR)
        leave_I = is_I & (draws < self.leave_I_prob)
        # second independent draw to decide death vs recovery
        death_draw = self.rng.random(grid.shape)
        dies = leave_I & (death_draw < self.cfr)
        recovers = leave_I & (death_draw >= self.cfr)
        new_grid[dies] = D
        new_grid[recovers] = R
        self.timer[dies] = 0  # start the corpse-infectious clock

        # D -> B (corpse becomes safely buried after post_death_days)
        self.timer[is_D] += 1
        buried = is_D & (self.timer >= self.post_death_days)
        new_grid[buried] = B

        self.grid = new_grid
        self.step_count += 1

    def counts(self) -> dict[str, int]:
        g = self.grid
        return {
            "S": int(np.sum(g == S)),
            "E": int(np.sum(g == E)),
            "I": int(np.sum(g == I)),
            "R": int(np.sum(g == R)),
            "D": int(np.sum(g == D)),
            "V": int(np.sum(g == V)),
            "B": int(np.sum(g == B)),
        }

    def is_over(self) -> bool:
        """Outbreak ends when nobody is Exposed, Infectious, or unsafe-Dead."""
        g = self.grid
        return not (np.any(g == E) or np.any(g == I) or np.any(g == D))

    def run(self, max_steps: int = 365, record: bool = False):
        """
        Run until the outbreak ends (or max_steps). Returns summary outcomes.
        Dead/Buried are both counted as deaths; R counts survivors of infection.
        """
        history = {k: [] for k in ("S", "E", "I", "R", "D", "V", "B")}
        frames = []

        for _ in range(max_steps):
            c = self.counts()
            for key in history:
                history[key].append(c[key])
            if record:
                frames.append(self.grid.copy())
            if self.is_over():
                break
            self.step()

        c = self.counts()
        total_deaths = c["D"] + c["B"]          # everyone who died
        total_infected = total_deaths + c["R"]  # everyone who was ever infected
        peak_infectious = max(history["I"]) if history["I"] else 0

        result = {
            "total_deaths": total_deaths,
            "total_infected": total_infected,
            "peak_infectious": peak_infectious,
            "steps": self.step_count,
            "final_counts": c,
        }
        if record:
            result["history"] = history
            result["frames"] = frames
        return result


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    ca = EbolaCA(size=50, rng=rng)
    out = ca.run(max_steps=365)
    print("Ebola outbreak, no intervention (seed 42):")
    print(f"  total infected : {out['total_infected']} / {50*50}")
    print(f"  total deaths   : {out['total_deaths']}")
    print(f"  peak infectious: {out['peak_infectious']}")
    print(f"  duration       : {out['steps']} days")
    print(f"  final counts   : {out['final_counts']}")
