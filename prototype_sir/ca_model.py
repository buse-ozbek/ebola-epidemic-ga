"""
SIR epidemic on a 2D cellular automaton (CA).

This is the core complex-systems model for the project. It is deliberately
self-contained and library-light (only NumPy) so every rule is explicit and
can be explained in the report.

States (stored as small integers in a grid):
    S = 0  Susceptible  -- healthy, can be infected
    I = 1  Infectious   -- can infect susceptible neighbours
    R = 2  Recovered    -- immune, cannot be infected and cannot infect
    V = 3  Vaccinated   -- immune from the start (same behaviour as R, but we
                           keep a separate label so we can SEE where the
                           intervention budget was spent)

Local update rule (applied to every cell, every time step, synchronously):
    - A Susceptible cell becomes Infectious with probability
          1 - (1 - beta) ** k
      where k is the number of Infectious neighbours. This is the standard
      "each infectious neighbour independently tries to infect me with
      probability beta" rule.
    - An Infectious cell recovers with probability gamma each step
      (so the mean infectious period is 1/gamma steps).
    - Recovered and Vaccinated cells never change.

Neighbourhood: Moore (the 8 surrounding cells). Boundaries do not wrap
(a cell on the edge simply has fewer neighbours).
"""

from __future__ import annotations

import numpy as np

# State codes
S, I, R, V = 0, 1, 2, 3


class SIRCellularAutomaton:
    def __init__(
        self,
        size: int = 50,
        beta: float = 0.3,
        gamma: float = 0.1,
        n_initial_infected: int = 3,
        immune_mask: np.ndarray | None = None,
        neighbourhood: str = "moore",
        rng: np.random.Generator | None = None,
    ):
        """
        size              : grid is size x size cells
        beta              : per-neighbour infection probability
        gamma             : per-step recovery probability (mean infectious
                            period = 1/gamma steps)
        n_initial_infected: number of randomly placed initial infectious seeds
        immune_mask       : optional boolean grid; True cells start Vaccinated
                            (this is where the prevention budget is spent)
        rng               : NumPy random generator (pass one for reproducible
                            runs; different seeds give different outbreaks)
        """
        self.size = size
        self.beta = beta
        self.gamma = gamma
        self.n_initial_infected = n_initial_infected
        self.neighbourhood = neighbourhood  # "moore" (8) or "von_neumann" (4)
        self.rng = rng if rng is not None else np.random.default_rng()

        # grid of states
        self.grid = np.full((size, size), S, dtype=np.int8)

        # place vaccinated cells first (the intervention)
        if immune_mask is not None:
            self.grid[immune_mask] = V

        self._seed_infections()

        self.step_count = 0

    def _seed_infections(self) -> None:
        """Place initial infectious cells on currently-susceptible cells."""
        susceptible_cells = np.argwhere(self.grid == S)
        if len(susceptible_cells) == 0:
            return
        n = min(self.n_initial_infected, len(susceptible_cells))
        chosen = self.rng.choice(len(susceptible_cells), size=n, replace=False)
        for idx in chosen:
            r, c = susceptible_cells[idx]
            self.grid[r, c] = I

    def _neighbour_offsets(self):
        """Return the (dr, dc) offsets for the chosen neighbourhood."""
        if self.neighbourhood == "von_neumann":
            return [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 4 neighbours
        # Moore: all 8 surrounding cells
        return [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                if not (dr == 0 and dc == 0)]

    def _infectious_neighbour_count(self) -> np.ndarray:
        """
        For every cell, count how many of its neighbours are Infectious
        (Moore = 8, von Neumann = 4). Done with array shifts so it is fast
        and vectorised.
        """
        infectious = (self.grid == I).astype(np.int16)
        counts = np.zeros_like(infectious)
        for dr, dc in self._neighbour_offsets():
            if True:
                shifted = np.zeros_like(infectious)
                # source and destination slices for a shift by (dr, dc)
                r_src = slice(max(0, -dr), infectious.shape[0] - max(0, dr))
                c_src = slice(max(0, -dc), infectious.shape[1] - max(0, dc))
                r_dst = slice(max(0, dr), infectious.shape[0] - max(0, -dr))
                c_dst = slice(max(0, dc), infectious.shape[1] - max(0, -dc))
                shifted[r_dst, c_dst] = infectious[r_src, c_src]
                counts += shifted
        return counts

    def step(self) -> None:
        """Advance the simulation by one synchronous time step."""
        k = self._infectious_neighbour_count()

        # probability a susceptible cell gets infected this step
        p_infect = 1.0 - (1.0 - self.beta) ** k

        is_S = self.grid == S
        is_I = self.grid == I

        draws = self.rng.random(self.grid.shape)

        new_infections = is_S & (draws < p_infect)
        recoveries = is_I & (draws < self.gamma)

        new_grid = self.grid.copy()
        new_grid[new_infections] = I
        new_grid[recoveries] = R
        self.grid = new_grid
        self.step_count += 1

    def counts(self) -> dict[str, int]:
        """Current number of cells in each state."""
        return {
            "S": int(np.sum(self.grid == S)),
            "I": int(np.sum(self.grid == I)),
            "R": int(np.sum(self.grid == R)),
            "V": int(np.sum(self.grid == V)),
        }

    def is_over(self) -> bool:
        """The epidemic is finished once no cell is Infectious."""
        return not np.any(self.grid == I)

    def run(self, max_steps: int = 200, record: bool = False):
        """
        Run until no infectious cells remain (or max_steps reached).

        Returns a dict with summary outcomes. If record=True, also returns
        the per-step S/I/R/V history and the list of grid snapshots (used
        for animation / figures).
        """
        history = {"S": [], "I": [], "R": [], "V": []}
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
        # "total infected" = everyone who was ever infected = R at the end
        # (vaccinated cells are NOT counted as infections)
        total_infected = c["R"]
        peak_infected = max(history["I"]) if history["I"] else 0

        result = {
            "total_infected": total_infected,
            "peak_infected": peak_infected,
            "steps": self.step_count,
            "final_counts": c,
        }
        if record:
            result["history"] = history
            result["frames"] = frames
        return result


if __name__ == "__main__":
    # Quick sanity check: run one epidemic with no intervention and print
    # how it went. (No plotting here; see animate.py for the visual.)
    rng = np.random.default_rng(42)
    ca = SIRCellularAutomaton(size=50, beta=0.3, gamma=0.1,
                              n_initial_infected=3, rng=rng)
    out = ca.run(max_steps=200)
    print("No-intervention epidemic (seed 42):")
    print(f"  total infected : {out['total_infected']} / {50*50}")
    print(f"  peak infectious: {out['peak_infected']}")
    print(f"  duration       : {out['steps']} steps")
