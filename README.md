# Ebola epidemic spread and prevention: evolving an intervention budget

A spatial SEIRD+V cellular automaton of an Ebola outbreak, with a genetic
algorithm (PyGAD) that evolves how a fixed prevention budget is split across
three interventions:

- **Random vaccination**: doses spread at random before the outbreak.
- **Ring vaccination**: doses given around each case once it is detected.
- **Safe burial**: lowers how infectious the dead are.

The evolved policy is compared against random vaccination with the same budget.
In Ebola, bodies stay infectious until they are safely buried. That is why the
model includes safe burial, an Ebola-specific measure, next to vaccination.

## Setup

Requires Python 3.13 or newer.

### Option 1: pip (recommended)

```sh
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

`pip install -e .` installs the dependencies listed in `pyproject.toml`:
numpy, scipy, matplotlib, pygad and pillow.

### Option 2: uv

```sh
uv sync                          # creates .venv from uv.lock
source .venv/bin/activate        # or prefix commands with `uv run`
```

`uv sync` installs the exact versions pinned in `uv.lock`.

### Tk for the live viewer

The live PyCX viewer (`run_pycx.py`) needs Tk. The figure scripts don't need a
GUI. On macOS with Homebrew Python, install it with:

```sh
brew install python-tk@3.13
```

## Quick start

```sh
cd src
python calibrate.py              # writes results/calibration.json
python experiments.py --quick    # short smoke test of the full pipeline
python run_pycx.py               # watch an outbreak spread
```

## Reproducing the results

Run every script from `src/`. Run `calibrate.py` first, because all other
scripts read beta from `results/calibration.json`. If you use uv without
activating the environment, replace `python` with `uv run python`.

| Step | Command | Output |
| --- | --- | --- |
| 1. Calibrate beta to R0 ≈ 1.8 | `python calibrate.py` | `results/calibration.json` |
| 2. Main experiment (Moore) | `python experiments.py` | `results/ebola_ea_results_realistic_moore.json`, figures |
| 2b. Von Neumann lattice | `python experiments.py --neighbourhood von_neumann` | `..._realistic_von_neumann.json`, figures |
| 2c. Perfect-information ablation | `python experiments.py --perfect-information` | `..._perfect_information_moore.json`, figures |
| 3. GA repeated over 10 GA seeds | `python ga_repeats.py` | `results/ga_repeats_moore.json`, `figures/ea_ga_repeats_moore.png` |
| 4. Overfitting check | `python overfit_check.py` | `results/overfit_check_moore.json` |
| 5. Spatial snapshots | `python make_scenario_figures.py` | `figures/ea_pycx_*.png` |
| 6. Budget sweep figure | `python make_budget_sweep_figure.py` | `figures/ea_budget_sweep_realistic_moore.png` |

Steps 3–6 need the results from step 2. Each run of `experiments.py` produces:

- A scenario table for no intervention, random vaccination, ring vaccination
  and safe burial, at budgets of 5%, 10% and 15% of the grid, over 30 seeds.
- A GA run at the 10% budget, with its convergence history.
- A hold-out test of the random, ring and evolved policies on 30 unseen seeds.
- Paired comparisons between the policies (bootstrap confidence intervals and
  sign-flip permutation tests).

Each outbreak runs until no exposed, infectious or unburied dead cell remains.
A safety limit stops runs at 5000 days, and every results file records how many
runs hit it.

### Useful flags

| Script | Flags |
| --- | --- |
| `calibrate.py` | `--target 1.8`, `--seeds 2000` |
| `experiments.py` | `--neighbourhood {moore,von_neumann}`, `--perfect-information`, `--quick` |
| `ga_repeats.py` | `--neighbourhood`, `--runs 10`, `--procs 10`, `--plot-only` |
| `make_scenario_figures.py` | `--neighbourhood`, `--seed 2001` |
| `run_pycx.py` | `--scenario {none,random}`, `--neighbourhood`, `--budget 0.10`, `--beta`, `--seed` |
| `make_figures.py` | `--scenario {none,random,all}`, `--budget`, `--seed`, `--size`, `--no-gif` |

## Visualisation

- `python run_pycx.py --scenario random` opens a live PyCX window with
  Run, Step Once and Reset buttons.
- `python make_figures.py` saves animated GIFs and final-state PNGs to
  `figures/`. Use this when you want files to share instead of a live window.

## Model

Each cell on a 50×50 grid is one person. One time step is one day, and all
cells update at the same time. The grid edges don't wrap around.

| State | Meaning |
| --- | --- |
| S | Susceptible |
| E | Exposed: infected, not yet infectious (mean 9 days) |
| I | Infectious (mean 9 days); then dies with probability 0.70, otherwise recovers |
| R | Recovered, immune |
| D | Dead and still infectious for 3 days, unless safely buried |
| V | Vaccinated, immune |
| B | Buried, no longer infectious |

A susceptible cell is infected with probability 1 − (1 − β)^k. Here k counts
its infectious neighbours (I cells, plus D cells weighted by how infectious
bodies are). Beta is calibrated so that one case infects about 1.8 others
(R0 ≈ 1.8), the value measured in West Africa. The calibrated values are
β = 0.0246 on the Moore lattice and β = 0.0621 on the von Neumann lattice.

**Interventions.** The budget is a number of doses or cells; the main runs use
10% of the grid. Vaccines protect 90% of the time. A case is detected 4 days
after it becomes infectious, and only if it is still infectious by then. Ring
doses are capped by the budget, so a contained outbreak can leave some unused.
The perfect-information ablation removes the detection delay and makes vaccines
100% effective.

**What the GA evolves.** The genome has five genes:

- three weights that split the budget across random vaccination, ring
  vaccination and safe burial;
- the ring radius, from 1 to 5;
- the daily response intensity, from 0.2 to 1.0.

The GA never changes the disease parameters. Fitness is minus the mean number
of deaths over 12 training seeds. The GA uses a population of 24 and runs for
25 generations. Every policy is scored on the same random numbers for each seed
(common random numbers), so results can be compared seed by seed. The best
policy is then re-tested on 30 hold-out seeds it never saw.

Shared settings live in [src/config.py](src/config.py). Parameter sources are
listed in [docs/related_work.md](docs/related_work.md).

## Project layout

```text
src/
  ebola_ca.py                 SEIRD+V cellular automaton
  interventions.py            budget split, vaccination, ring, burial
  fitness.py                  scoring over seed sets (common random numbers)
  evolve_ebola.py             PyGAD setup and genome decoding
  calibrate.py                beta calibration to R0
  config.py                   shared experiment settings
  experiments.py              main experiment runner
  ga_repeats.py, overfit_check.py   robustness checks
  make_*.py, panels.py        figures
  run_pycx.py                 live PyCX viewer
results/      experiment outputs (JSON)
figures/      generated plots, snapshots and GIFs
docs/         literature sources for model parameters
paper/        LaTeX report
prototype_sir/  earlier SIR prototype, kept for reference
pycxsimulator.py  PyCX GUI framework used by the live viewer
```
