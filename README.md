# Ebola epidemic spread and prevention: evolving an intervention budget

A spatial SEIRD+V cellular automaton modelling an Ebola virus disease outbreak,
with a genetic algorithm that evolves how a fixed prevention budget is split
across three interventions (random vaccination, reactive ring vaccination, and
safe burial), compared against a random-vaccination baseline under the same
budget.

The dead stay infectious until safely buried, which is a defining feature of
Ebola transmission, so the model has a disease-specific intervention (safe
burial) alongside the generic one (vaccination).

## Layout

```
src/            model, interventions, fitness, GA, experiments, figures
results/        machine-readable experiment outputs (JSON)
figures/        generated plots and spatial snapshots
docs/           literature grounding for every cited parameter
prototype_sir/  earlier SIR prototype, kept for reference
pycxsimulator.py  the PyCX GUI framework used by the live viewer
```

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install numpy==2.5.5 matplotlib==3.11.2 pygad==3.9.2 pillow==13.0.0
```

On macOS with Homebrew Python the live PyCX GUI needs Tk
(`brew install python-tk@<version>`); the figure exporters need no GUI.

## Running

Run from `src/`. Every script takes beta from `results/calibration.json`,
so run `calibrate.py` first.

```sh
cd src

# 1. calibrate beta so the full-generation R0 of one case is 1.8
#    (Moore beta=0.0246, von Neumann beta=0.0621) -> results/calibration.json
python calibrate.py

# 2. scenario table, GA, hold-out and paired tests
#    -> results/ebola_ea_results_<info>_<neighbourhood>.json + figures/
python experiments.py                                # realistic, Moore
python experiments.py --neighbourhood von_neumann    # realistic, von Neumann
python experiments.py --perfect-information          # ablation, Moore

# 3. the GA repeated over 10 GA seeds -> results/ga_repeats_moore.json
python ga_repeats.py

# 4. paper figures that read the results files
python make_scenario_figures.py      # spatial snapshots (after step 2)
python make_budget_sweep_figure.py   # budget sweep (after step 2)

# live interactive PyCX window / shareable GIFs
python run_pycx.py --scenario random
python make_figures.py
```

Outbreaks are run until no exposed, infectious or unburied-dead cell remains
(safety limit 5000 days; each results file records how many runs reached it).

## Model

States: S (susceptible), E (exposed), I (infectious), R (recovered),
D (dead, still infectious), V (vaccinated), B (buried, inert). One step = one
day, 50x50 Moore lattice. The per-contact infection probability is calibrated
so the emergent basic reproduction number matches the West-Africa Ebola value
(R0 approx 1.8). All disease parameters and their sources are documented in
`docs/related_work.md`.

## What evolves

The genetic algorithm (PyGAD) evolves only the prevention policy: a five-gene
genome giving the budget split across the three interventions plus the ring
radius and reactive response intensity. It never touches the disease
parameters, so any improvement is a better way to spend a fixed budget against
a fixed disease. Fitness is the mean number of total deaths over a set of
outbreak seeds (common random numbers), and the evolved policy is re-evaluated
on a disjoint hold-out seed set.
