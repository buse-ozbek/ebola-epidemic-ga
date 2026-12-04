"""
Shared drawing code for the three-panel Ebola visualization.

The three panels (matching the project brief's example figure):
    LEFT   : the grid at the current day, each cell coloured by its state.
    MIDDLE : line curves -- the count of each state over time (the epidemic
             curve). This is the classic "flatten the curve" view.
    RIGHT  : stacked area -- the same counts as fractions of the population,
             so you see the population composition at every day.

Colours (kept consistent everywhere in the project):
    Susceptible        green
    Exposed            yellow/orange
    Infectious         red
    Recovered          blue
    Dead (infectious)  black
    Vaccinated         purple
    Buried (safe)      grey
"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import ListedColormap

from ebola_ca import S, E, I, R, D, V, B

# state code -> colour (index must match S,E,I,R,D,V,B = 0..6)
STATE_COLOURS = {
    S: "#2ca02c",   # green   susceptible
    E: "#ff7f0e",   # orange  exposed
    I: "#d62728",   # red     infectious
    R: "#1f77b4",   # blue    recovered
    D: "#000000",   # black   dead (still infectious)
    V: "#9467bd",   # purple  vaccinated
    B: "#999999",   # grey    buried (safe)
}
STATE_ORDER = [S, E, I, R, D, V, B]
STATE_LABELS = {
    S: "Susceptible", E: "Exposed", I: "Infectious", R: "Recovered",
    D: "Dead (infectious)", V: "Vaccinated", B: "Buried (safe)",
}
GRID_CMAP = ListedColormap([STATE_COLOURS[s] for s in STATE_ORDER])


def draw_grid_panel(ax, grid, day):
    ax.clear()
    ax.imshow(grid, cmap=GRID_CMAP, vmin=0, vmax=len(STATE_ORDER) - 1)
    ax.set_title(f"Grid at day {day}")
    ax.set_xticks([]); ax.set_yticks([])


def draw_curve_panel(ax, history, day):
    ax.clear()
    days = range(len(history[list(history)[0]]))
    for s in STATE_ORDER:
        key = {S: "S", E: "E", I: "I", R: "R", D: "D", V: "V", B: "B"}[s]
        ax.plot(days, history[key], color=STATE_COLOURS[s],
                label=STATE_LABELS[s], linewidth=1.6)
    ax.set_title("Counts over time")
    ax.set_xlabel("day")
    ax.set_ylabel("number of cells")
    ax.legend(fontsize=7, loc="upper right")


def draw_stack_panel(ax, history, total):
    ax.clear()
    keys = {S: "S", E: "E", I: "I", R: "R", D: "D", V: "V", B: "B"}
    series = [np.array(history[keys[s]], dtype=float) / total * 100.0
              for s in STATE_ORDER]
    days = range(len(series[0]))
    ax.stackplot(days, *series,
                 colors=[STATE_COLOURS[s] for s in STATE_ORDER],
                 labels=[STATE_LABELS[s] for s in STATE_ORDER])
    ax.set_title("Population composition (%)")
    ax.set_xlabel("day")
    ax.set_ylabel("percent of population")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7, loc="center right")
