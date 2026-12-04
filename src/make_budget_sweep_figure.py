"""
Budget-sweep figure for the report.

Reads the existing realistic-experiment results and plots mean total deaths
against the intervention budget fraction (5%, 10%, 15%), one line per
scenario, with std as error bars. The evolved policy was only trained at the
primary 0.10 budget, so it appears as a single marked point rather than a line.

Visualization only: nothing in the model, GA, interventions or results is
touched here.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no GUI
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
NEIGHBOURHOOD = "moore"
RESULTS_PATH = REPO_ROOT / "results" / f"ebola_ea_results_realistic_{NEIGHBOURHOOD}.json"
OUTPUT_PATH = REPO_ROOT / "figures" / f"ea_budget_sweep_realistic_{NEIGHBOURHOOD}.png"

BUDGET_KEYS = ["0.05", "0.10", "0.15"]
BUDGET_X = [5, 10, 15]  # percent, for the x-axis

# Scenarios drawn as full lines across all budgets.
LINE_SCENARIOS = ["none", "random", "ring", "safe_burial"]
SCENARIO_LABELS = {
    "none": "No intervention",
    "random": "Random vaccination",
    "ring": "Ring vaccination",
    "safe_burial": "Safe burial",
    "combined-evolved": "Evolved policy (GA, 10% only)",
}

# Okabe-Ito colourblind-friendly palette.
COLOURS = {
    "none": "#999999",        # grey
    "random": "#0072B2",      # blue
    "ring": "#009E73",        # green
    "safe_burial": "#E69F00",  # orange
    "combined-evolved": "#D55E00",  # vermillion
}
MARKERS = {
    "none": "o",
    "random": "s",
    "ring": "^",
    "safe_burial": "D",
    "combined-evolved": "*",
}


def load_table():
    with open(RESULTS_PATH) as fh:
        data = json.load(fh)
    return data["scenario_table"]


def main():
    table = load_table()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(3.4, 2.8))  # two-column width

    for scenario in LINE_SCENARIOS:
        xs, means, stds = [], [], []
        for x, key in zip(BUDGET_X, BUDGET_KEYS):
            entry = table.get(key, {}).get(scenario)
            if entry is None:
                continue
            xs.append(x)
            means.append(entry["total_deaths"]["mean"])
            stds.append(entry["total_deaths"]["std"])
        ax.errorbar(
            xs, means, yerr=stds,
            label=SCENARIO_LABELS[scenario],
            color=COLOURS[scenario],
            marker=MARKERS[scenario],
            markersize=5,
            linewidth=1.6,
            capsize=3,
            elinewidth=1.0,
        )

    # Evolved policy: GA was run only at the primary 0.10 budget, so show it
    # as a single distinct point rather than a line.
    evolved = table.get("0.10", {}).get("combined-evolved")
    if evolved is not None:
        ax.errorbar(
            [10], [evolved["total_deaths"]["mean"]],
            yerr=[evolved["total_deaths"]["std"]],
            label=SCENARIO_LABELS["combined-evolved"],
            color=COLOURS["combined-evolved"],
            marker=MARKERS["combined-evolved"],
            markersize=12,
            linestyle="none",
            capsize=3,
            elinewidth=1.0,
            markeredgecolor="black",
            markeredgewidth=0.6,
            zorder=5,
        )

    ax.set_xlabel("Intervention budget (% of grid)")
    ax.set_ylabel("Mean total deaths")
    ax.set_title("Budget sweep (realistic, Moore, 30 seeds)\n"
                 "error bars = 1 sd", fontsize=8)
    ax.set_xticks(BUDGET_X)
    ax.set_xticklabels([f"{x}%" for x in BUDGET_X])
    ax.legend(fontsize=6.5, loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.3, linewidth=0.5)

    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=300)
    plt.close(fig)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
