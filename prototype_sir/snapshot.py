"""Save a side-by-side PNG of the final epidemic state (no intervention vs
random 10% vaccination) so we can eyeball the spread without opening a GIF."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from ca_model import SIRCellularAutomaton
from animate import random_immune_mask

cmap = ListedColormap(["white", "#d62728", "#999999", "#1f77b4"])

fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))

# no intervention
rng = np.random.default_rng(42)
ca = SIRCellularAutomaton(size=50, beta=0.3, gamma=0.1, n_initial_infected=3, rng=rng)
out = ca.run(max_steps=200)
axes[0].imshow(ca.grid, cmap=cmap, vmin=0, vmax=3)
axes[0].set_title(f"No intervention\n{out['total_infected']}/2500 infected")

# random 10% vaccination
rng = np.random.default_rng(42)
mask = random_immune_mask(50, 0.10, rng)
ca = SIRCellularAutomaton(size=50, beta=0.3, gamma=0.1, n_initial_infected=3,
                          immune_mask=mask, rng=rng)
out = ca.run(max_steps=200)
axes[1].imshow(ca.grid, cmap=cmap, vmin=0, vmax=3)
axes[1].set_title(f"Random 10% vaccination\n{out['total_infected']}/2500 infected")

for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])

fig.suptitle("white=S  red=I  grey=R (was infected)  blue=V (vaccinated)")
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path = os.path.join(project_root, "figures", "final_state_comparison.png")
fig.tight_layout()
fig.savefig(path, dpi=110)
print("saved", path)
