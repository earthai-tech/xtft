"""
Design a rolling forecast evaluation
====================================

Use XTFT's rolling-origin helper to visualise which observations
are available at each forecast origin. Every target lies strictly
after its origin. This diagram illustrates evaluation windows,
not a fitted forecast.
"""

# %%
# Create chronological evaluation windows
# ---------------------------------------
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from xtft.data import rolling_origins

length, history, horizon = 100, 32, 12
origins = rolling_origins(length, first=55, horizon=horizon, stride=8)

# %%
# Separate available history from future targets
# ----------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.3), facecolor="#f8fbfc")
ax.set_facecolor("#f8fbfc")
for row, origin in enumerate(origins):
    start = origin - history + 1
    ax.barh(
        row,
        history,
        left=start - 0.5,
        height=0.48,
        color="#253956",
        alpha=0.85,
    )
    ax.barh(
        row,
        horizon,
        left=origin + 0.5,
        height=0.48,
        color="#12a58a",
        alpha=0.85,
    )
    ax.scatter(
        origin + 0.5,
        row,
        s=38,
        color="white",
        edgecolor="#0f8a73",
        zorder=3,
    )
    ax.text(
        origin + horizon + 2,
        row,
        f"t = {origin}",
        va="center",
        fontsize=9,
        color="#45566d",
    )
ax.set_yticks(
    np.arange(len(origins)),
    [f"Window {i + 1}" for i in range(len(origins))],
)
ax.invert_yaxis()
ax.set(
    xlabel="Time step",
    xlim=(15, 111),
    title="Evaluate forward. Keep the future separate.",
)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", alpha=0.12)
ax.set_axisbelow(True)
ax.legend(
    handles=[
        Line2D(
            [0], [0], color="#253956", lw=7, label="Observed history"
        ),
        Line2D(
            [0], [0], color="#12a58a", lw=7, label="Future targets"
        ),
    ],
    frameon=False,
    loc="upper left",
    bbox_to_anchor=(0, -0.2),
    ncol=2,
    fontsize=9,
)
fig.tight_layout()
