"""
Prepare a panel without future leakage
======================================

Assign column roles, fit scaling on training observations and
inspect a forecasting window. A deliberate level shift in the
validation period makes the training-only scaling visible.
"""

# %%
# Two series with static and known-future inputs
# ----------------------------------------------
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from xtft.data import (
    PanelData,
    PanelSpec,
    WindowDataset,
    add_calendar_features,
)

rng = np.random.default_rng(8)
dates = pd.date_range("2024-01-01", periods=140, freq="D")
frames = []
for i, level in enumerate([12.0, 24.0]):
    t = np.arange(140)
    target = (
        level
        + 2 * np.sin(2 * np.pi * t / 7)
        + rng.normal(0, 0.3, len(t))
    )
    target[100:] += 5
    frames.append(
        pd.DataFrame(
            {
                "unique_id": f"store-{i}",
                "ds": dates,
                "y": target,
                "capacity": level,
            }
        )
    )
frame, known = add_calendar_features(
    pd.concat(frames), features=["dayofweek"]
)
panel = PanelData.from_frame(
    frame, PanelSpec(static=("capacity",), known=known)
)
validation = panel.split_index(dates[100].to_datetime64())
panel.fit_scaling(validation)
print("Training mean, series 0:", panel.target[0][:100].mean())
print("Validation mean, series 0:", panel.target[0][100:].mean())

# %%
# Inspect history, future covariates and targets
# ----------------------------------------------
history, horizon = 28, 7
index = panel.origins(
    validation - 1, None, history, horizon, stride=horizon
)
dataset = WindowDataset(panel, index, history, horizon)
item = dataset[0]
print({name: value.shape for name, value in item.items()})
series, origin = index[0]
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(
    np.arange(-history + 1, 1),
    item["past"][:, 0],
    color="#253956",
    lw=2,
    marker="o",
    ms=3,
    label="Available history",
)
ax.plot(
    np.arange(1, horizon + 1),
    item["y"][:, 0],
    color="#0f8a73",
    lw=2,
    marker="o",
    ms=4,
    label="Future targets",
)
ax.axvline(0.5, color="#8b9dad", ls="--", lw=1)
ax.axvspan(0.5, horizon + 0.5, color="#12a58a", alpha=0.08)
ax.set(
    title="A window at the validation boundary",
    xlabel="Step relative to origin",
    ylabel="Target in training-scaled units",
    xlim=(-history + 1, horizon + 0.5),
)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
