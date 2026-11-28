"""
Forecast two targets together
=============================

Train a small CPU XTFT on two related targets, then inspect the
output and invert each target's scaling. Three epochs keep this
example short; the figure demonstrates the multi-output API,
not a tuned model or a performance comparison.
"""

# %%
# Prepare a two-target panel
# --------------------------
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from xtft.data import (
    PanelData,
    PanelSpec,
    WindowDataset,
    add_calendar_features,
)
from xtft.nn import XTFT, TrainConfig, fit, predict

rng = np.random.default_rng(9)
torch.manual_seed(9)
dates = pd.date_range("2024-01-01", periods=150, freq="D")
frames = []
for i in range(3):
    t = np.arange(len(dates))
    wave = np.sin(2 * np.pi * t / 7)
    frames.append(
        pd.DataFrame(
            {
                "unique_id": f"site-{i}",
                "ds": dates,
                "demand": 10
                + i
                + 2 * wave
                + rng.normal(0, 0.2, len(t)),
                "load": 20
                + 2 * i
                + 3 * wave
                + rng.normal(0, 0.3, len(t)),
                "size": float(i + 1),
            }
        )
    )
frame, known = add_calendar_features(
    pd.concat(frames), features=["dayofweek"]
)
panel = PanelData.from_frame(
    frame,
    PanelSpec(
        target=("demand", "load"), static=("size",), known=known
    ),
)
val_start, test_start = (
    panel.split_index(dates[100].to_datetime64()),
    panel.split_index(dates[125].to_datetime64()),
)
panel.fit_scaling(val_start)
T, H = 21, 7
train = WindowDataset(
    panel,
    panel.origins(np.zeros(3, dtype=int), val_start, T, H, 4),
    T,
    H,
)
val = WindowDataset(
    panel, panel.origins(val_start - 1, test_start, T, H, H), T, H
)
test_index = panel.origins(test_start - 1, None, T, H, H)
test = WindowDataset(panel, test_index, T, H)

# %%
# Train and invert the target axis
# --------------------------------
quantiles = [0.1, 0.5, 0.9]
model = XTFT(
    static_input_dim=1,
    dynamic_input_dim=2,
    future_input_dim=len(known),
    output_dim=2,
    forecast_horizon=H,
    quantiles=quantiles,
    hidden_units=8,
    num_heads=2,
    instance_norm=True,
)
history = fit(
    model,
    train,
    val,
    quantiles,
    TrainConfig(
        max_epochs=3, batch_size=32, patience=2, device="cpu", seed=9
    ),
)
q = predict(model, test)
print(
    "Forecast shape (windows, horizon, targets, quantiles):", q.shape
)
assert q.shape[1:] == (H, 2, 3)
assert np.all(np.diff(q, axis=-1) >= 0)
series = test_index[:, 0]
forecast = panel.inverse_target(q, series)
observed = panel.inverse_target(
    np.stack([test[i]["y"] for i in range(len(test))]), series
)

# %%
# Each target keeps its own scale
# -------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
for output, (ax, label) in enumerate(
    zip(axes, ["Demand", "Load"], strict=True)
):
    steps = np.arange(1, H + 1)
    ax.fill_between(
        steps,
        forecast[0, :, output, 0],
        forecast[0, :, output, 2],
        color="#12a58a",
        alpha=0.2,
        label="10-90% quantiles",
    )
    ax.plot(
        steps,
        forecast[0, :, output, 1],
        color="#0f8a73",
        lw=2,
        label="Median",
    )
    ax.plot(
        steps,
        observed[0, :, output],
        "o-",
        color="#253956",
        ms=4,
        label="Observed",
    )
    ax.set(
        title=label, xlabel="Forecast horizon", ylabel="Original units"
    )
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, fontsize=8)
