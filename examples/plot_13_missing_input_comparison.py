"""
Compare native gaps with mean-filled inputs
===========================================

Train two XTFT variants on identical masked histories: native missing
handling versus training-mean filling. Include a last-observed-value
baseline. Targets remain observed, and synthetic contiguous gaps affect
only the inputs. This is an ablation on one small panel, not a claim
about every imputation method or forecasting model.
"""

# %%
# Construct shared windows and reproducible missing blocks
# --------------------------------------------------------
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from xtft.data import PanelData, PanelSpec, WindowDataset
from xtft.evaluation import mae
from xtft.nn import XTFT, TrainConfig, fit, predict

rng = np.random.default_rng(13)
frames = []
for i in range(3):
    t = np.arange(220)
    y = (
        5
        + i
        + 2 * np.sin(2 * np.pi * t / 14)
        + rng.normal(0, 0.2, len(t))
    )
    frames.append(pd.DataFrame({"unique_id": i, "ds": t, "y": y}))
panel = PanelData.from_frame(pd.concat(frames), PanelSpec())
val_start, test_start = panel.split_index(140), panel.split_index(175)
panel.fit_scaling(val_start)
T, H = 28, 7
indices = [
    panel.origins(np.zeros(3, dtype=int), val_start, T, H, 4),
    panel.origins(val_start - 1, test_start, T, H, H),
    panel.origins(test_start - 1, None, T, H, H),
]
windows = []
for index in indices:
    dataset = WindowDataset(panel, index, T, H)
    items = []
    for item in dataset:
        item = {key: value.copy() for key, value in item.items()}
        start = int(rng.integers(3, T - 8))
        item["past"][start : start + 6, 0] = np.nan
        items.append(item)
    windows.append(items)
y_test = np.stack([item["y"][:, 0] for item in windows[2]])

# %%
# Native masks and a mean-fill ablation use the same gaps
# -------------------------------------------------------
quantiles = [0.1, 0.5, 0.9]
forecasts = {}
for native in [True, False]:
    datasets = windows
    if not native:
        datasets = [
            [
                {
                    key: np.nan_to_num(value, nan=0.0)
                    for key, value in item.items()
                }
                for item in items
            ]
            for items in windows
        ]
    torch.manual_seed(13)
    model = XTFT(
        0,
        1,
        0,
        H,
        hidden_units=8,
        num_heads=2,
        quantiles=quantiles,
        missing=native,
    )
    fit(
        model,
        datasets[0],
        datasets[1],
        quantiles,
        TrainConfig(
            max_epochs=6,
            batch_size=32,
            patience=2,
            device="cpu",
            seed=13,
        ),
    )
    label = "XTFT: native gaps" if native else "XTFT: mean-filled"
    forecasts[label] = predict(model, datasets[2])[:, :, 0, 1]
forecasts["Last observed value"] = np.stack(
    [
        np.full(
            H, item["past"][np.isfinite(item["past"][:, 0]), 0][-1]
        )
        for item in windows[2]
    ]
)
assert all(np.isfinite(value).all() for value in forecasts.values())
scores = {
    name: mae(y_test, value) for name, value in forecasts.items()
}
print("Test MAE in scaled units:", scores)

# %%
# Read the missing-data comparison
# --------------------------------
# **A:** the first test window shows the input gap and each median
# forecast. The shaded history segment is missing input, not a
# predicted
# interval. The first window is fixed in advance, not selected for fit.
#
# **B:** mean absolute error at each horizon uses every test window.
# Lower curves are better; a single average can hide horizon
# differences.
#
# **C:** each dot is one test window, with mean-filled error on the
# x-axis
# and native-gap error on the y-axis. Below the diagonal favours native
# handling; above it favours filling. Colours identify the three
# series.
# These windows share histories, so the dots are not independent
# trials.
fig = plt.figure(figsize=(10, 7.5), layout="constrained")
grid = fig.add_gridspec(2, 2)
axes = [
    fig.add_subplot(grid[0, :]),
    fig.add_subplot(grid[1, 0]),
    fig.add_subplot(grid[1, 1]),
]
colors = ["#0f8a73", "#c57850", "#6079aa"]
past = windows[2][0]["past"][:, 0]
history_steps = np.arange(-T + 1, 1)
missing_steps = history_steps[~np.isfinite(past)]
axes[0].axvspan(
    missing_steps.min() - 0.5,
    missing_steps.max() + 0.5,
    color="#c57850",
    alpha=0.12,
)
axes[0].plot(
    history_steps,
    past,
    "o-",
    color="#253956",
    ms=3,
    label="Observed history",
)
axes[0].plot(
    np.arange(1, H + 1), y_test[0], "ko-", ms=3, label="Future target"
)
for (name, values), color in zip(
    forecasts.items(), colors, strict=True
):
    axes[0].plot(
        np.arange(1, H + 1), values[0], color=color, label=name
    )
    errors = np.abs(values - y_test).mean(axis=0)
    axes[1].plot(
        np.arange(1, H + 1),
        errors,
        "o-",
        color=color,
        ms=4,
        label=name,
    )
axes[0].axvline(0.5, color="#939ba7", ls="--", lw=1)
axes[0].set(
    title="A / One fixed test window",
    xlabel="Step from origin",
    ylabel="Training-scaled target",
)
axes[0].legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
axes[1].set(
    title="B / Error across the horizon",
    xlabel="Forecast horizon",
    ylabel="MAE over all test windows",
)
axes[1].legend(frameon=False, fontsize=7)
native_error = np.abs(forecasts["XTFT: native gaps"] - y_test).mean(
    axis=1
)
filled_error = np.abs(forecasts["XTFT: mean-filled"] - y_test).mean(
    axis=1
)
limit = 1.08 * max(native_error.max(), filled_error.max())
axes[2].plot([0, limit], [0, limit], "--", color="#939ba7", lw=1)
for series in range(panel.n_series):
    rows = indices[2][:, 0] == series
    axes[2].scatter(
        filled_error[rows],
        native_error[rows],
        s=32,
        color=colors[series],
        alpha=0.8,
        label=f"Series {series}",
        edgecolors="white",
        linewidth=0.5,
    )
axes[2].set(
    title="C / Paired test-window errors",
    xlabel="Mean-filled MAE",
    ylabel="Native-gap MAE",
    xlim=(0, limit),
    ylim=(0, limit),
    aspect="equal",
)
axes[2].legend(frameon=False, fontsize=7)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.12)

# %%
# What this run actually shows
# ----------------------------
# Mean filling is a meaningful baseline: on a short, smooth synthetic
# series it can outperform a model with more missing-data machinery.
# Native handling retains a mask and a learned decay; that modelling
# capability is distinct from an unconditional accuracy advantage.
# Repeat with other seeds, gap lengths and training budgets before
# drawing a general conclusion. No imputation method is tuned here.
best = min(scores, key=scores.get)
print(
    f"Lowest aggregate test MAE in this run: {best} "
    f"({scores[best]:.3f})."
)
print(
    f"Native-gap handling has lower window MAE than mean filling in "
    f"{np.mean(native_error < filled_error):.1%} of test windows."
)
difference = scores["XTFT: native gaps"] - scores["XTFT: mean-filled"]
print(
    f"Native minus mean-filled aggregate MAE: "
    f"{difference:+.3f}; "
    "negative favours native handling."
)
