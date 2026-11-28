"""
Compare known-future inputs with lag-only models
================================================

Compare XTFT with ridge regressions on the same chronological windows.
One ridge sees only target lags; the other also sees the planned future
input. The synthetic target depends linearly on that plan, making the
informed ridge a strong baseline. This example separates information
access from model architecture; it does not establish a general
ranking.
"""

# %%
# A planned input that cannot be inferred from target lags
# --------------------------------------------------------
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from xtft.data import PanelData, PanelSpec, WindowDataset
from xtft.evaluation import mae
from xtft.nn import XTFT, TrainConfig, fit, predict

rng = np.random.default_rng(11)
frames = []
for series in range(4):
    t = np.arange(260)
    plan = rng.normal(size=len(t))
    y = 5 + series + 2 * plan + np.sin(2 * np.pi * t / 14)
    y += rng.normal(0, 0.15, len(t))
    frames.append(
        pd.DataFrame(
            {"unique_id": series, "ds": t, "y": y, "plan": plan}
        )
    )
panel = PanelData.from_frame(
    pd.concat(frames), PanelSpec(known=("plan",))
)
val_start, test_start = panel.split_index(180), panel.split_index(220)
panel.fit_scaling(val_start)
T, H = 14, 7
train = WindowDataset(
    panel,
    panel.origins(np.zeros(4, dtype=int), val_start, T, H, 3),
    T,
    H,
)
val = WindowDataset(
    panel, panel.origins(val_start - 1, test_start, T, H, H), T, H
)
test = WindowDataset(
    panel, panel.origins(test_start - 1, None, T, H, H), T, H
)

# %%
# Train all models using training windows only
# --------------------------------------------
quantiles = [0.1, 0.5, 0.9]
torch.manual_seed(11)
model = XTFT(
    0, 1, 1, H, hidden_units=8, num_heads=2, quantiles=quantiles
)
fit(
    model,
    train,
    val,
    quantiles,
    TrainConfig(
        max_epochs=8, batch_size=32, patience=3, device="cpu", seed=11
    ),
)
forecasts = {"XTFT + plan": predict(model, test)[:, :, 0, 1]}
y_train = np.stack([item["y"][:, 0] for item in train])
y_test = np.stack([item["y"][:, 0] for item in test])
for use_plan, name in [
    (False, "Ridge: lags"),
    (True, "Ridge: lags + plan"),
]:
    design = []
    for dataset in [train, test]:
        x = np.stack([item["past"][-7:, 0] for item in dataset])
        if use_plan:
            x = np.column_stack(
                [
                    x,
                    np.stack(
                        [item["future"][-H:, 0] for item in dataset]
                    ),
                ]
            )
        design.append(np.column_stack([np.ones(len(x)), x]))
    penalty = np.eye(design[0].shape[1])
    penalty[0, 0] = 0  # Do not penalise the intercept.
    weights = np.linalg.solve(
        design[0].T @ design[0] + penalty, design[0].T @ y_train
    )
    forecasts[name] = design[1] @ weights
scores = {
    name: mae(y_test, values) for name, values in forecasts.items()
}
print("Test MAE in training-scaled units:", scores)

# %%
# Read the forecast and the paired comparison
# -------------------------------------------
# **A:** observations and medians for the first test window, chosen
# before
# looking at accuracy. The planned input is random through time, so
# past
# target values cannot reveal its future realisation.
#
# **B:** each line is mean absolute error over all test windows,
# evaluated
# separately at each forecast horizon. Lower curves are better. This
# shows whether an overall score hides differences between horizons.
#
# **C:** each dot pairs the two ridge models on one identical test
# window.
# Below the diagonal means adding the future plan reduces that window's
# error. This is the most controlled comparison: the model family,
# penalty and target data are held fixed; the available inputs change.
fig = plt.figure(figsize=(10, 7.5), layout="constrained")
grid = fig.add_gridspec(2, 2)
axes = [
    fig.add_subplot(grid[0, :]),
    fig.add_subplot(grid[1, 0]),
    fig.add_subplot(grid[1, 1]),
]
steps = np.arange(1, H + 1)
axes[0].plot(steps, y_test[0], "ko-", label="Observed", ms=4)
colors = ["#0f8a73", "#c57850", "#6079aa"]
for (name, values), color in zip(
    forecasts.items(), colors, strict=True
):
    axes[0].plot(
        steps, values[0], "o--", color=color, ms=3, label=name
    )
    axes[1].plot(
        steps,
        np.abs(values - y_test).mean(axis=0),
        "o-",
        color=color,
        ms=4,
        label=name,
    )
axes[0].set(
    title="A / One fixed test window",
    xlabel="Horizon",
    ylabel="Training-scaled target",
)
axes[0].legend(frameon=False, fontsize=8, ncol=2)
axes[1].set(
    title="B / Error at each horizon",
    xlabel="Horizon",
    ylabel="MAE over all test windows",
)
axes[1].legend(frameon=False, fontsize=7)
lag_error = np.abs(forecasts["Ridge: lags"] - y_test).mean(axis=1)
plan_error = np.abs(forecasts["Ridge: lags + plan"] - y_test).mean(
    axis=1
)
limit = 1.05 * max(lag_error.max(), plan_error.max())
axes[2].plot([0, limit], [0, limit], "--", color="#939ba7", lw=1)
for series, color in enumerate(
    plt.get_cmap("viridis")(np.linspace(0.1, 0.9, 4))
):
    rows = test.index[:, 0] == series
    axes[2].scatter(
        lag_error[rows],
        plan_error[rows],
        s=32,
        color=color,
        label=f"Series {series}",
        edgecolors="white",
        linewidth=0.5,
    )
axes[2].set(
    title="C / Does future information help ridge?",
    xlabel="Lag-only ridge MAE",
    ylabel="Ridge + plan MAE",
    xlim=(0, limit),
    ylim=(0, limit),
    aspect="equal",
)
axes[2].legend(frameon=False, fontsize=7)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.12)

# %%
# Interpret information access separately from architecture
# ---------------------------------------------------------
# The informed ridge is well matched to the linear synthetic generator.
# If it beats XTFT, that is a useful result rather than a failed
# example:
# a small neural model is not automatically preferable to a suitable
# simpler baseline. XTFT's training budget here is only eight epochs.
#
# The ridge pair isolates the value of the future input more directly
# than comparing lag-only ridge with XTFT, because both architecture
# and
# information differ in that latter comparison. Windows share
# histories,
# and only one seed is used; these dots do not constitute independent
# evidence of superiority on other datasets.
best = min(scores, key=scores.get)
print(f"Lowest aggregate test MAE: {best} ({scores[best]:.3f}).")
reduction = 1 - scores["Ridge: lags + plan"] / scores["Ridge: lags"]
print(
    f"Adding the plan changes ridge's aggregate MAE by "
    f"{-100 * reduction:+.1f}% relative to lag-only ridge."
)
print(
    f"Ridge + plan improves on lag-only ridge in "
    f"{np.mean(plan_error < lag_error):.1%} of the test windows."
)
