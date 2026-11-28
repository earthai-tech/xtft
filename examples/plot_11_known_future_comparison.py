"""
Compare known-future inputs with lag-only models
================================================

Compare XTFT with ridge regressions on the same chronological windows.
One ridge model sees only past targets; the other also sees the planned
future input. The target responds linearly to that input, so the
informed
ridge is a useful, deliberately strong baseline. This small synthetic
experiment demonstrates information access, not a general model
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
# Inspect a test window and aggregate errors
# ------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
axes[0].plot(
    np.arange(1, H + 1), y_test[0], "ko-", label="Observed", ms=4
)
colors = ["#0f8a73", "#c57850", "#6079aa"]
for (name, values), color in zip(
    forecasts.items(), colors, strict=True
):
    axes[0].plot(
        np.arange(1, H + 1),
        values[0],
        "o--",
        ms=3,
        color=color,
        label=name,
    )
axes[0].set(
    title="A future plan changes the target",
    xlabel="Horizon",
    ylabel="Scaled target",
)
axes[0].legend(frameon=False, fontsize=8)
axes[1].barh(list(scores), list(scores.values()), color=colors)
axes[1].set(
    title="Same test windows, different inputs",
    xlabel="MAE (lower is better)",
)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
