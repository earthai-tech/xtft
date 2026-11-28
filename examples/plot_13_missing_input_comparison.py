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
# Display the shared gaps and test errors
# ---------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
axes[0].plot(
    np.arange(-T + 1, 1),
    windows[2][0]["past"][:, 0],
    "o-",
    color="#253956",
    ms=3,
    label="Observed input",
)
axes[0].plot(
    np.arange(1, H + 1), y_test[0], "ko-", ms=3, label="Target"
)
colors = ["#0f8a73", "#c57850", "#6079aa"]
for (name, value), color in zip(
    forecasts.items(), colors, strict=True
):
    axes[0].plot(
        np.arange(1, H + 1), value[0], color=color, label=name
    )
axes[0].axvline(0.5, color="#939ba7", ls="--", lw=1)
axes[0].set(
    title="Identical missing blocks",
    xlabel="Step relative to origin",
    ylabel="Scaled target",
)
axes[0].legend(frameon=False, fontsize=7)
axes[1].barh(list(scores), list(scores.values()), color=colors)
axes[1].set(
    title="Observed targets only", xlabel="Test MAE (lower is better)"
)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
