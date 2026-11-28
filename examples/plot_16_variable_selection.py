"""
Read variable-selection weights without overclaiming importance
===============================================================

Train XTFT on informative and nuisance inputs, then inspect the public
``return_details=True`` outputs. Selection weights describe how this
fitted network mixes its inputs. They are not causal effects, feature
importance scores, or evidence that an input improves held-out
accuracy.
This short synthetic run teaches the diagnostic API rather than a
method for selecting covariates.
"""

# %%
# Train a small model on a fully specified panel
# ----------------------------------------------
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from xtft.data import PanelData, PanelSpec, WindowDataset
from xtft.evaluation import mae
from xtft.nn import XTFT, TrainConfig, fit

SEED = 16
SCALES = (1,)

rng = np.random.default_rng(SEED)
frames = []
for series in range(3):
    t = np.arange(240)
    driver = np.sin(2 * np.pi * t / 35 + series)
    noise_input = rng.normal(size=len(t))
    plan = rng.integers(0, 2, len(t)).astype(float)
    weekly = np.sin(2 * np.pi * t / 7)
    target = 5 + series + weekly + 0.8 * driver + plan
    target += rng.normal(0, 0.2, len(t))
    frames.append(
        pd.DataFrame(
            {
                "unique_id": series,
                "ds": t,
                "y": target,
                "driver": driver,
                "noise": noise_input,
                "plan": plan,
                "week_sin": weekly,
                "week_cos": np.cos(2 * np.pi * t / 7),
                "size": float(series + 1),
                "region": float(series % 2),
            }
        )
    )
spec = PanelSpec(
    static=("size", "region"),
    past=("driver", "noise"),
    known=("plan", "week_sin", "week_cos"),
)
panel = PanelData.from_frame(pd.concat(frames), spec)
val_start, test_start = panel.split_index(160), panel.split_index(200)
panel.fit_scaling(val_start)
T, H = 28, 7
train_index = panel.origins(np.zeros(3, dtype=int), val_start, T, H, 4)
val_index = panel.origins(val_start - 1, test_start, T, H, H)
test_index = panel.origins(test_start - 1, None, T, H, H)
train = WindowDataset(panel, train_index, T, H)
val = WindowDataset(panel, val_index, T, H)
test = WindowDataset(panel, test_index, T, H)
inputs = [
    torch.from_numpy(np.stack([item[key] for item in test]))
    for key in ["static", "past", "future"]
]
quantiles = [0.1, 0.5, 0.9]
torch.manual_seed(SEED)
model = XTFT(
    2,
    3,
    3,
    H,
    hidden_units=8,
    num_heads=2,
    quantiles=quantiles,
    scales=SCALES,
    instance_norm=True,
)
model.eval()
with torch.no_grad():
    _, initial = model(*inputs, return_details=True)
fit(
    model,
    train,
    val,
    quantiles,
    TrainConfig(
        max_epochs=6,
        batch_size=32,
        patience=2,
        seed=SEED,
        device="cpu",
    ),
)
model.eval()
with torch.no_grad():
    q, details = model(*inputs, return_details=True)
q = q.numpy()
y_test = np.stack([item["y"][:, 0] for item in test])
print(
    f"Held-out median MAE in training-scaled units: "
    f"{mae(y_test, q[..., 1]):.3f}"
)
print(
    f"Train / validation / test windows: "
    f"{len(train)} / {len(val)} / {len(test)}"
)

# %%
# Align each returned axis with the actual input names
# ----------------------------------------------------
# Past selection includes past targets, observed covariates and the
# historical part of the known inputs, in that order. Future selection
# contains only the known-future columns. Static weights are per
# window.
past_names = [*spec.target, *spec.past, *spec.known]
future_names = list(spec.known)
past_weights = details["past_weights"].numpy()
future_weights = details["future_weights"].numpy()
static_weights = details["static_weights"].numpy()
assert past_weights.shape == (len(test), T, len(past_names))
assert future_weights.shape == (len(test), H, len(future_names))
for weights in [past_weights, future_weights, static_weights]:
    assert np.isfinite(weights).all()
    assert (weights >= 0).all()
    assert np.allclose(weights.sum(axis=-1), 1, atol=1e-5)

# %%
# How to read the routing diagnostics
# -----------------------------------
# **A:** mean past-selection weight over test windows, by history step.
# **B:** mean future-selection weight, by forecast horizon. Both
# maps use
# the same 0-to-1 scale; brighter cells receive more mixing weight.
# **C:** each dot is a test window's mean historical weight for one
# variable. Ranges show the minimum and maximum across windows; large
# variation means that a single global average conceals context
# changes.
#
# The ``noise`` column is independently generated. A nonzero selection
# weight for it must not be read as proof of predictive usefulness.
fig = plt.figure(figsize=(10, 7.5), layout="constrained")
grid = fig.add_gridspec(2, 2)
axes = [
    fig.add_subplot(grid[0, 0]),
    fig.add_subplot(grid[0, 1]),
    fig.add_subplot(grid[1, :]),
]
for ax, values, names, title, xlabel in [
    (
        axes[0],
        past_weights.mean(axis=0).T,
        past_names,
        "A / Historical input routing",
        "History step relative to origin",
    ),
    (
        axes[1],
        future_weights.mean(axis=0).T,
        future_names,
        "B / Known-future routing",
        "Forecast horizon",
    ),
]:
    image = ax.imshow(
        values,
        aspect="auto",
        vmin=0,
        vmax=1,
        cmap="YlGnBu",
        interpolation="nearest",
    )
    ax.set_yticks(np.arange(len(names)), names)
    ax.set(title=title, xlabel=xlabel)
axes[0].set_xticks([0, 6, 13, 20, 27], [-27, -21, -14, -7, 0])
axes[1].set_xticks(np.arange(H), np.arange(1, H + 1))
colorbar = fig.colorbar(
    image,
    ax=axes[:2],
    shrink=0.8,
    label="Selection weight (sums to 1 per step)",
)
window_weights = past_weights.mean(axis=1)
for column, name in enumerate(past_names):
    values = window_weights[:, column]
    color = "#c57850" if name == "noise" else "#0f8a73"
    axes[2].plot(
        [values.min(), values.max()],
        [column, column],
        color=color,
        alpha=0.6,
        lw=2,
    )
    axes[2].scatter(
        values,
        column + np.linspace(-0.12, 0.12, len(values)),
        color=color,
        s=18,
        alpha=0.5,
    )
    axes[2].plot(values.mean(), column, "D", color=color, ms=5)
axes[2].set_yticks(np.arange(len(past_names)), past_names)
axes[2].invert_yaxis()
axes[2].set(
    title="C / Context variation across test windows",
    xlabel="Mean historical selection weight",
    xlim=(0, 1),
)
axes[2].spines[["top", "right"]].set_visible(False)
axes[2].grid(axis="x", alpha=0.12)

# %%
# Interpret the observed weights
# ------------------------------
# Softmax distributes mass among available variables even when a
# variable
# is useless. Embeddings and subsequent layers can compensate for those
# weights, so ranking the means alone is not a valid feature-importance
# test. To assess usefulness, retrain with and without the input and
# compare matched held-out errors across multiple seeds.
means = window_weights.mean(axis=0)
for name, weight in zip(past_names, means, strict=True):
    print(f"{name}: average historical routing weight {weight:.3f}")
noise_weight = means[past_names.index("noise")]
print(
    f"Independent noise receives {noise_weight:.1%} mean weight; "
    "that is routing mass, not explained predictive information."
)
print(
    "Static routing (test-window mean):",
    dict(
        zip(
            spec.static,
            static_weights.mean(axis=0).round(3),
            strict=True,
        )
    ),
)

# %%
# Analyse the two maps together
# -----------------------------
# **Historical map:** columns are positions within a 28-step history,
# averaged over 15 test windows. Vertical colour changes show how the
# allocation between inputs varies at a particular lag. Horizontal
# bands show where one input receives similar mass over several lags.
# Averaging can conceal different patterns in individual windows;
# panel C exposes some of that variation using window-mean weights.
#
# **Future map:** columns are forecast horizons 1 through 7. Each
# column
# is a separate three-variable softmax. A change in the darkest row
# indicates a change in routing, not a change in causal importance.
# Calendar encodings are correlated with the generated weekly pattern,
# and plan values vary; their weights can redistribute across horizons.
#
# Although both maps use a 0-to-1 colourbar, they normalise different
# groups: six historical inputs versus three future inputs. A value of
# 0.6 in the future map is not evidence of three times the predictive
# contribution of a 0.2 historical weight. Static weights form a third,
# separately normalised group. The single seed and short training run
# are also insufficient to establish stability of the allocations.
strongest = int(np.argmax(means))
weakest = int(np.argmin(means))
print(
    f"In this run, the largest mean historical allocation is "
    f"{past_names[strongest]} ({means[strongest]:.1%}); "
    f"the smallest is {past_names[weakest]} ({means[weakest]:.1%})."
)
future_mean = future_weights.mean(axis=0)
for horizon, weights in enumerate(future_mean, 1):
    winner = int(np.argmax(weights))
    print(
        f"Horizon {horizon}: the largest future allocation is "
        f"{future_names[winner]} ({weights[winner]:.1%})."
    )
print(
    "Panel C ranges are observed minima and maxima over 15 windows, "
    "not confidence intervals or variation across random seeds."
)
