"""
Inspect learned attention recency windows
=========================================

Read XTFT's learned local and cross-scale recency parameters before
and after a short training run. Convert local window lengths into the
original time units and visualise the exponential recency factor.
These factors are not the realised attention weights: attention also
depends on query-key content and softmax normalisation.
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

SEED = 17
SCALES = (1, 2, 4)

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
# Convert every local window into the original time units
# -------------------------------------------------------
# Local attention uses steps of its own resolution: a window of eight
# coarse tokens at scale four corresponds to 32 original steps.
# Cross-scale windows are already expressed in original time units.
# Initial outputs were captured in evaluation mode before any fitting.
local_before = np.stack(
    [value.numpy() for value in initial["local_windows"]]
)
local_after = np.stack(
    [value.numpy() for value in details["local_windows"]]
)
before = local_before * np.asarray(SCALES)[:, None]
after = local_after * np.asarray(SCALES)[:, None]
cross_before = initial["cross_windows"].numpy()
cross_after = details["cross_windows"].numpy()
assert before.shape == after.shape == (len(SCALES), 2)
assert (after > 0).all() and np.isfinite(after).all()

# %%
# How to read window parameters and their decay factors
# -----------------------------------------------------
# **A:** lines connect each head's initial window to its fitted value.
# The x-axis is logarithmic because heads begin at different time
# scales.
# Movement is parameter learning, not a statistical confidence
# interval.
#
# **B:** ``exp(-lag/window)`` for the finest local resolution, with
# dashed
# initial and solid fitted curves. At one window length, the multiplier
# is exp(-1). Longer windows impose a slower recency penalty.
#
# **C:** the same multiplier for the decoder-to-history recency
# windows.
# These positive curves do not override causal masking or prove that
# the
# network actually attends to a particular lag on a specific input.
fig = plt.figure(figsize=(10, 7.5), layout="constrained")
grid = fig.add_gridspec(2, 2)
axes = [
    fig.add_subplot(grid[0, :]),
    fig.add_subplot(grid[1, 0]),
    fig.add_subplot(grid[1, 1]),
]
labels = []
colors = ["#0f8a73", "#c57850"]
for scale_index, scale in enumerate(SCALES):
    for head in range(2):
        row = scale_index * 2 + head
        axes[0].plot(
            [before[scale_index, head], after[scale_index, head]],
            [row, row],
            color=colors[head],
            lw=2,
        )
        axes[0].plot(
            before[scale_index, head],
            row,
            "o",
            ms=7,
            markerfacecolor="white",
            markeredgecolor=colors[head],
        )
        axes[0].plot(
            after[scale_index, head],
            row,
            "D",
            ms=5,
            color=colors[head],
        )
        change = 100 * (
            after[scale_index, head] / before[scale_index, head] - 1
        )
        axes[0].annotate(
            f"{change:+.2f}%",
            (after[scale_index, head], row),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=colors[head],
        )
        labels.append(f"Scale {scale}, head {head + 1}")
axes[0].set_yticks(np.arange(len(labels)), labels, fontsize=8)
axes[0].invert_yaxis()
axes[0].set(
    xscale="log",
    xlim=(0.8, 48),
    title="A / Local windows: circle = initial, diamond = fitted",
    xlabel="Effective window in original time steps (log scale)",
)
lags = np.linspace(0, T - 1, 150)
for head, color in enumerate(colors):
    for ax, original, fitted in [
        (axes[1], before[0], after[0]),
        (axes[2], cross_before, cross_after),
    ]:
        ax.plot(
            lags,
            np.exp(-lags / original[head]),
            "--",
            color=color,
            alpha=0.5,
            lw=1,
        )
        ax.plot(
            lags,
            np.exp(-lags / fitted[head]),
            color=color,
            lw=2,
            label=f"Fitted head {head + 1}",
        )
for ax, title in [
    (axes[1], "B / Finest-scale local recency"),
    (axes[2], "C / Decoder-to-history recency"),
]:
    ax.axhline(np.exp(-1), color="#939ba7", ls=":", lw=1)
    ax.set(
        title=title,
        xlabel="Lag in original time steps",
        ylabel="Relative recency multiplier",
        ylim=(0, 1.05),
    )
    ax.legend(frameon=False, fontsize=8)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.12)

# %%
# Interpret the size and movement of the windows
# ----------------------------------------------
# Small changes are plausible after six epochs and should not be
# inflated
# into evidence of long-range dependence. Windows longer than the
# actual
# history do not create additional observations; they merely weaken the
# recency penalty over the available tokens. A learned recency
# length is
# not a dominant seasonal period and is not a forecast uncertainty
# band.
for scale, old, new in zip(SCALES, before, after, strict=True):
    print(
        f"Scale {scale}: initial windows {old.round(3)} -> "
        f"fitted {new.round(3)} original steps"
    )
print("Cross-scale fitted windows:", cross_after.round(3))
print("Displayed curves isolate the recency bias, not full attention.")

# %%
# Analyse the apparent separation between heads
# ---------------------------------------------
# The wide horizontal separation in panel A mostly exists before
# fitting: heads are initialised at different recency lengths, and
# multiplying by the scale spreads them further in original units.
# The percentages beside the fitted diamonds quantify the actual
# training update. Nearly overlapping circles and diamonds therefore
# mean little movement, not evidence of newly discovered time scales.
#
# In B and C, follow a curve down to the dotted exp(-1) line to locate
# its e-folding length. These multipliers describe only the recency
# term, at equal query-key scores. They neither sum to one over lags
# nor represent probabilities that an observation is useful. A content
# score can change the final normalised attention distribution.
#
# The local maps refer to the whole fitted model and do not vary by
# test window. They cannot explain why one particular forecast failed.
# That requires examining input-dependent attention or interventions,
# followed by held-out comparisons. This short run reports one seed.
change_percent = 100 * (after / before - 1)
print(
    f"Largest absolute local-window update: "
    f"{np.abs(change_percent).max():.2f}% from initialisation."
)
for head, window in enumerate(after[0], 1):
    print(
        f"Finest-scale head {head}: e-folding length {window:.3f} "
        f"steps; relative recency factor at lag 7 is "
        f"{np.exp(-7 / window):.4f}."
    )
longest = after.max()
print(
    f"Longest local window: {longest:.2f} original steps; "
    f"only {T} history steps are available."
)
