"""
Read multi-resolution scale attribution
=======================================

Train XTFT with three temporal resolutions and inspect the attention
mass assigned to each scale. Compare raw mass with the share of memory
tokens so that a larger token count is not mistaken for greater
predictive importance. This is a diagnostic of a fitted model, not an
ablation demonstrating that multi-resolution encoding improves
accuracy.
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

SEED = 18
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
# Audit the attention-mass and token-count axes
# ---------------------------------------------
# Origin-aligned decimation retains the most recent token at every
# scale. A T-step history supplies 1 + floor((T - 1) / scale) tokens.
# The returned scale mass sums over tokens and averages attention
# heads.
# It is not a decomposition of the final forecast into additive parts.
weights = details["scale_attribution"].numpy()
assert weights.shape == (len(test), H, len(SCALES))
assert np.isfinite(weights).all() and (weights >= 0).all()
assert np.allclose(weights.sum(axis=-1), 1, atol=1e-5)
counts = np.array([1 + (T - 1) // scale for scale in SCALES])
fractions = counts / counts.sum()
mean_mass = weights.mean(axis=0).T
# A value of one means the observed mass equals uniform-token mass.
# This descriptive reference is not the model's actual attention prior.
relative_mass = mean_mass / fractions[:, None]

# %%
# How to read forecasts and scale mass
# ------------------------------------
# **A:** a fixed first test window and the model's ordered quantiles.
# A valid ordering does not imply that this interval is calibrated.
#
# **B:** test-window mean attention mass by scale and horizon. Each
# column
# sums to one. The row labels also report the number of tokens per
# scale.
#
# **C:** log2 of mass divided by uniform-token share. Zero means equal
# per-token mass to that simple reference; +1 means twice the reference
# and -1 means half. This corrects only for token counts, not for
# content,
# learned recency biases, redundancy or the decoder's gated skip path.
fig = plt.figure(figsize=(10, 7.5), layout="constrained")
grid = fig.add_gridspec(2, 2)
axes = [
    fig.add_subplot(grid[0, :]),
    fig.add_subplot(grid[1, 0]),
    fig.add_subplot(grid[1, 1]),
]
steps = np.arange(1, H + 1)
axes[0].fill_between(
    steps,
    q[0, :, 0],
    q[0, :, 2],
    color="#0f8a73",
    alpha=0.18,
    label="10-90% model quantiles",
)
axes[0].plot(steps, q[0, :, 1], color="#0f8a73", lw=2, label="Median")
axes[0].plot(steps, y_test[0], "ko-", ms=4, label="Observed")
axes[0].set(
    title="A / First test window, fixed in advance",
    xlabel="Forecast horizon",
    ylabel="Training-scaled target",
)
axes[0].legend(frameon=False, fontsize=8)
image_mass = axes[1].imshow(
    mean_mass, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1
)
log_mass = np.log2(np.maximum(relative_mass, 1e-8))
bound = max(np.abs(log_mass).max(), 0.01)
image_relative = axes[2].imshow(
    log_mass, aspect="auto", cmap="BrBG", vmin=-bound, vmax=bound
)
for ax, title in [
    (axes[1], "B / Attention mass by scale"),
    (axes[2], "C / Relative to uniform-token share"),
]:
    ax.set_yticks(
        np.arange(len(SCALES)),
        [
            f"Scale {scale} ({count} tokens)"
            for scale, count in zip(SCALES, counts, strict=True)
        ],
        fontsize=8,
    )
    ax.set_xticks(np.arange(H), steps)
    ax.set(title=title, xlabel="Forecast horizon")
# Numeric labels keep small colour differences quantitatively readable.
for row in range(len(SCALES)):
    for column in range(H):
        mass = mean_mass[row, column]
        axes[1].text(
            column,
            row,
            f"{100 * mass:.0f}%",
            ha="center",
            va="center",
            fontsize=7,
            color="white" if mass > 0.5 else "#253956",
        )
        relative = log_mass[row, column]
        axes[2].text(
            column,
            row,
            f"{relative:+.2f}",
            ha="center",
            va="center",
            fontsize=7,
            color="white"
            if abs(relative) > 0.6 * bound
            else "#253956",
        )
colorbar_mass = fig.colorbar(
    image_mass, ax=axes[1], shrink=0.8, label="Mean attention mass"
)
colorbar_relative = fig.colorbar(
    image_relative,
    ax=axes[2],
    shrink=0.8,
    label="log2(mass / token share)",
)
axes[0].spines[["top", "right"]].set_visible(False)
axes[0].grid(alpha=0.12)

# %%
# Interpret allocation without claiming feature importance
# --------------------------------------------------------
# A fine scale has more memory tokens, so it may receive more total
# mass
# even without a larger average weight per token. Panel C exposes that
# distinction. Neither panel measures how much forecast accuracy would
# change if a scale were removed: the model combines representations
# through learned projections and gated paths.
#
# Compare a separately trained single-scale model with the multi-scale
# model on identical held-out data to test a performance claim. Repeat
# over seeds rather than selecting the most attractive attribution map.
for scale, count, fraction, mass in zip(
    SCALES, counts, fractions, mean_mass.mean(axis=1), strict=True
):
    print(
        f"Scale {scale}: {count} tokens ({fraction:.1%} of memory), "
        f"mean attention mass {mass:.1%}, "
        f"mass/token-share ratio {mass / fraction:.2f}."
    )
print(
    "Each horizon's scale masses sum to one; ratios are descriptive, "
    "not causal contributions to accuracy."
)

# %%
# Analyse why the two scale maps can tell different stories
# ---------------------------------------------------------
# **Raw mass in B** answers which resolution receives the largest
# total share of cross-scale attention. **The ratio map in C** asks
# whether that share is larger than its fraction of memory tokens.
# The fine scale can lead B while the coarse scale leads C; there is
# no contradiction because the two maps have different denominators.
#
# For example, 20% mass on a scale supplying 14% of tokens is about
# 1.4 times uniform-token share. A log2 ratio of roughly +0.5 therefore
# indicates enrichment per token, not that this scale explains half
# the prediction. Brown is below uniform-token share, white is near
# it, and green is above it. This reference is not the model's prior:
# content scores, temporal grids and learned recency also affect mass.
#
# Both maps average the same 15 windows, not multiple trained seeds.
# They hide window-to-window variation, and the ratio does not remove
# content redundancy or the decoder's other paths. Report a separately
# trained ablation to assess the effect of retaining a scale.
#
# Panel A is one forecast, not a validation of calibration. Its
# interval
# can miss observations even though all quantiles are ordered. The
# empirical coverage below uses the full held-out test set, but remains
# a descriptive estimate on this small synthetic run.
mean_by_scale = mean_mass.mean(axis=1)
raw_leader = int(np.argmax(mean_by_scale))
ratio_leader = int(np.argmax(mean_by_scale / fractions))
print(
    f"Largest total mass: scale {SCALES[raw_leader]} "
    f"({mean_by_scale[raw_leader]:.1%})."
)
print(
    f"Largest mass relative to token share: scale "
    f"{SCALES[ratio_leader]} "
    f"({mean_by_scale[ratio_leader] / fractions[ratio_leader]:.2f}x)."
)
window_mass = weights.mean(axis=1)
for column, scale in enumerate(SCALES):
    values = window_mass[:, column]
    print(
        f"Scale {scale}: window-mean mass ranges from "
        f"{values.min():.1%} to {values.max():.1%}; "
        "these are observed ranges, not confidence intervals."
    )
inside = (y_test >= q[..., 0]) & (y_test <= q[..., 2])
print(
    f"First-window interval coverage: {inside[0].mean():.1%}; "
    f"full test coverage: {inside.mean():.1%} "
    f"over {inside.size} targets (80% nominal)."
)
