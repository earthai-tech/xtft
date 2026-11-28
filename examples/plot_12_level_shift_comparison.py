"""
Stress-test level-shift behaviour
=================================

Compare XTFT with and without window normalisation, persistence, and a
fixed training-mean forecast. The neural models use untrained weights:
the experiment isolates translation behaviour, not forecast accuracy.
Persistence also follows level shifts; this property is not unique to
XTFT. Offsets are added to a fixed history without changing its shape.
"""

# %%
# Add offsets to the same observed history
# ----------------------------------------
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import TwoSlopeNorm

from xtft.nn import XTFT

history, horizon = 28, 7
offsets = np.array([0, 2, 5, 10], dtype=float)
base = np.sin(np.arange(history) * 2 * np.pi / 7)
past = torch.tensor(
    base[None, :, None] + offsets[:, None, None], dtype=torch.float32
)
static = torch.empty(len(offsets), 0)
future = torch.empty(len(offsets), history + horizon, 0)
responses = {}
for normalise in [False, True]:
    torch.manual_seed(12)
    model = XTFT(
        0,
        1,
        0,
        horizon,
        hidden_units=8,
        num_heads=2,
        quantiles=[0.1, 0.5, 0.9],
        instance_norm=normalise,
    )
    model.eval()
    with torch.no_grad():
        q = model(static, past, future)[:, :, 1].numpy()
    label = "XTFT + window norm" if normalise else "XTFT: fixed scale"
    responses[label] = q.mean(axis=1) - q[0].mean()
responses["Persistence"] = offsets.copy()
responses["Fixed training mean"] = np.zeros_like(offsets)
assert np.allclose(responses["XTFT + window norm"], offsets, atol=1e-4)
print("Predicted level response:", responses)

# %%
# Read the translation response and its residual
# ----------------------------------------------
# **A:** add the same constant to every history value, then measure how
# much the mean median forecast changes. The diagonal is exact shift
# response. XTFT with window normalisation and persistence overlap on
# it, so hollow squares distinguish persistence from the teal circles.
#
# **B:** subtract the added offset from the response. Zero means exact
# translation response; a negative cell means the forecast moved less
# than the history did. Each column is one controlled offset, not a
# different dataset. Numbers make near-zero differences explicit.
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
colors = ["#c57850", "#0f8a73", "#6079aa", "#939ba7"]
markers = ["D", "o", "s", "^"]
styles = ["-", "-", ":", "--"]
for (name, values), color, marker, style in zip(
    responses.items(), colors, markers, styles, strict=True
):
    axes[0].plot(
        offsets,
        values,
        color=color,
        marker=marker,
        linestyle=style,
        ms=6,
        label=name,
        markerfacecolor="none" if name == "Persistence" else color,
    )
axes[0].plot(offsets, offsets, "k:", lw=0.8, alpha=0.6)
axes[0].set(
    title="A / Response to an added level",
    xlabel="Added history offset",
    ylabel="Change in mean median forecast",
)
axes[0].legend(frameon=False, fontsize=7)
residual = np.stack(
    [values - offsets for values in responses.values()]
)
bound = max(np.abs(residual).max(), 1e-6)
image = axes[1].imshow(
    residual,
    aspect="auto",
    cmap="RdBu",
    norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound),
)
axes[1].set(
    title="B / Response minus the added offset",
    xlabel="Added history offset",
)
axes[1].set_xticks(
    np.arange(len(offsets)), [f"{x:g}" for x in offsets]
)
axes[1].set_yticks(
    np.arange(len(responses)), list(responses), fontsize=8
)
for row in range(residual.shape[0]):
    for col in range(residual.shape[1]):
        value = residual[row, col]
        text = "0.00" if abs(value) < 0.005 else f"{value:+.2f}"
        axes[1].text(
            col,
            row,
            text,
            ha="center",
            va="center",
            fontsize=8,
            color="white" if abs(value) > 0.6 * bound else "#253956",
        )
colorbar = fig.colorbar(
    image,
    ax=axes[1],
    shrink=0.8,
    label="Translation residual (target units)",
)
axes[0].spines[["top", "right"]].set_visible(False)
axes[0].grid(alpha=0.12)

# %%
# What this architecture check does and does not establish
# --------------------------------------------------------
# Window normalisation removes an additive offset before the network
# processes the history, then restores it on output. Since no other
# target-dependent covariates are changed here, the forecast shifts
# back
# by the same amount. The assertion above checks that property
# numerically.
#
# A fixed training-mean baseline does not react at all, so its residual
# equals the negative added offset. The unnormalised neural model can
# respond nonlinearly, but has no built-in requirement to follow the
# offset exactly. Persistence does follow it and requires no training.
#
# There are no future targets in this experiment, hence no forecast MAE
# or coverage can be inferred. The residual in panel B measures a
# transformation property, not forecast accuracy after a real level
# shift.
for name, values in responses.items():
    deviation = np.abs(values - offsets)
    print(
        f"{name}: maximum translation residual "
        f"{deviation.max():.6f}; mean residual {deviation.mean():.6f}."
    )
print(
    "No future observations were used: these are translation checks, "
    "not prediction-error scores."
)
