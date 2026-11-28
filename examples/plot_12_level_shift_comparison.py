"""
Stress-test level-shift behaviour
=================================

A controlled architecture check compares XTFT with and without window
normalisation, persistence, and a fixed training-mean forecast. The
neural
models use untrained weights: the test isolates translation behaviour,
not accuracy after fitting. Persistence also follows level shifts, so
this property alone is not unique to XTFT.
"""

# %%
# Add offsets to the same observed history
# ----------------------------------------
import matplotlib.pyplot as plt
import numpy as np
import torch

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
# Measure response relative to the unshifted forecast
# ---------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
colors = ["#c57850", "#0f8a73", "#6079aa", "#939ba7"]
for (name, values), color in zip(
    responses.items(), colors, strict=True
):
    axes[0].plot(offsets, values, "o-", label=name, color=color, ms=4)
axes[0].plot(
    offsets, offsets, "k:", lw=1, label="Exact shift response"
)
axes[0].set(
    title="Architecture check: untrained XTFT",
    xlabel="Added history offset",
    ylabel="Change in mean median forecast",
)
axes[0].legend(frameon=False, fontsize=7)
errors = [
    np.abs(values - offsets).mean() for values in responses.values()
]
axes[1].barh(list(responses), errors, color=colors)
axes[1].set(
    title="Translation response error",
    xlabel="Mean absolute deviation from the added offset",
)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
