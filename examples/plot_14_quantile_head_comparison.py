"""
Compare ordered and independent quantile heads
==============================================

Apply XTFT's monotone quantile head and an unconstrained linear head
to the same features with identical raw projection weights. No fitting
is performed: this isolates the ordering guarantee. Independent
quantile
models can learn ordered outputs or use post-processing; this
experiment
does not measure their forecast accuracy or empirical calibration.
"""

# %%
# Shared raw predictions, different output constraints
# ----------------------------------------------------
import matplotlib.pyplot as plt
import numpy as np
import torch

from xtft.nn import NonCrossingQuantileHead

torch.manual_seed(14)
features = torch.randn(200, 8)
quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
ordered = NonCrossingQuantileHead(8, quantiles=quantiles)
independent = torch.nn.Linear(8, len(quantiles))
independent.load_state_dict(ordered.proj.state_dict())
with torch.no_grad():
    q_free = independent(features).numpy()
    q_ordered = ordered(features)[:, 0, :].numpy()
crossing = [
    np.any(np.diff(q, axis=-1) < 0, axis=-1).mean()
    for q in [q_free, q_ordered]
]
assert crossing[1] == 0.0
print("Fraction of feature vectors with crossed quantiles:", crossing)

# %%
# Ordered output is a structural property
# ---------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
for ax, q, title, color in [
    (axes[0], q_free, "Independent linear head", "#c57850"),
    (axes[1], q_ordered, "XTFT monotone head", "#0f8a73"),
]:
    for row in q[:12]:
        ax.plot(quantiles, row, color=color, alpha=0.4, lw=1.2)
    ax.set(
        title=title,
        xlabel="Quantile level",
        ylabel="Output value (untrained)",
    )
axes[2].bar(
    ["Independent", "Monotone"], crossing, color=["#c57850", "#0f8a73"]
)
axes[2].set(
    title="Crossing rate on shared features",
    ylabel="Fraction with a crossing",
    ylim=(0, 1),
)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
