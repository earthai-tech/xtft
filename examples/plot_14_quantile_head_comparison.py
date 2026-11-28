"""
Compare ordered and independent quantile heads
==============================================

Apply XTFT's monotone quantile head and an unconstrained linear head
to identical features and raw projection weights. No fitting is done:
this isolates output ordering, not predictive accuracy. Independent
heads can learn ordered outputs or use post-processing. The figure
explains exactly what crosses and what the monotone head guarantees.
"""

# %%
# Shared raw predictions, different output constraints
# ----------------------------------------------------
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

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
# Inspect curves and the differences between neighbouring quantiles
# -----------------------------------------------------------------
# **Left column:** each line is one feature vector evaluated at
# successive
# quantile levels. The x-axis is probability, not time. A downward
# segment
# is a crossing. The first six feature vectors are shown in both rows.
#
# Intersections between differently coloured lines are harmless: they
# belong to different inputs. Only a downward segment within one line
# violates the quantile ordering for a fixed input.
#
# **Right column:** each cell is ``q[next] - q[previous]``. Red is
# negative
# and therefore a crossing; teal is non-negative. Both heatmaps show
# the
# same first 24 vectors on a shared colour scale. The monotone head's
# cumulative positive increments rule out negative differences.
fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
count = 24
gaps = [np.diff(q[:count], axis=1) for q in [q_free, q_ordered]]
bound = max(np.abs(values).max() for values in gaps)
cmap = LinearSegmentedColormap.from_list(
    "quantile_gap", ["#bf5a52", "#fafafa", "#0f8a73"]
)
norm = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)
line_colors = plt.get_cmap("viridis")(np.linspace(0.05, 0.9, 6))
for row, (q, title, delta) in enumerate(
    zip(
        [q_free, q_ordered],
        ["Independent head", "XTFT monotone head"],
        gaps,
        strict=True,
    )
):
    for values, color in zip(q[:6], line_colors, strict=True):
        axes[row, 0].plot(
            quantiles,
            values,
            "o-",
            color=color,
            alpha=0.8,
            lw=1.4,
            ms=3,
        )
    axes[row, 0].set(
        title=f"{title}: six shared inputs",
        xlabel="Quantile probability",
        ylabel="Untrained output",
    )
    axes[row, 0].spines[["top", "right"]].set_visible(False)
    axes[row, 0].grid(alpha=0.12)
    image = axes[row, 1].imshow(
        delta,
        aspect="auto",
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
    )
    axes[row, 1].set(
        title=f"{title}: adjacent differences",
        xlabel="Neighbouring quantile levels",
        ylabel="Feature vector",
    )
    axes[row, 1].set_xticks(
        np.arange(4),
        [".10 to .25", ".25 to .50", ".50 to .75", ".75 to .90"],
        fontsize=8,
    )
    axes[row, 1].set_yticks([0, 7, 15, 23], [1, 8, 16, 24])
colorbar = fig.colorbar(
    image,
    ax=axes[:, 1],
    label="Next quantile minus previous (red = crossing)",
    shrink=0.8,
    pad=0.02,
)

# %%
# Interpret the result without confusing order and calibration
# ------------------------------------------------------------
# Counts below use all 200 vectors, not just the plotted subset. Zero
# crossings for XTFT is structural and does not depend on this seed.
# It says nothing by itself about interval coverage or forecast error:
# an ordered but biased forecast can still be poorly calibrated.
# The unconstrained head is untrained, so its crossing rate must not be
# presented as the crossing rate of a fitted competing model.
for name, values in [("Independent", q_free), ("Monotone", q_ordered)]:
    negative = np.diff(values, axis=1) < 0
    print(
        f"{name}: {negative.any(axis=1).sum()}/{len(values)} vectors "
        f"contain a crossing; {negative.sum()}/{negative.size} "
        "adjacent quantile pairs are reversed."
    )
