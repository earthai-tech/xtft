"""
Balance calibration and interval sharpness
==========================================

A wide forecast can achieve high coverage while being unhelpfully
vague. Compare reliability, interval width and a proper interval
score for three synthetic forecasters of the same observations.
These forecasts are constructed, not fitted XTFT predictions.
"""

# %%
# The same observations, three uncertainty estimates
# --------------------------------------------------
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from xtft.evaluation import (
    calibration_curve,
    coverage,
    interval_score,
    mean_width,
)

rng = np.random.default_rng(10)
y = rng.normal(size=(4000, 5))
quantiles = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
names = ["Too narrow", "Matched spread", "Too wide"]
colors = ["#c57850", "#0f8a73", "#6079aa"]
forecasts = [
    np.broadcast_to(
        spread * norm.ppf(quantiles), (*y.shape, len(quantiles))
    )
    for spread in [0.55, 1.0, 1.7]
]
widths, scores = [], []
for name, q in zip(names, forecasts, strict=True):
    lo, hi = q[..., 1], q[..., -2]
    widths.append(mean_width(y, lo, hi, normalize=False))
    scores.append(interval_score(y, lo, hi, alpha=0.2))
    print(
        f"{name}: coverage={coverage(y, lo, hi):.3f}, "
        f"width={widths[-1]:.3f}, interval score={scores[-1]:.3f}"
    )

# %%
# Reliability alone does not measure sharpness
# --------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
axes[0].plot(
    [0, 1], [0, 1], "--", color="#8b9dad", lw=1, label="Ideal"
)
for name, q, color in zip(names, forecasts, colors, strict=True):
    axes[0].plot(
        quantiles,
        calibration_curve(y, q, quantiles),
        "o-",
        color=color,
        ms=3,
        label=name,
    )
axes[0].set(
    title="Quantile reliability",
    xlabel="Nominal quantile",
    ylabel="Observed frequency",
)
axes[0].legend(frameon=False, fontsize=7)
for ax, values, title, ylabel in [
    (axes[1], widths, "80% interval width", "Target units"),
    (axes[2], scores, "Interval score", "Lower is better"),
]:
    ax.bar(np.arange(3), values, color=colors, width=0.6)
    ax.set_xticks(np.arange(3), ["Narrow", "Matched", "Wide"])
    ax.set(title=title, ylabel=ylabel)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
