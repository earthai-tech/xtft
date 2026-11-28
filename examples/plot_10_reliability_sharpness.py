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
widths, scores, coverages = [], [], []
for name, q in zip(names, forecasts, strict=True):
    lo, hi = q[..., 1], q[..., -2]
    coverages.append(coverage(y, lo, hi))
    widths.append(mean_width(y, lo, hi, normalize=False))
    scores.append(interval_score(y, lo, hi, alpha=0.2))
    print(
        f"{name}: coverage={coverage(y, lo, hi):.3f}, "
        f"width={widths[-1]:.3f}, interval score={scores[-1]:.3f}"
    )

# %%
# Read reliability, interval geometry and the proper score
# --------------------------------------------------------
# **A:** compare the observed frequency of ``y <= q[tau]`` with the
# diagonal. For a well-calibrated quantile, nominal probability and
# observed frequency agree. Curves departing from it reveal a spread
# mismatch, even though all three forecasts have the same median.
#
# **B:** each horizontal segment is the actual central 80% interval.
# The black mark is its median. Labels give coverage measured on all
# 20,000 test targets, not the nominal label of the interval.
#
# **C:** vary forecast spread continuously and score the resulting 80%
# interval. The proper interval score combines width and miss
# penalties;
# lower is better. The three markers correspond to the displayed
# models.
fig = plt.figure(figsize=(10, 7), layout="constrained")
grid = fig.add_gridspec(2, 2)
axes = [
    fig.add_subplot(grid[0, 0]),
    fig.add_subplot(grid[0, 1]),
    fig.add_subplot(grid[1, :]),
]
axes[0].plot(
    [0, 1],
    [0, 1],
    "--",
    color="#8b9dad",
    lw=1,
    label="Ideal reliability",
)
for row, (name, q, color) in enumerate(
    zip(names, forecasts, colors, strict=True)
):
    axes[0].plot(
        quantiles,
        calibration_curve(y, q, quantiles),
        "o-",
        color=color,
        ms=3,
        label=name,
    )
    lower, median, upper = q[0, 0, [1, 3, 5]]
    axes[1].plot(
        [lower, upper],
        [row, row],
        color=color,
        lw=5,
        solid_capstyle="round",
    )
    axes[1].plot(median, row, "|", color="#253956", ms=16, mew=2)
    axes[1].annotate(
        f"{coverages[row]:.1%} observed",
        (upper, row),
        xytext=(8, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
        color=color,
    )
axes[0].set(
    title="A / Quantile reliability",
    xlabel="Nominal probability",
    ylabel="Observed frequency",
)
axes[0].legend(frameon=False, fontsize=8)
axes[1].set_yticks(np.arange(3), names, fontsize=8)
axes[1].set(
    title="B / Three intervals, the same median",
    xlabel="Target units",
    xlim=(-2.7, 4.2),
    ylim=(2.6, -0.6),
)
spreads = np.linspace(0.35, 2, 80)
curve_width = 2 * norm.ppf(0.9) * spreads
curve_score = [
    interval_score(
        y,
        np.full_like(y, -norm.ppf(0.9) * scale),
        np.full_like(y, norm.ppf(0.9) * scale),
        alpha=0.2,
    )
    for scale in spreads
]
axes[2].plot(
    curve_width,
    curve_score,
    color="#253956",
    lw=1.7,
    label="Spread sensitivity on the same targets",
)
for name, width, score, color in zip(
    names, widths, scores, colors, strict=True
):
    axes[2].scatter(width, score, color=color, s=55, zorder=3)
    axes[2].annotate(
        name,
        (width, score),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        fontsize=9,
        color=color,
    )
axes[2].set(
    title="C / Narrower or wider is not automatically better",
    xlabel="Central 80% interval width",
    ylabel="Interval score (lower is better)",
)
axes[2].margins(y=0.2)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.12)

# %%
# Interpret this controlled construction
# --------------------------------------
# The matched-spread forecast uses the same unit Gaussian distribution
# that generated the targets. It should track the reliability diagonal
# and approximately minimise the proper score. Sampling variation still
# makes its empirical coverage differ slightly from exactly 80%.
#
# The wide forecast can cover more targets but pays for unnecessary
# width; the narrow forecast saves width but misses too often. Coverage
# alone therefore cannot rank useful uncertainty estimates. These are
# constructed forecasts, not evidence that XTFT beats another model.
best = int(np.argmin(scores))
print(f"Lowest interval score: {names[best]} ({scores[best]:.3f}).")
for name, empirical, width in zip(
    names, coverages, widths, strict=True
):
    print(
        f"{name}: {empirical:.1%} coverage; "
        f"interval width {width:.2f}."
    )
