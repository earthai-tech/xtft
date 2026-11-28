"""
Check coverage at every horizon
===============================

Compare raw and conformalised intervals on a synthetic forecaster
whose uncertainty grows with the forecast horizon. Calibration and
test observations are independent draws; this illustrates the
calibration API rather than XTFT model performance.
"""

# %%
# Fit horizon-specific calibration margins
# ----------------------------------------
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from xtft.evaluation import ConformalQuantileCalibrator

rng = np.random.default_rng(25)
steps = np.arange(1, 25)
quantiles = [0.1, 0.5, 0.9]
sigma = 0.65 + 0.045 * steps
y_cal = rng.normal(size=(2000, 24)) * sigma
y_test = rng.normal(size=(2000, 24)) * sigma
raw = np.broadcast_to(0.65 * norm.ppf(quantiles), (2000, 24, 3)).copy()
calibrator = ConformalQuantileCalibrator(quantiles, per_horizon=True)
calibrated = calibrator.fit(y_cal, raw).transform(raw)

# %%
# Inspect empirical test coverage
# -------------------------------
# The shaded region measures the shortfall of the uncalibrated
# interval relative to its nominal 80 percent coverage.
fig, ax = plt.subplots(figsize=(7.5, 4.3), facecolor="#f8fbfc")
ax.set_facecolor("#f8fbfc")
for q, color, label in (
    (raw, "#c57850", "Raw intervals"),
    (calibrated, "#0f8a73", "Calibrated intervals"),
):
    observed = ((y_test >= q[..., 0]) & (y_test <= q[..., 2])).mean(
        axis=0
    )
    ax.plot(
        steps,
        observed,
        color=color,
        lw=2.4,
        marker="o",
        ms=3,
        label=label,
    )
    if label == "Raw intervals":
        ax.fill_between(steps, observed, 0.8, color=color, alpha=0.09)
ax.axhline(0.8, color="#253956", ls="--", lw=1.2, label="80% nominal")
ax.set(
    xlabel="Forecast horizon",
    ylabel="Empirical coverage",
    ylim=(0.25, 0.95),
    xlim=(1, 24),
    title="Uncertainty that keeps up with the horizon",
)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.14)
ax.legend(frameon=False, loc="lower left", ncol=1)
fig.tight_layout()
