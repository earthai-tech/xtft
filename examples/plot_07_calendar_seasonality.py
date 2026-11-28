"""
Encode calendars and discover seasonality
=========================================

Build cyclical calendar features known over the forecast horizon,
then detect seasonal periods using only a training segment.
The hourly series is synthetic and includes daily and weekly cycles.
"""

# %%
# Calendar features wrap smoothly at midnight
# -------------------------------------------
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from xtft.data import add_calendar_features, dominant_periods

rng = np.random.default_rng(7)
time = pd.date_range("2024-01-01", periods=24 * 70, freq="h")
t = np.arange(len(time))
y = 10 + 2 * np.sin(2 * np.pi * t / 24)
y += 1.2 * np.sin(2 * np.pi * t / 168) + rng.normal(0, 0.25, len(t))
frame = pd.DataFrame({"unique_id": "site-a", "ds": time, "y": y})
encoded, known = add_calendar_features(
    frame, features=["hour", "dayofweek"]
)
print("Known covariates:", known)
periods = dominant_periods(y[: 24 * 56], max_period=200, top=3)
print("Training-period seasonal candidates:", periods)

# %%
# Inspect the signals and the circular encoding
# ---------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
axes[0].plot(time[:168], y[:168], color="#0f8a73", lw=1.5)
axes[0].set(title="One week of hourly observations", ylabel="Target")
axes[0].tick_params(axis="x", rotation=25)
first_day = encoded.iloc[:24]
scatter = axes[1].scatter(
    first_day["hour_cos"],
    first_day["hour_sin"],
    c=np.arange(24),
    cmap="viridis",
    s=45,
    zorder=3,
)
axes[1].plot(
    np.r_[first_day["hour_cos"], first_day["hour_cos"].iloc[0]],
    np.r_[first_day["hour_sin"], first_day["hour_sin"].iloc[0]],
    color="#bccad0",
    lw=1,
)
for hour in (0, 6, 12, 18, 23):
    axes[1].annotate(
        str(hour),
        (
            first_day["hour_cos"].iloc[hour],
            first_day["hour_sin"].iloc[hour],
        ),
        xytext=(6, 5),
        textcoords="offset points",
        fontsize=8,
    )
axes[1].set(
    title="23:00 and 00:00 stay neighbours",
    xlabel="hour_cos",
    ylabel="hour_sin",
    aspect="equal",
    xlim=(-1.3, 1.4),
    ylim=(-1.3, 1.3),
)
fig.colorbar(scatter, ax=axes[1], label="Hour", shrink=0.75)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
