"""
Compare complete forecasting pipelines across seeds
===================================================

Run a reproducible synthetic-panel comparison with four separate time
periods: training, early-stopping or model selection, calibration and
final testing. Repeat the experiment with three seeds and report mean
and standard deviation, rather than selecting a favourable run.

XTFT is compared with ridge regression using the same known inputs,
and a seasonal-naive baseline. Every model receives the same masked
history. Point baselines get training-residual quantiles; all
calibrated pipelines use the same held-out conformal procedure. The
final test period has a level and noise shift, so nominal coverage is
a diagnostic, not a guarantee. This compact CPU experiment is not a
tuned benchmark.
"""

# %%
# Shared settings and independent chronological periods
# -----------------------------------------------------
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from xtft.data import PanelData, PanelSpec, WindowDataset
from xtft.evaluation import (
    ConformalQuantileCalibrator,
    evaluate_quantile_forecast,
    mae,
)
from xtft.nn import XTFT, TrainConfig, fit, predict

SEEDS = [21, 22, 23]
T, H, PERIOD = 28, 7, 7
QUANTILES = [0.1, 0.5, 0.9]
BOUNDARIES = [0, 180, 240, 300, 360]
LABELS = ["Train", "Select", "Calibrate", "Test"]
METHODS = ["XTFT raw", "XTFT + CQR", "Ridge + CQR", "Seasonal + CQR"]
COLORS = ["#6079aa", "#0f8a73", "#c57850", "#88949b"]


def prepare(seed):
    """Build train-scaled windows with reproducible gaps."""
    rng = np.random.default_rng(seed)
    frames = []
    for series in range(4):
        t = np.arange(BOUNDARIES[-1])
        plan = rng.integers(0, 2, len(t)).astype(float)
        driver = np.sin(2 * np.pi * t / 35 + series)
        weekly = np.sin(2 * np.pi * t / PERIOD)
        shift = (t >= BOUNDARIES[-2]).astype(float)
        noise = rng.normal(size=len(t)) * (0.25 + 0.25 * shift)
        target = 10 + series + weekly + 1.2 * plan
        target += 0.6 * driver + 1.5 * shift + noise
        frames.append(
            pd.DataFrame(
                {
                    "unique_id": series,
                    "ds": t,
                    "y": target,
                    "driver": driver,
                    "plan": plan,
                    "week_sin": weekly,
                    "week_cos": np.cos(2 * np.pi * t / PERIOD),
                    "size": float(series + 1),
                }
            )
        )
    spec = PanelSpec(
        static=("size",),
        past=("driver",),
        known=("plan", "week_sin", "week_cos"),
    )
    panel = PanelData.from_frame(pd.concat(frames), spec)
    panel.fit_scaling(panel.split_index(BOUNDARIES[1]))
    datasets, indices, targets = [], [], []
    for split, (lower, upper) in enumerate(
        zip(BOUNDARIES[:-1], BOUNDARIES[1:], strict=True)
    ):
        first = np.full(panel.n_series, max(0, lower - 1))
        end = panel.split_index(upper)
        index = panel.origins(first, end, T, H, 3 if split == 0 else H)
        assert (index[:, 1] + 1 >= lower).all()
        assert (index[:, 1] + H < upper).all()
        dataset = WindowDataset(panel, index, T, H)
        items = []
        for item in dataset:
            item = {key: value.copy() for key, value in item.items()}
            mask = rng.random(item["past"].shape) < 0.12
            mask[0] = False  # Keep an initial observation for filling.
            item["past"][mask] = np.nan
            items.append(item)
        datasets.append(items)
        indices.append(index)
        targets.append(np.stack([item["y"][:, 0] for item in items]))
    return panel, datasets, indices, targets


def design_matrix(items):
    """Use history, masks, known inputs and static attributes."""
    rows = []
    for item in items:
        past = item["past"].ravel()
        rows.append(
            np.r_[
                1.0,
                np.nan_to_num(past),
                np.isnan(past).astype(float),
                item["future"].ravel(),
                item["static"],
            ]
        )
    return np.asarray(rows)


def seasonal_forecast(items):
    """Fill history and repeat its last seasonal cycle."""
    return np.stack(
        [
            pd.Series(item["past"][:, 0])
            .ffill()
            .bfill()
            .to_numpy()[-PERIOD:]
            for item in items
        ]
    )


def residual_quantiles(point, train_point, train_target):
    """Estimate residual quantiles on training data only."""
    residual = train_target - train_point
    offsets = np.quantile(residual, QUANTILES, axis=0).T
    return point[..., None] + offsets[None, ...]


def original_units(panel, values, index):
    """Invert the single-target scale while retaining quantile axes."""
    if values.ndim == 3:
        return panel.inverse_target(
            values[:, :, None, :], index[:, 0]
        )[:, :, 0]
    return panel.inverse_target(values[:, :, None], index[:, 0])[
        :, :, 0
    ]


# %%
# Fit, select, calibrate and score without reusing test outcomes
# --------------------------------------------------------------
# Ridge's penalty is selected on the selection period. XTFT uses that
# period for early stopping. Neither model sees calibration targets
# while fitting. No test target enters calibration or model selection.
records = []
horizon_records = []
example = None
for seed in SEEDS:
    panel, datasets, indices, targets = prepare(seed)
    train, select, calibration, test = datasets
    y_train, y_select, y_cal, y_test = targets
    raw = {}
    elapsed = {}

    start = time.perf_counter()
    torch.manual_seed(seed)
    model = XTFT(
        1,
        2,
        3,
        H,
        quantiles=QUANTILES,
        hidden_units=8,
        num_heads=2,
        instance_norm=True,
        missing=True,
    )
    history = fit(
        model,
        train,
        select,
        QUANTILES,
        TrainConfig(
            max_epochs=6,
            batch_size=32,
            patience=2,
            seed=seed,
            device="cpu",
        ),
    )
    raw["XTFT"] = [
        predict(model, items)[:, :, 0] for items in [calibration, test]
    ]
    elapsed["XTFT"] = time.perf_counter() - start

    start = time.perf_counter()
    design = [design_matrix(items) for items in datasets]
    gram = design[0].T @ design[0]
    rhs = design[0].T @ y_train
    penalty = np.eye(gram.shape[0])
    penalty[0, 0] = 0
    candidates = []
    for strength in [0.1, 1.0, 10.0]:
        weights = np.linalg.solve(gram + strength * penalty, rhs)
        candidates.append(
            (mae(y_select, design[1] @ weights), strength, weights)
        )
    _, best_strength, weights = min(
        candidates, key=lambda item: item[0]
    )
    train_point = design[0] @ weights
    raw["Ridge"] = [
        residual_quantiles(x @ weights, train_point, y_train)
        for x in design[2:]
    ]
    elapsed["Ridge"] = time.perf_counter() - start

    start = time.perf_counter()
    train_point = seasonal_forecast(train)
    raw["Seasonal"] = [
        residual_quantiles(
            seasonal_forecast(items), train_point, y_train
        )
        for items in [calibration, test]
    ]
    elapsed["Seasonal"] = time.perf_counter() - start

    predictions = {"XTFT raw": raw["XTFT"][1]}
    times = {"XTFT raw": elapsed["XTFT"]}
    for name, (q_cal, q_test) in raw.items():
        start = time.perf_counter()
        calibrator = ConformalQuantileCalibrator(QUANTILES)
        calibrated = calibrator.fit(y_cal, q_cal).transform(q_test)
        predictions[f"{name} + CQR"] = calibrated
        times[f"{name} + CQR"] = (
            elapsed[name] + time.perf_counter() - start
        )

    observed = original_units(panel, y_test, indices[3])
    for name, q in predictions.items():
        q = original_units(panel, q, indices[3])
        assert q.shape == (*observed.shape, len(QUANTILES))
        assert np.isfinite(q).all()
        assert (np.diff(q, axis=-1) >= 0).all()
        metrics = evaluate_quantile_forecast(observed, q, QUANTILES)
        for step, error in enumerate(
            np.abs(observed - q[..., 1]).mean(axis=0), 1
        ):
            horizon_records.append(
                {
                    "seed": seed,
                    "model": name,
                    "horizon": step,
                    "mae": error,
                }
            )
        records.append(
            {
                "seed": seed,
                "model": name,
                "seconds": times[name],
                **metrics,
            }
        )
    print(
        f"Seed {seed}: epochs={history['epochs']}, "
        f"ridge penalty={best_strength}, "
        f"windows={[len(items) for items in datasets]}"
    )
    if example is None:
        example = (
            observed[0],
            {
                name: original_units(panel, q, indices[3])[0]
                for name, q in predictions.items()
            },
        )

results = pd.DataFrame(records)
metrics = [
    "mae",
    "crps_q",
    "coverage_80",
    "width_80",
    "winkler_80",
    "seconds",
]
summary = results.groupby("model", sort=False)[metrics].agg(
    ["mean", "std"]
)
print(
    "\nTest metrics in original units: mean and sample SD over seeds"
)
print(summary.round(3).to_string())

# %%
# Read the four diagnostic panels
# -------------------------------
# **A / Horizon errors:** each line averages the three seed-specific
# horizon MAEs; shading is plus/minus one sample standard deviation.
# Lower is better. Raw and calibrated XTFT medians coincide, so only
# the
# calibrated pipeline is drawn here to avoid an overlapping curve.
#
# **B / Coverage versus width:** each small dot is one seed. Large
# markers
# locate the mean; horizontal and vertical ranges show sample standard
# deviations. The dashed line is 80% nominal coverage. Greater width
# can
# improve coverage, but width alone is not a performance score.
#
# **C / Interval score:** hollow dots are individual seeds; filled
# points
# and ranges are the mean and sample SD. The proper interval score
# penalises both excessive width and missed observations; lower is
# better.
#
# **D / Forecast:** the first test window of the first seed is fixed in
# advance. Curves show three medians; only XTFT's calibrated
# interval is
# shaded. This one window illustrates behaviour, not aggregate
# accuracy.
fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
horizon_results = pd.DataFrame(horizon_records)
steps = np.arange(1, H + 1)
for name, color in zip(METHODS[1:], COLORS[1:], strict=True):
    values = horizon_results[horizon_results["model"] == name]
    stats = values.groupby("horizon")["mae"].agg(["mean", "std"])
    means, stds = stats["mean"].to_numpy(), stats["std"].to_numpy()
    axes[0, 0].plot(steps, means, "o-", color=color, ms=4, label=name)
    axes[0, 0].fill_between(
        steps,
        np.maximum(0, means - stds),
        means + stds,
        color=color,
        alpha=0.12,
    )
axes[0, 0].set(
    title="A / Error by forecast horizon",
    xlabel="Horizon",
    ylabel="MAE in target units",
)
axes[0, 0].legend(frameon=False, fontsize=8)

markers = ["s", "o", "D", "^"]
for name, color, marker in zip(METHODS, COLORS, markers, strict=True):
    values = results[results["model"] == name]
    axes[0, 1].scatter(
        values["width_80"],
        values["coverage_80"],
        color=color,
        marker=marker,
        s=25,
        alpha=0.45,
    )
    axes[0, 1].errorbar(
        values["width_80"].mean(),
        values["coverage_80"].mean(),
        xerr=values["width_80"].std(),
        yerr=values["coverage_80"].std(),
        marker=marker,
        color=color,
        capsize=3,
        ms=7,
        label=name,
    )
axes[0, 1].axhline(0.8, color="#253956", ls="--", lw=1)
axes[0, 1].set(
    title="B / Coverage and interval width",
    xlabel="Mean 80% interval width (target units)",
    ylabel="Empirical coverage",
    ylim=(0, 1.03),
)
axes[0, 1].legend(frameon=False, fontsize=8)

for row, (name, color) in enumerate(zip(METHODS, COLORS, strict=True)):
    scores = results.loc[
        results["model"] == name, "winkler_80"
    ].to_numpy()
    axes[1, 0].scatter(
        scores,
        row + np.linspace(-0.1, 0.1, len(scores)),
        facecolors="none",
        edgecolors=color,
        s=36,
        zorder=3,
    )
    axes[1, 0].errorbar(
        scores.mean(),
        row,
        xerr=scores.std(ddof=1),
        fmt="o",
        color=color,
        capsize=4,
        ms=6,
        zorder=4,
    )
axes[1, 0].set_yticks(np.arange(len(METHODS)), METHODS, fontsize=8)
axes[1, 0].invert_yaxis()
axes[1, 0].set(
    title="C / Width and misses scored together",
    xlabel="80% interval score (lower is better)",
)

observed, predictions = example
axes[1, 1].plot(steps, observed, "ko-", label="Observed", ms=4)
for name, color in zip(METHODS[1:], COLORS[1:], strict=True):
    q = predictions[name]
    axes[1, 1].plot(steps, q[:, 1], color=color, label=name, lw=1.5)
    if name == "XTFT + CQR":
        axes[1, 1].fill_between(
            steps,
            q[:, 0],
            q[:, 2],
            color=color,
            alpha=0.15,
            label="XTFT 10-90% interval",
        )
axes[1, 1].set(
    title="D / One fixed test window",
    xlabel="Forecast horizon",
    ylabel="Target units",
)
axes[1, 1].legend(frameon=False, fontsize=7)
for ax in axes.flat:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.12)

# %%
# Interpret this stress test
# --------------------------
# The shift begins only in the final test period. Calibration has not
# observed that new error distribution. Consequently, no pipeline is
# entitled to 80% test coverage simply because its interval is labelled
# "80%". Inspect panel B and the printed values to see the shortfall.
#
# Window normalisation helps XTFT respond to levels in recent history.
# Seasonal persistence also responds to recent levels, while this
# fitted
# ridge pipeline has no explicit level-shift correction. These are
# properties of the particular pipelines, not universal model rankings.
#
# Three seeds give a sensitivity check, not a confidence interval or a
# significance test. Runtime is specific to this machine and includes
# fitting, selection and prediction; the calibrated variant adds CQR.
# ``crps_q`` in the table is a quantile-based CRPS approximation.
# More seeds, real datasets and tuned baselines are needed to
# generalise.
best = min(
    METHODS[1:], key=lambda name: summary.loc[name, ("mae", "mean")]
)
print(f"Lowest mean MAE among calibrated pipelines: {best}.")
for name in METHODS:
    empirical = summary.loc[name, ("coverage_80", "mean")]
    width = summary.loc[name, ("width_80", "mean")]
    score = summary.loc[name, ("winkler_80", "mean")]
    print(
        f"{name}: coverage {empirical:.1%} versus 80% nominal; "
        f"width {width:.2f}; interval score {score:.2f}."
    )
raw_coverage = summary.loc["XTFT raw", ("coverage_80", "mean")]
cal_coverage = summary.loc["XTFT + CQR", ("coverage_80", "mean")]
print(
    f"CQR changes XTFT coverage by "
    f"{100 * (cal_coverage - raw_coverage):+.1f} percentage points; "
    "its median forecasts are unchanged."
)

# %%
# Audit the time split
# --------------------
fig, ax = plt.subplots(figsize=(9, 1.9), layout="constrained")
for lower, upper, label, color in zip(
    BOUNDARIES[:-1],
    BOUNDARIES[1:],
    LABELS,
    ["#253956", "#6079aa", "#0f8a73", "#c57850"],
    strict=True,
):
    ax.barh(0, upper - lower, left=lower, height=0.5, color=color)
    ax.text(
        (lower + upper) / 2,
        0,
        label,
        ha="center",
        va="center",
        color="white",
        fontsize=9,
    )
ax.set(
    title="Model selection and calibration use different targets",
    xlabel="Time step",
    xlim=(0, BOUNDARIES[-1]),
    yticks=[],
)
ax.spines[["top", "right", "left"]].set_visible(False)
