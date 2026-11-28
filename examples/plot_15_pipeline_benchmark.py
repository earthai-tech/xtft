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
# Read accuracy, uncertainty and cost together
# --------------------------------------------
# Error bars below are sample standard deviations across three seeds,
# not confidence intervals. CQR can change interval widths while
# leaving the median unchanged. Under test drift, inspect actual
# coverage rather than assuming it remains at the nominal level.
fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
for ax, metric, title in zip(
    axes.flat[:3],
    ["mae", "coverage_80", "width_80"],
    ["Point accuracy", "Empirical 80% coverage", "Interval width"],
    strict=True,
):
    means = summary.loc[METHODS, (metric, "mean")].to_numpy()
    stds = summary.loc[METHODS, (metric, "std")].to_numpy()
    ax.bar(
        np.arange(len(METHODS)),
        means,
        yerr=stds,
        color=COLORS,
        capsize=3,
        width=0.65,
    )
    ax.set_xticks(
        np.arange(len(METHODS)),
        METHODS,
        rotation=18,
        ha="right",
        fontsize=8,
    )
    ax.set_title(title)
    ax.set_ylabel(
        "Fraction" if metric == "coverage_80" else "Target units"
    )
    if metric == "coverage_80":
        ax.axhline(0.8, color="#253956", ls="--", lw=1)
        ax.set_ylim(0, 1.05)
    ax.spines[["top", "right"]].set_visible(False)
observed, predictions = example
ax = axes[1, 1]
steps = np.arange(1, H + 1)
ax.plot(steps, observed, "ko-", label="Observed", ms=4)
for name, color in zip(METHODS[1:], COLORS[1:], strict=True):
    q = predictions[name]
    ax.plot(steps, q[:, 1], color=color, label=name, lw=1.5)
    if name == "XTFT + CQR":
        ax.fill_between(
            steps, q[:, 0], q[:, 2], color=color, alpha=0.15
        )
ax.set(
    title="First test window, first seed",
    xlabel="Forecast horizon",
    ylabel="Target",
)
ax.legend(frameon=False, fontsize=7)
ax.spines[["top", "right"]].set_visible(False)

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
