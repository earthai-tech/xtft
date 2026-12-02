<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/earthai-tech/xtft/master/docs/_static/logo/xtft-logo-dark.svg">
    <img src="https://raw.githubusercontent.com/earthai-tech/xtft/master/docs/_static/logo/xtft-logo.svg" alt="XTFT: covariate-aware probabilistic forecasting" width="560"/>
  </picture>
  <br/>
  <em>Forecast many related time series at once, with static, observed and known-future inputs, and with intervals that keep the coverage they claim.</em>
  <br/><br/>
  <a href="https://pypi.org/project/xtft/"><img alt="PyPI" src="https://img.shields.io/pypi/v/xtft?label=PyPI&color=orange&logo=pypi&logoColor=white"/></a>
  <a href="https://doi.org/10.5281/zenodo.24753330"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.24753330.svg"/></a>
  <a href="https://github.com/earthai-tech/xtft/releases/latest"><img alt="Release" src="https://img.shields.io/github/v/release/earthai-tech/xtft?label=release&logo=github"/></a>
  <a href="https://github.com/earthai-tech/xtft/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/earthai-tech/xtft/actions/workflows/tests.yml/badge.svg?branch=master"/></a>
  <a href="https://codecov.io/gh/earthai-tech/xtft"><img alt="Coverage" src="https://codecov.io/gh/earthai-tech/xtft/branch/master/graph/badge.svg"/></a>
  <a href="https://xtft.readthedocs.io/en/latest/"><img alt="Docs" src="https://github.com/earthai-tech/xtft/actions/workflows/docs.yml/badge.svg?branch=master"/></a>
  <br/>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776ab?logo=python&logoColor=white"/>
  <img alt="Backends: PyTorch (default) | TensorFlow/Keras 3" src="https://img.shields.io/badge/backend-PyTorch%20%7C%20TensorFlow-ee4c2c?logo=pytorch&logoColor=white"/>
  <img alt="Devices" src="https://img.shields.io/badge/devices-CPU%20%7C%20CUDA%20%7C%20MPS-76b900?logo=nvidia&logoColor=white"/>
  <img alt="Platform" src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey"/>
  <br/>
  <a href="https://github.com/earthai-tech/xtft/actions/workflows/lint.yml"><img alt="Lint" src="https://github.com/earthai-tech/xtft/actions/workflows/lint.yml/badge.svg?branch=master"/></a>
  <a href="https://github.com/astral-sh/ruff"><img alt="Code style: ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json"/></a>
  <a href="https://numpydoc.readthedocs.io/"><img alt="Docstrings: numpydoc" src="https://img.shields.io/badge/docstrings-numpydoc-4dabcf"/></a>
  <a href="https://docs.pytest.org/"><img alt="Tested with pytest" src="https://img.shields.io/badge/tested%20with-pytest-0a9edc?logo=pytest&logoColor=white"/></a>
  <a href="https://opensource.org/licenses/BSD-3-Clause"><img alt="License: BSD-3-Clause" src="https://img.shields.io/badge/license-BSD--3--Clause-blue"/></a>
  <a href="https://github.com/earthai-tech/xtft/blob/master/CONTRIBUTING.md"><img alt="PRs welcome" src="https://img.shields.io/badge/PRs-welcome-brightgreen"/></a>
  <br/><br/>

**[Documentation](https://xtft.readthedocs.io)** ·
[Quick start](#-quick-start) ·
[Examples](https://xtft.readthedocs.io/en/latest/auto_examples/index.html) ·
[API](https://xtft.readthedocs.io/en/latest/api/index.html) ·
[Contributing](https://github.com/earthai-tech/xtft/blob/master/CONTRIBUTING.md)

</div>

---

## 🧭 Why XTFT?

Panels of related series often share covariates: sales of many
products with prices and promotions, electricity prices with load
forecasts, river flow in many basins with weather. **XTFT**, the
eXogenous-aware Temporal Fusion Transformer, is built for them. It
extends the Temporal Fusion Transformer where such panels break
it, and ships a calibration layer that works for **any** model.

| | |
|---|---|
| 🧩 **Three kinds of input** | static attributes, observed past covariates and inputs known in advance, weighed by variable selection at every step |
| 🌊 **Level shift** | reversible instance normalisation of each window, so forecasts follow a level never seen in training |
| 🕳️ **Missing inputs** | pass gaps as `NaN`; masks, a learned decay and missingness-aware embeddings handle them inside the model |
| 📐 **Non-crossing quantiles** | a monotone head returns ordered quantiles by construction |
| 🛰️ **Calibration** | split-conformal and adaptive conformal intervals for the forecasts of any model |
| 🛤️ **Whole-path bands** | bands that contain the entire forecast path with the stated probability |

## 🚀 Installation

```bash
pip install "xtft[torch]"
```

Requires **Python 3.10+**.

<details>
<summary><b>Optional extras, GPUs &amp; source install</b></summary>

| Extra | Installs | For |
|---|---|---|
| `torch` | PyTorch ≥ 2.1 | the XTFT model, training and inference |
| `tf` | TensorFlow 2.20 / Keras 3 | the Keras XTFT and TFT |
| `bench` | neuralforecast, statsforecast, LightGBM, … | the benchmark scripts |
| `test`, `docs` | pytest, Sphinx and extensions | tests and documentation |

For a GPU, install the PyTorch build matching your CUDA driver from
[pytorch.org](https://pytorch.org/get-started/locally/) first.

From the repository:

```bash
git clone https://github.com/earthai-tech/xtft.git
cd xtft
pip install -e ".[torch,dev,test]"
pytest
```

</details>

## ⚡ Quick start

```python
from xtft.nn import XTFT

model = XTFT(
    static_input_dim=4,
    dynamic_input_dim=5,       # past targets first, then covariates
    future_input_dim=2,
    forecast_horizon=24,
    quantiles=[0.1, 0.5, 0.9],
    instance_norm=True,
)
q = model(x_static, x_dynamic, x_future)   # (batch, 24, 3)
```

Shapes: `x_static` `(B, S)`, `x_dynamic` `(B, T, D)` with `NaN`
for missing values, `x_future` `(B, T + H, F)`.

<details>
<summary><b>From a data frame to trained forecasts</b></summary>

```python
import numpy as np
from xtft.data import PanelData, PanelSpec, WindowDataset
from xtft.nn import TrainConfig, fit, predict

# Long format: one row per series and time step.
spec = PanelSpec(static=("area",), past=("temp",), known=("dow_sin", "dow_cos"))
panel = PanelData.from_frame(df, spec)
val_start = panel.split_index(val_cutoff)     # per-series indices
test_start = panel.split_index(test_cutoff)
panel.fit_scaling(val_start)                  # training statistics only

T, H = 56, 14
first = np.zeros(panel.n_series, dtype=np.int64)
train_ds = WindowDataset(panel, panel.origins(first, val_start, T, H, 1), T, H)
val_ds = WindowDataset(panel, panel.origins(val_start - 1, test_start, T, H, 1), T, H)

history = fit(model, train_ds, val_ds, quantiles,
              TrainConfig(max_epochs=50, patience=5, device="auto"))
q_val = predict(model, val_ds)                # (N, H, O, K), scaled units
```

The full, runnable version is the example
[Forecast a panel of series](https://xtft.readthedocs.io/en/latest/auto_examples/plot_01_quickstart.html).

</details>

<details>
<summary><b>Calibrate the quantiles of any model</b></summary>

```python
from xtft.evaluation import (
    AdaptiveConformalCalibrator,
    SimultaneousConformalBand,
    path_coverage,
)

# Per-step intervals that adapt when errors drift.
aci = AdaptiveConformalCalibrator(quantiles, gamma=0.005)
q_cal = aci.fit(y_val, q_val).transform(y_test, q_test, times)

# A band that contains the whole forecast path 90% of the time.
band = SimultaneousConformalBand(quantiles, coverage=0.9)
lower, upper = band.fit(y_val, q_val).transform_online(y_test, q_test, times)
path_coverage(y_test, lower, upper)
```

Arrays only: `y` `(N, H)`, `q` `(N, H, K)`, `times` `(N,)`. For a
panel, calibrate each series separately.

</details>

<details>
<summary><b>Score and compare forecasters</b></summary>

```python
from xtft.evaluation import (
    diebold_mariano,
    evaluate_quantile_forecast,
    friedman_nemenyi,
)

evaluate_quantile_forecast(y_test, q_cal, quantiles)
# -> pinball, crps_q, coverage_80, winkler_80, mae, ...

diebold_mariano(crps_a, crps_b, horizon=1)   # two models
friedman_nemenyi(scores)                      # many models, many tasks
```

</details>

<details>
<summary><b>Training on GPU, mixed precision, long panels</b></summary>

```python
cfg = TrainConfig(
    device="auto",          # CUDA if available, else CPU ("mps" on Apple)
    amp="bf16",             # or "fp16" on CUDA
    steps_per_epoch=200,    # random batches per epoch for millions of windows
    seed=0,
)
```

</details>

<details>
<summary><b>Keras backend</b></summary>

`from xtft.nn import XTFT` follows the active backend: PyTorch by
default, Keras when TensorFlow is chosen, or when it is the only
framework installed.

```python
import xtft

xtft.set_backend("tensorflow")     # or XTFT_BACKEND=tensorflow
from xtft.nn import XTFT, TFT      # Keras classes
```

The PyTorch path never imports TensorFlow, and `xtft.evaluation` and
`xtft.data` import neither framework.

</details>

## 📚 Documentation

| | |
|---|---|
| [Getting started](https://xtft.readthedocs.io/en/latest/getting_started/index.html) | installation, first forecast, backends |
| [User guide](https://xtft.readthedocs.io/en/latest/user_guide/index.html) | data, the model and its equations, training, missing data, calibration, evaluation |
| [Examples](https://xtft.readthedocs.io/en/latest/auto_examples/index.html) | runnable scripts with figures, as Python files or notebooks |
| [API reference](https://xtft.readthedocs.io/en/latest/api/index.html) | every public class and function |

## 📊 Benchmarks

[`benchmarks/`](https://github.com/earthai-tech/xtft/blob/master/benchmarks/README.md) compares XTFT with TFT,
PatchTST, NBEATSx, DLinear, LSTM, LightGBM, LEAR and statistical
baselines under one protocol (same inputs, horizons, origins and
training budget; several seeds; shared metrics and calibration), on
electricity prices, retail sales, long-horizon series and CAMELS-US
streamflow.

```bash
pip install -e ".[torch,bench]"
python benchmarks/run.py --dataset EPF-DE --model xtft --horizon 24
```

## 🤝 Contributing

Issues and pull requests are welcome. See
[CONTRIBUTING.md](https://github.com/earthai-tech/xtft/blob/master/CONTRIBUTING.md) for the development setup, the
checks and the release process; work on the `dev` branch.

## 📝 Citing

A paper describing XTFT is under review. Until it is published,
please cite the software and, for the results of the paper, the
results archive:

- Kouadio, K. L., Liu, Z., Liu, R., Bizimana, P. C., Yang, G. and
  Liu, W. (2026). *XTFT: eXogenous-aware Temporal Fusion
  Transformer* (v0.1.0). Zenodo.
  [https://doi.org/10.5281/zenodo.24753330](https://doi.org/10.5281/zenodo.24753330)
- Kouadio, K. L., Liu, Z., Liu, R., Bizimana, P. C., Yang, G. and
  Liu, W. (2026). *Results and reproduction data for
  "Covariate-aware probabilistic forecasting with calibrated,
  shift-robust uncertainty"* (1.0). Zenodo.
  [https://doi.org/10.5281/zenodo.24753061](https://doi.org/10.5281/zenodo.24753061)

GitHub's *Cite this repository* button (from `CITATION.cff`) gives
the software citation in BibTeX and APA.

## ⚖️ Licence

BSD-3-Clause, see [LICENSE](https://github.com/earthai-tech/xtft/blob/master/LICENSE).
