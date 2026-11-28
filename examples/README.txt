Examples
========

Runnable examples with synthetic data and downloadable Python scripts
and notebooks. Start with the panel quickstart, then explore individual
parts of the workflow. The small training runs illustrate the API;
they are not tuned benchmarks.

* **Start forecasting:** panel quickstart, missing data and level shifts.
* **Prepare inputs:** calendar encodings, seasonal periods, train-only
  scaling and multi-target windows.
* **Quantify uncertainty:** conformal calibration, horizon coverage,
  reliability and sharpness.
* **Evaluate models:** rolling origins and statistical comparisons.

What differentiates XTFT?
-------------------------

Four controlled comparisons explore where its features matter:

* :doc:`plot_11_known_future_comparison`: XTFT and ridge baselines
  with and without access to planned future inputs.
* :doc:`plot_12_level_shift_comparison`: window normalisation,
  persistence and fixed-scale translation responses.
* :doc:`plot_13_missing_input_comparison`: native missing-input
  handling versus mean filling and last-value persistence.
* :doc:`plot_14_quantile_head_comparison`: monotone versus independent
  quantile outputs under shared raw projection weights.

The comparisons use synthetic data and small CPU models. They isolate
specific mechanisms; they do not establish a ranking over forecasting
methods. For broader model comparisons, see :doc:`/user_guide/benchmarks`.

A complete evaluation protocol
-------------------------------

:doc:`plot_15_pipeline_benchmark` brings the pieces together: three seeds,
four chronological periods, selection and calibration on separate
observations, matched-input baselines, and a summary of accuracy,
coverage, interval width, proper interval scores and runtime.

Inspect a fitted XTFT
---------------------

* :doc:`plot_16_variable_selection` maps selection-weight axes to the
  original column names and separates routing from predictive importance.
* :doc:`plot_17_attention_windows` converts learned recency windows to
  original time units and distinguishes bias factors from full attention.
* :doc:`plot_18_scale_attribution` compares scale attention mass with
  memory-token shares and explains why attribution is not an ablation.
