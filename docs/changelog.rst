Changelog
=========

.. role:: change-feature
   :class: xtft-badge xtft-badge-feature

.. |Feature| replace:: :change-feature:`Feature`

.. role:: change-enhancement
   :class: xtft-badge xtft-badge-enhancement

.. |Enhancement| replace:: :change-enhancement:`Enhancement`

.. role:: change-fix
   :class: xtft-badge xtft-badge-fix

.. |Fix| replace:: :change-fix:`Fix`

.. role:: change-bug
   :class: xtft-badge xtft-badge-bug

.. |Bug| replace:: :change-bug:`Bug`

.. role:: change-tests
   :class: xtft-badge xtft-badge-tests

.. |Tests| replace:: :change-tests:`Tests`

.. role:: change-docs
   :class: xtft-badge xtft-badge-docs

.. |Docs| replace:: :change-docs:`Docs`

.. role:: change-api
   :class: xtft-badge xtft-badge-api

.. |API| replace:: :change-api:`API`

.. role:: change-build
   :class: xtft-badge xtft-badge-build

.. |Build| replace:: :change-build:`Build`

.. role:: change-benchmark
   :class: xtft-badge xtft-badge-benchmark

.. |Benchmark| replace:: :change-benchmark:`Benchmark`

.. role:: change-deprecation
   :class: xtft-badge xtft-badge-deprecation

.. |Deprecation| replace:: :change-deprecation:`Deprecation`

.. role:: change-breaking
   :class: xtft-badge xtft-badge-breaking

.. |Breaking| replace:: :change-breaking:`Breaking`

0.1.1 (2026-12-02)
------------------

* |Docs| Software and results archives on Zenodo: DOI badge and
  citations in the README, ``CITATION.cff`` and the documentation
  home page.

0.1.0 (2026-12-02)
------------------

First public version.

* |Feature| PyTorch XTFT with reversible instance normalisation, native
  handling of missing past inputs, batched variable selection,
  causal attention with learned recency windows, decoder-to-history
  attention and a non-crossing quantile head.
* |Feature| Training loop with early stopping, random-batch epochs, CPU, CUDA
  and ``mps`` devices and mixed precision.
* |Feature| Panel utilities: column roles, chronological splits, scaling,
  lazy windows, calendar features, seasonal periods.
* |Feature| Model-agnostic calibration: split-conformal quantile regression,
  adaptive conformal inference and whole-path bands.
* |Feature| Metrics, Diebold-Mariano and Friedman/Nemenyi tests.
* |Feature| Keras XTFT and TFT, behind the
  ``tensorflow`` backend.
* |Benchmark| Benchmark scripts for electricity prices, retail sales,
  long-horizon series and CAMELS-US streamflow.

* |Docs| Refresh the documentation homepage with animated capability
  diagrams, a six-example gallery with hover descriptions, responsive
  layouts and consistent heading styles. Add prompt visibility and
  install-command copy controls.
* |Docs| Place Development, Contributing and Changelog in the More menu
  and keep the version switcher beside the logo.
* |Docs| Add a numbered User guide contents tree, searchable API tables,
  changelog badges and a GitHub sidebar card.
* |Enhancement| Expand the runnable example gallery to eighteen examples,
  including controlled model comparisons and a multi-seed pipeline
  evaluation with separate selection and calibration periods.
* |Docs| Replace repeated comparison bar charts with horizon curves,
  paired errors, interval diagnostics and annotated maps. Add examples
  of variable selection, learned recency windows and scale attribution,
  with numerical interpretations and explicit limits on their meaning.
