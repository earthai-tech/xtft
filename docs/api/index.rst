:html_theme.sidebar_secondary.remove:

.. rst-class:: xtft-api-index

API reference
=============

Browse XTFT classes and functions, from model construction and training
to data preparation, calibration and evaluation. Select an object to see
its parameters, methods and examples.

.. raw:: html

   <div class="xtft-api-tools" hidden>
     <div class="xtft-api-search-field">
       <label for="xtft-api-search">Search the API</label>
       <div class="xtft-api-search-box"><svg viewBox="0 0 20 20" width="18" height="18" aria-hidden="true"><circle cx="8.5" cy="8.5" r="5.5"/><path d="m13 13 4 4"/></svg>
         <input id="xtft-api-search" type="search" placeholder="Name, module or description..." aria-describedby="xtft-api-help" autocomplete="off" spellcheck="false"/>
       </div>
     </div>
     <div class="xtft-api-category-field"><label for="xtft-api-category">Category</label><select id="xtft-api-category"><option value="">All categories</option></select></div>
     <button type="button" class="xtft-api-clear">Clear filters</button>
     <p id="xtft-api-help">Try <code>quantile</code>, <code>window</code> or <code>xtft.evaluation</code>. Search matches all words.</p>
   </div>
   <p class="xtft-api-results" role="status" aria-live="polite" aria-atomic="true"></p>
   <div class="xtft-api-empty" hidden><strong>No matching API entries</strong><p>Try a shorter name or choose another category.</p><button type="button" class="xtft-api-reset">Show all entries</button></div>

Model and training
------------------

.. currentmodule:: xtft.nn.torch

.. autosummary::
   :toctree: generated/
   :nosignatures:

   models.XTFT
   trainer.TrainConfig
   trainer.fit
   trainer.predict

Probabilistic output
--------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   probabilistic.NonCrossingQuantileHead
   probabilistic.QuantileLoss
   probabilistic.pinball_loss
   probabilistic.validate_quantiles

Layers
------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   layers.GatedResidualNetwork
   layers.GatedLinearUnit
   layers.VariableSelection
   layers.LocalWindowAttention
   layers.CrossScaleAttention
   layers.MultiResolutionEncoder
   layers.AntiAliasedDecimator
   layers.windowed_sinc_lowpass
   layers.MissingValueDecay
   layers.observation_features

Data
----

.. currentmodule:: xtft.data

.. autosummary::
   :toctree: generated/
   :nosignatures:

   PanelSpec
   PanelData
   WindowDataset
   rolling_origins
   add_calendar_features
   dominant_periods

Calibration
-----------

.. currentmodule:: xtft.evaluation

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ConformalQuantileCalibrator
   AdaptiveConformalCalibrator
   SimultaneousConformalBand
   path_coverage
   conformal_margin

Metrics
-------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   evaluate_quantile_forecast
   pinball
   crps_from_quantiles
   coverage
   mean_width
   interval_score
   interval_pairs
   calibration_curve
   mae
   rmse
   mase
   seasonal_scale

Statistical tests
-----------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   diebold_mariano
   DieboldMarianoResult
   friedman_nemenyi
   FriedmanNemenyiResult

Backends
--------

.. currentmodule:: xtft

.. autosummary::
   :toctree: generated/
   :nosignatures:

   get_backend
   set_backend
   use_backend
   available_backends
