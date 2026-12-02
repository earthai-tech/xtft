:html_theme.sidebar_secondary.remove:

.. title:: xtft: covariate-aware probabilistic forecasting

.. rst-class:: xh-document-title

XTFT documentation
##################

.. raw:: html

   <section class="xh-hero">
     <div class="xh-hero-text">
       <p class="xh-kicker">Probabilistic time-series forecasting</p>
       <h1 class="xh-headline">Forecast panels
         <span>with calibrated uncertainty.</span></h1>
       <p class="xh-lede">Bring static, historical and known-future inputs together.
         Forecast multiple series, handle missing observations, and
         calibrate uncertainty with one Python toolkit.</p>
       <div class="xh-actions">
         <a class="xh-btn xh-btn-primary"
            href="getting_started/index.html">Get started</a>
         <a class="xh-btn" href="auto_examples/index.html">Examples</a>
         <a class="xh-btn"
            href="https://github.com/earthai-tech/xtft">GitHub</a>
       </div>
       <ul class="xh-highlights" aria-label="Key capabilities">
         <li>Covariate-aware forecasts</li>
         <li>Ordered quantiles</li>
         <li>Model-agnostic calibration</li>
       </ul>
       <div class="xh-install"><span class="xh-prompt" aria-hidden="true">$</span>
         <code>pip install "xtft[torch]"</code>
         <button type="button" class="xh-install-copy" aria-label="Copy install command" title="Copy install command">
           <svg viewBox="0 0 20 20" width="15" height="15" aria-hidden="true"><rect x="7" y="7" width="10" height="10" rx="2"/><path d="M12 7V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v5a2 2 0 0 0 2 2h2"/></svg>
         </button><span class="xh-install-feedback" role="status"></span></div>
     </div>
     <figure class="xh-hero-art">
       <figcaption><span class="xh-kicker">From history to horizon</span>
         <strong>Understand the uncertainty.</strong></figcaption>

.. raw:: html
   :file: _static/hero.html

.. raw:: html

       <p class="xh-art-note">Illustrative forecast &middot; nested quantile bands</p>
     </figure>
   </section>

   <p class="xh-workflow-label">From data to a trusted forecast</p>
   <section class="xh-flow" aria-label="Workflow">
     <a class="xh-step" href="user_guide/data.html">
       <span class="xh-num">1</span><strong>Panel</strong>
       <span>long-format data, column roles, windows</span></a>
     <a class="xh-step" href="user_guide/model.html">
       <span class="xh-num">2</span><strong>XTFT</strong>
       <span>non-crossing quantiles for every step</span></a>
     <a class="xh-step" href="user_guide/calibration.html">
       <span class="xh-num">3</span><strong>Calibrate</strong>
       <span>conformal intervals and whole-path bands</span></a>
     <a class="xh-step" href="user_guide/evaluation.html">
       <span class="xh-num">4</span><strong>Evaluate</strong>
       <span>proper scores and significance tests</span></a>
   </section>

XTFT in motion
==============

From mixed inputs to calibrated intervals: three animated views of the workflow.

.. raw:: html
   :file: _static/capabilities.html

Built for real-world time series
================================

From panel data to calibrated forecasts: use the complete workflow,
or bring the calibration and evaluation tools to your own model.

.. grid:: 1 2 3 3
   :gutter: 4
   :class-container: xh-features

   .. grid-item::

      :octicon:`stack;1.6em;xh-icon`

      **Three kinds of input**

      Static, observed past and known-future inputs, weighed by
      variable selection at every step.

   .. grid-item::

      :octicon:`pulse;1.6em;xh-icon`

      **Level shift**

      Each window is standardised by its own history, so the
      forecast follows a level never seen in training.

   .. grid-item::

      :octicon:`filter;1.6em;xh-icon`

      **Missing inputs**

      Gaps go in as ``NaN``; masks and a learned decay handle them
      inside the network.

   .. grid-item::

      :octicon:`graph;1.6em;xh-icon`

      **Ordered quantiles**

      A monotone head: quantiles never cross, by construction.

   .. grid-item::

      :octicon:`shield-check;1.6em;xh-icon`

      **Calibration for any model**

      Split-conformal and adaptive conformal intervals that
      follow drifting errors.

   .. grid-item::

      :octicon:`git-compare;1.6em;xh-icon`

      **Fair comparisons**

      One metric and test suite for every model: CRPS, coverage,
      Diebold-Mariano, Friedman/Nemenyi.

From the gallery
================

.. raw:: html

   <div class="xh-gallery">
     <a class="xh-gallery-card" href="auto_examples/plot_01_quickstart.html">
       <div class="xh-gallery-visual">
         <img src="_images/sphx_glr_plot_01_quickstart_thumb.png" alt="" loading="lazy"/>
         <div class="xh-gallery-detail"><span class="xh-gallery-tag">Model & inputs</span>
           <p>Train XTFT with static, historical and calendar inputs, then inspect quantile forecasts across a panel.</p><span class="xh-gallery-cta">Explore example &#8594;</span></div>
       </div>
       <span class="xh-gallery-title">Forecast a panel of series</span>
     </a>
     <a class="xh-gallery-card" href="auto_examples/plot_02_missing_data.html">
       <div class="xh-gallery-visual">
         <img src="_images/sphx_glr_plot_02_missing_data_thumb.png" alt="" loading="lazy"/>
         <div class="xh-gallery-detail"><span class="xh-gallery-tag">Resilient forecasting</span>
           <p>Explore missing observations, learned masks and window normalisation when the data level changes.</p><span class="xh-gallery-cta">Explore example &#8594;</span></div>
       </div>
       <span class="xh-gallery-title">Missing inputs and level shifts</span>
     </a>
     <a class="xh-gallery-card" href="auto_examples/plot_03_calibration.html">
       <div class="xh-gallery-visual">
         <img src="_images/sphx_glr_plot_03_calibration_thumb.png" alt="" loading="lazy"/>
         <div class="xh-gallery-detail"><span class="xh-gallery-tag">Uncertainty</span>
           <p>Compare conformal corrections and adaptive intervals as forecast errors change over time.</p><span class="xh-gallery-cta">Explore example &#8594;</span></div>
       </div>
       <span class="xh-gallery-title">Calibrate any quantile forecast</span>
     </a>
     <a class="xh-gallery-card" href="auto_examples/plot_04_compare_forecasters.html">
       <div class="xh-gallery-visual">
         <img src="_images/sphx_glr_plot_04_compare_forecasters_thumb.png" alt="" loading="lazy"/>
         <div class="xh-gallery-detail"><span class="xh-gallery-tag">Evaluation</span>
           <p>Score models consistently and compare their losses with statistical tests and critical-difference ranks.</p><span class="xh-gallery-cta">Explore example &#8594;</span></div>
       </div>
       <span class="xh-gallery-title">Compare forecasters</span>
     </a>
     <a class="xh-gallery-card" href="auto_examples/plot_05_horizon_coverage.html">
       <div class="xh-gallery-visual">
         <img src="_images/sphx_glr_plot_05_horizon_coverage_thumb.png" alt="" loading="lazy"/>
         <div class="xh-gallery-detail"><span class="xh-gallery-tag">Calibration diagnostics</span>
           <p>See how horizon-specific conformal margins correct narrow intervals on an independent synthetic test set.</p><span class="xh-gallery-cta">Explore example &#8594;</span></div>
       </div>
       <span class="xh-gallery-title">Coverage at every horizon</span>
     </a>
     <a class="xh-gallery-card" href="auto_examples/plot_06_rolling_evaluation.html">
       <div class="xh-gallery-visual">
         <img src="_images/sphx_glr_plot_06_rolling_evaluation_thumb.png" alt="" loading="lazy"/>
         <div class="xh-gallery-detail"><span class="xh-gallery-tag">Chronological validation</span>
           <p>Visualise rolling forecast origins, available history and future targets before building an evaluation.</p><span class="xh-gallery-cta">Explore example &#8594;</span></div>
       </div>
       <span class="xh-gallery-title">Design a rolling evaluation</span>
     </a>
   </div>

Where to next
=============

.. raw:: html

   <div class="xh-next">
     <a href="getting_started/first_forecast.html"><strong>First
       forecast</strong><span>From a data frame to calibrated
       quantiles in six steps.</span></a>
     <a href="user_guide/index.html"><strong>User guide</strong>
       <span>The model and its equations, training, missing data,
       calibration, evaluation.</span></a>
     <a href="api/index.html"><strong>API reference</strong>
       <span>Every public class and function, with examples.</span></a>
     <a href="user_guide/benchmarks.html"><strong>Benchmarks</strong>
       <span>Reproduce the comparison with other forecasters.</span></a>
   </div>

.. rst-class:: xh-footnote

A paper describing XTFT is under review; until it is published,
please cite the software,
`doi:10.5281/zenodo.24753330 <https://doi.org/10.5281/zenodo.24753330>`_,
and for the results of the paper the results archive,
`doi:10.5281/zenodo.24753061 <https://doi.org/10.5281/zenodo.24753061>`_.
xtft is released under the BSD 3-Clause licence. This
documentation describes version |release|.

.. toctree::
   :hidden:
   :maxdepth: 5

   getting_started/index
   user_guide/index
   auto_examples/index
   api/index
   development/index
   development/contributing
   changelog
