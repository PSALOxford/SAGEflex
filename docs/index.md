---
html_theme.sidebar_secondary.remove: true
---

<!-- # SAGEflex -->

```{raw} html
<section class="sf-hero" aria-labelledby="sf-hero-title">
  <div class="sf-hero-copy">
    <div class="sf-hero-brand" role="img" aria-label="SAGEflex">
      <img class="sf-brand-light" src="_static/brand/sageflex-logo-light.svg" alt="">
      <img class="sf-brand-dark dark-light" src="_static/brand/sageflex-logo-dark.svg" alt="">
    </div>
    <div class="sf-eyebrow"><span></span> JAX-native multi-agent research</div>
    <a class="sf-maturity" href="api-stability.html">Pre-1.0 · research software</a>
    <h1 id="sf-hero-title"><span>Control and coordination of</span><br><em>grid-edge flexibility</em></h1>
    <p class="sf-hero-lead">
      <strong>SAGEflex: A Platform for at Scale Agent-based Grid-Edge Flexibility</strong>.
      Built on JAX for multi-agent control and coordination.
    </p>
    <div class="sf-actions">
      <a class="sf-button sf-button-primary" href="quickstart.html">Run the CPU quickstart <span>→</span></a>
      <a class="sf-button sf-button-secondary" href="tutorials/2_01_training_hems_ippo.html">See a trained GPU run</a>
    </div>
    <nav class="sf-hero-links" aria-label="Research documentation">
      <a href="installation.html">Installation</a>
      <a href="tutorials/index.html">Tutorials</a>
      <a href="reference/index.html">Functions</a>
      <a href="reference/algorithms.html">Algorithms</a>
      <a href="reference/environments.html">Environments</a>
    </nav>
  </div>

  <div class="sf-grid-visual">
    <img
      class="sf-grid-animation"
      src="_static/brand/sageflex-grid-animation.svg"
      alt="SAGEflex simulating and coordinating large populations of grid-edge agents across distribution and transmission networks"
    >
  </div>
</section>
```

```{raw} html
<section class="sf-section sf-quickstart" aria-labelledby="sf-quickstart-title">
  <div class="sf-section-copy">
    <div class="sf-kicker">Verified real-world data</div>
    <h2 id="sf-quickstart-title">Train and evaluate with real-world profiles.</h2>
    <p>
      Use the <a href="reference/data.html">default dataset with documented sources</a>:
      20 CLNR residential-demand traces, Oxford solar and temperature series
      from Renewables.ninja, and Octopus Agile prices.
      Then verify the data, train, evaluate, and plot dispatch.
      The sources cover different years. The smoke run checks these operations,
      not policy convergence.
    </p>
    <a class="sf-text-link" href="quickstart.html">Run the CPU quickstart <span>→</span></a>
    <a class="sf-text-link" href="tutorials/2_01_training_hems_ippo.html">Train on the three sites from Figure 4 <span>→</span></a>
  </div>
  <div class="sf-terminal" role="region" aria-label="Quickstart commands">
    <div class="sf-terminal-bar"><i></i><i></i><i></i><span>terminal</span></div>
    <pre><code><b>$</b> uv run sageflex init-data --config conf/hems/ippo_smoke_2node.py
<b>$</b> uv run sageflex verify-data data/hems --config conf/hems/ippo_smoke_2node.py
<b>$</b> uv run sageflex train conf/hems/ippo_smoke_2node.py</code></pre>
    <div class="sf-terminal-output"><span>✓</span> versioned run bundle ready for evaluation</div>
  </div>
</section>
```

```{raw} html
<section class="sf-section sf-rollout" aria-labelledby="sf-rollout-title">
  <div class="sf-section-copy">
    <div class="sf-kicker">Trained policy dispatch</div>
    <h2 id="sf-rollout-title">Policy dispatch across four environments.</h2>
    <p>
      GradMAP policies on held-out profiles, rendered with one reusable tool.
      These saved network runs used cuDSS; new configs default to JAX native direct. HEMS has no power-flow solver.
    </p>
    <p class="sf-rollout-note">
      Single-seed examples, not safety guarantees or algorithm comparisons.
      Bus colors show voltage; device colors show net power. Each image links to its full-size animation.
    </p>
    <a class="sf-text-link" href="reproducibility/policy-gallery.html">Configs, commands, and measured results <span>→</span></a>
  </div>
  <div class="sf-policy-gallery">
    <figure>
      <a href="_static/gallery/hems.gif"><picture>
        <source media="(prefers-reduced-motion: reduce)" srcset="_static/gallery/hems.png">
        <img src="_static/gallery/hems.gif" alt="Trained HEMS policy: agent and device exchange, dispatch, and stored energy" loading="lazy" width="1550" height="1180">
      </picture></a>
      <figcaption>HEMS · 3 heterogeneous agents</figcaption>
    </figure>
    <figure>
      <a href="_static/gallery/ieee13.gif"><picture>
        <source media="(prefers-reduced-motion: reduce)" srcset="_static/gallery/ieee13.png">
        <img src="_static/gallery/ieee13.gif" alt="Trained IEEE13 policy: bus voltage, line loading, and device power" loading="lazy" width="1550" height="1180">
      </picture></a>
      <figcaption>IEEE13 · 10 battery sites</figcaption>
    </figure>
    <figure>
      <a href="_static/gallery/ieee123.gif"><picture>
        <source media="(prefers-reduced-motion: reduce)" srcset="_static/gallery/ieee123.png">
        <img src="_static/gallery/ieee123.gif" alt="Trained IEEE123 policy: 60 agents on the complete feeder topology" loading="lazy" width="1550" height="1180">
      </picture></a>
      <figcaption>IEEE123 · 60 heterogeneous agents</figcaption>
    </figure>
    <figure>
      <a href="_static/gallery/transdistnet.gif"><picture>
        <source media="(prefers-reduced-motion: reduce)" srcset="_static/gallery/transdistnet.png">
        <img src="_static/gallery/transdistnet.gif" alt="Trained coupled policy: case30 transmission mesh and three IEEE13 feeders" loading="lazy" width="1550" height="1180">
      </picture></a>
      <figcaption>Case30 + 3 IEEE13 feeders · 9 agents</figcaption>
    </figure>
  </div>
</section>
```

```{raw} html
<section class="sf-section sf-surface" aria-labelledby="sf-surface-title">
  <div class="sf-section-heading">
    <div class="sf-kicker">Key features</div>
    <h2 id="sf-surface-title">Try the features in a notebook.</h2>
  </div>
  <div class="sf-surface-grid">
    <article>
      <span class="sf-number">01</span>
      <h3>Heterogeneous agents</h3>
      <p>Batch agents with different observation/action sizes. Choose independent or shared parameters.</p>
      <a href="tutorials/2_09_training_distnet_mappo_heterogeneous.html">Compare MAPPO weight sharing →</a>
    </article>
    <article>
      <span class="sf-number">02</span>
      <h3>Differentiable power flow</h3>
      <p>Solve three-phase distribution and balanced transmission models on CPU or GPU.</p>
      <a href="tutorials/5_standalone_power_flow.html">Solve and differentiate a case →</a>
    </article>
    <article>
      <span class="sf-number">03</span>
      <h3>Reusable profile data</h3>
      <p>Use the real-world defaults or import your own profiles, then reuse them across experiment sizes.</p>
      <a href="tutorials/1_dataset.html">Prepare a dataset →</a>
    </article>
  </div>
</section>
```

```{raw} html
<section class="sf-section sf-paths" aria-labelledby="sf-paths-title">
  <div class="sf-section-heading">
    <div class="sf-kicker">Documentation</div>
    <h2 id="sf-paths-title">Choose a starting point.</h2>
  </div>
  <div class="sf-path-grid">
    <a class="sf-path-card" href="tutorials/1_dataset.html">
      <span>Data</span>
      <h3>Prepare and verify profiles</h3>
      <p>Plot the default data and convert profiles from HEDGE. Check the units and the time axis.</p>
      <strong>Open the dataset notebook →</strong>
    </a>
    <a class="sf-path-card sf-path-featured" href="tutorials/index.html">
      <span>Ready to train</span>
      <h3>Train, validate, evaluate, and plot dispatch</h3>
      <p>Train and evaluate a policy. Keep test data separate from training and model selection.</p>
      <strong>Choose an environment and a learner →</strong>
    </a>
    <a class="sf-path-card" href="tutorials/4_customisation.html">
      <span>Building new methods</span>
      <h3>Build a charging project</h3>
      <p>Add an EV charger and tune your own MADDPG learner. See how a shared import limit changes charging times.</p>
      <strong>Open the project notebook →</strong>
    </a>
  </div>
</section>
```

```{toctree}
:maxdepth: 2
:caption: Installation
:hidden:

installation
```

```{toctree}
:maxdepth: 2
:caption: Tutorials
:hidden:

tutorials/index
```

```{toctree}
:maxdepth: 2
:caption: Functions
:hidden:

reference/index
```

```{toctree}
:maxdepth: 2
:caption: Algorithms
:hidden:

reference/algorithms
```

```{toctree}
:maxdepth: 2
:caption: Environments
:hidden:

reference/environments
```
