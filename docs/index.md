---
html_theme.sidebar_secondary.remove: true
---

<!-- # SAGEflex -->

```{raw} html
<section class="sf-hero" aria-labelledby="sf-hero-title">
  <div class="sf-hero-copy">
    <div class="sf-hero-brand" role="img" aria-label="SAGEflex">
      <img class="sf-brand-light" src="_static/brand/sageflex-logo-light.svg" alt="">
      <img class="sf-brand-dark" src="_static/brand/sageflex-logo-dark.svg" alt="">
    </div>
    <div class="sf-eyebrow"><span></span> JAX-native multi-agent research</div>
    <a class="sf-maturity" href="api-stability.html">Pre-1.0 · research software</a>
    <h1 id="sf-hero-title">Control and coordination of<br><em>grid-edge flexibility.</em></h1>
    <p class="sf-hero-lead">
      <strong>SAGEflex</strong> — Scaling-up Agents-based Grid-Edge
      Flexibility — is a JAX-native research platform for studying how
      multi-agent learning coordinates grid-edge flexibility.
    </p>
    <div class="sf-actions">
      <a class="sf-button sf-button-primary" href="quickstart.html">Run the CPU quickstart <span>→</span></a>
      <a class="sf-button sf-button-secondary" href="tutorials/04_training_tutorial_1.html">See a trained GPU run</a>
    </div>
    <nav class="sf-hero-links" aria-label="Research documentation">
      <a href="installation.html">Installation</a>
      <a href="concepts/index.html">Concepts</a>
      <a href="reference/index.html">Reference</a>
      <a href="reproducibility/index.html">Benchmarks</a>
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
    <h2 id="sf-quickstart-title">Run the complete workflow on traceable real-world profiles.</h2>
    <p>
      Use the <a href="reference/data.html">default dataset with documented sources</a>:
      20 CLNR residential-demand traces, Oxford solar and temperature series
      from Renewables.ninja, and Octopus Agile prices.
      Then verify the data, train, evaluate, and plot dispatch.
      The sources cover different years. The smoke run checks these operations,
      not policy convergence.
    </p>
    <a class="sf-text-link" href="quickstart.html">Follow the measured quickstart <span>→</span></a>
    <a class="sf-text-link" href="tutorials/04_training_tutorial_1.html">Inspect the full GPU training run <span>→</span></a>
  </div>
  <div class="sf-terminal" role="region" aria-label="Quickstart commands">
    <div class="sf-terminal-bar"><i></i><i></i><i></i><span>terminal</span></div>
    <pre><code><b>$</b> uv run sageflex init-data \
    --config conf/hems/ippo_smoke_2node.py
<b>$</b> uv run sageflex verify-data data/hems \
    --config conf/hems/ippo_smoke_2node.py
<b>$</b> uv run sageflex train \
    conf/hems/ippo_smoke_2node.py</code></pre>
    <div class="sf-terminal-output"><span>✓</span> versioned run bundle ready for evaluation</div>
  </div>
</section>
```

```{raw} html
<section class="sf-section sf-rollout" aria-labelledby="sf-rollout-title">
  <div class="sf-section-copy">
    <div class="sf-kicker">Executable grid rollout</div>
    <h2 id="sf-rollout-title">Inspect dispatch in its physical context.</h2>
    <p>
      This animation is generated from one seeded 24-step DistNet rollout.
      It combines device net load, bus voltage, line loading, and substation
      power without running a second simulation.
    </p>
    <p class="sf-rollout-note">
      The tutorial uses random actions to run the environment.
      This animation is a visualization example, not a trained-policy result.
    </p>
    <a class="sf-text-link" href="tutorials/03_distnet_tutorial.html">Reproduce the animation in Tutorial 3 <span>→</span></a>
  </div>
  <figure class="sf-rollout-figure">
    <img
      src="_static/tutorials/distnet-rollout.gif"
      alt="Animated IEEE 13-bus rollout showing device net load, bus voltage, line loading, and substation power"
      loading="lazy"
    >
    <figcaption>One rollout, shown as synchronized network state and telemetry.</figcaption>
  </figure>
</section>
```

```{raw} html
<section class="sf-section sf-surface" aria-labelledby="sf-surface-title">
  <div class="sf-section-heading">
    <div class="sf-kicker">Experiment structure</div>
    <h2 id="sf-surface-title">Three parts you configure explicitly.</h2>
  </div>
  <div class="sf-surface-grid">
    <article>
      <span class="sf-number">01</span>
      <h3>Environment</h3>
      <p><code>hems</code> · <code>distnet</code> · <code>trans_distnet</code></p>
      <a href="how-to/add-environment.html">Customize observations and rewards →</a>
    </article>
    <article>
      <span class="sf-number">02</span>
      <h3>Algorithm</h3>
      <p><code>ippo</code> · <code>mappo</code> · <code>qmix</code> · <code>prdl-*</code></p>
      <a href="how-to/add-algorithm.html">Add a project-local algorithm →</a>
    </article>
    <article>
      <span class="sf-number">03</span>
      <h3>Data</h3>
      <p>Traceable real-world defaults · verified CSV · shared, sampled, or unique assignment</p>
      <a href="how-to/manage-data.html">Prepare a reusable dataset →</a>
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
    <a class="sf-path-card" href="tutorials/01_env_blocks_tutorial.html">
      <span>New to the system</span>
      <h3>Understand devices, meters, and network blocks</h3>
      <p>Follow the power flow from a home to the grid before you change training code.</p>
      <strong>Begin Tutorial 1 →</strong>
    </a>
    <a class="sf-path-card sf-path-featured" href="tutorials/04_training_tutorial_1.html">
      <span>Ready to train</span>
      <h3>Train, validate, evaluate, and plot dispatch</h3>
      <p>Train and evaluate a policy. Keep test data separate from training and model selection.</p>
      <strong>Begin Tutorial 4 →</strong>
    </a>
    <a class="sf-path-card" href="tutorials/10_custom_algorithm.html">
      <span>Building new methods</span>
      <h3>Map your own algorithm directly to its equations</h3>
      <p>Use the complete MADDPG example to add an algorithm in your project directory.</p>
      <strong>Begin Tutorial 10 →</strong>
    </a>
  </div>
</section>
```

```{toctree}
:maxdepth: 2
:caption: Start Here
:hidden:

start-here/index
```

```{toctree}
:maxdepth: 2
:caption: Tutorials
:hidden:

tutorials/index
```

```{toctree}
:maxdepth: 2
:caption: How-to Guides
:hidden:

how-to/index
```

```{toctree}
:maxdepth: 2
:caption: Concepts
:hidden:

concepts/index
```

```{toctree}
:maxdepth: 2
:caption: Reference
:hidden:

reference/index
```

```{toctree}
:maxdepth: 2
:caption: Benchmarks and Reproducibility
:hidden:

reproducibility/index
```

```{toctree}
:maxdepth: 2
:caption: Contributing
:hidden:

contributing
```

```{toctree}
:maxdepth: 2
:caption: About
:hidden:

about/index
```
