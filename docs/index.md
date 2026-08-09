---
html_theme.sidebar_secondary.remove: true
---

# SAGEflex

```{raw} html
<section class="sf-hero" aria-labelledby="sf-hero-title">
  <div class="sf-hero-copy">
    <div class="sf-hero-brand" role="img" aria-label="SAGEflex">
      <img class="sf-brand-light" src="_static/brand/sageflex-logo-light.png" alt="">
      <img class="sf-brand-dark" src="_static/brand/sageflex-logo-dark.png" alt="">
    </div>
    <div class="sf-eyebrow"><span></span> Multi-agent energy systems in JAX</div>
    <h1 id="sf-hero-title">Control and coordination<br><em>from homes to grids.</em></h1>
    <p class="sf-hero-lead">
      SAGEflex connects device models, grid environments, time-series data,
      and multi-agent learning in one reproducible experiment workflow.
    </p>
    <div class="sf-actions">
      <a class="sf-button sf-button-primary" href="installation.html">Install SAGEflex <span>→</span></a>
      <a class="sf-button sf-button-secondary" href="tutorials/index.html">Explore tutorials</a>
    </div>
  </div>

  <div class="sf-grid-visual" aria-label="Homes connected through distribution and transmission networks">
    <div class="sf-visual-label">environment topology</div>
    <svg viewBox="0 0 560 430" role="img" aria-labelledby="sf-grid-title sf-grid-desc">
      <title id="sf-grid-title">SAGEflex grid hierarchy</title>
      <desc id="sf-grid-desc">Three homes connect to a distribution feeder, which is embedded in a transmission system.</desc>
      <defs>
        <linearGradient id="sf-line" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="#22c55e"/>
          <stop offset="0.52" stop-color="#00b2ff"/>
          <stop offset="1" stop-color="#7c3aed"/>
        </linearGradient>
        <filter id="sf-glow" x="-100%" y="-100%" width="300%" height="300%">
          <feGaussianBlur stdDeviation="5" result="blur"/>
          <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
        </filter>
      </defs>

      <g class="sf-grid-lines" fill="none" stroke="url(#sf-line)" stroke-width="3">
        <path d="M280 112 L280 188"/>
        <path d="M280 252 L280 335"/>
        <path d="M280 292 L105 292 L105 335"/>
        <path d="M280 292 L455 292 L455 335"/>
      </g>
      <g class="sf-grid-flow" fill="none" stroke="#8bddff" stroke-width="3" stroke-linecap="round">
        <path d="M280 112 L280 188"/>
        <path d="M280 252 L280 292 L105 292 L105 335"/>
        <path d="M280 252 L280 335"/>
        <path d="M280 252 L280 292 L455 292 L455 335"/>
      </g>

      <g class="sf-node sf-node-transmission">
        <rect x="174" y="38" width="212" height="74" rx="20"/>
        <circle cx="214" cy="75" r="14"/>
        <path d="M205 75h18M214 66v18"/>
        <text x="244" y="70">Transmission</text>
        <text class="sf-node-sub" x="244" y="90">system state + constraints</text>
      </g>

      <g class="sf-node sf-node-distribution">
        <rect x="150" y="188" width="260" height="64" rx="20"/>
        <path d="M191 213h28M191 227h28M198 206v28M212 206v28"/>
        <text x="242" y="215">Distribution feeder</text>
        <text class="sf-node-sub" x="242" y="235">three-phase network block</text>
      </g>

      <g class="sf-node sf-node-home">
        <rect x="35" y="335" width="140" height="62" rx="18"/>
        <path d="M71 370v-15l17-13 17 13v15h-11v-14H82v14z"/>
        <text x="116" y="360">Home 0</text><text class="sf-node-sub" x="116" y="380">battery · HP</text>
      </g>
      <g class="sf-node sf-node-home">
        <rect x="210" y="335" width="140" height="62" rx="18"/>
        <path d="M246 370v-15l17-13 17 13v15h-11v-14h-12v14z"/>
        <text x="291" y="360">Home 1</text><text class="sf-node-sub" x="291" y="380">solar · load</text>
      </g>
      <g class="sf-node sf-node-home">
        <rect x="385" y="335" width="140" height="62" rx="18"/>
        <path d="M421 370v-15l17-13 17 13v15h-11v-14h-12v14z"/>
        <text x="466" y="360">Home 2</text><text class="sf-node-sub" x="466" y="380">local policy</text>
      </g>
      <circle class="sf-pulse" cx="280" cy="292" r="6" filter="url(#sf-glow)"/>
    </svg>
  </div>
</section>
```

```{raw} html
<section class="sf-section sf-quickstart" aria-labelledby="sf-quickstart-title">
  <div class="sf-section-copy">
    <div class="sf-kicker">Quickstart</div>
    <h2 id="sf-quickstart-title">One workflow from data to dispatch.</h2>
    <p>
      Initialize and verify a dataset, train IPPO, evaluate the selected
      policy, and inspect its physical dispatch.
    </p>
    <a class="sf-text-link" href="training.html">Understand the experiment lifecycle <span>→</span></a>
  </div>
  <div class="sf-terminal" role="region" aria-label="Quickstart commands">
    <div class="sf-terminal-bar"><i></i><i></i><i></i><span>terminal</span></div>
    <pre><code><b>$</b> uv run sageflex init-data \
    --config conf/hems/ippo_quickstart.py
<b>$</b> uv run sageflex verify-data data/hems \
    --config conf/hems/ippo_quickstart.py
<b>$</b> uv run --locked --no-dev python docs/quickstart.py</code></pre>
    <div class="sf-terminal-output"><span>✓</span> policy + evaluation + dispatch artifacts</div>
  </div>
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
      <a href="custom-environment.html">Customize observations and rewards →</a>
    </article>
    <article>
      <span class="sf-number">02</span>
      <h3>Algorithm</h3>
      <p><code>ippo</code> · <code>mappo</code> · <code>qmix</code> · <code>prdl-*</code></p>
      <a href="custom-algorithm.html">Bring a project-local algorithm →</a>
    </article>
    <article>
      <span class="sf-number">03</span>
      <h3>Data</h3>
      <p>Default profiles · verified CSV · shared, sampled, or unique assignment</p>
      <a href="tutorials/06_dataset_authoring.html">Author a reusable dataset →</a>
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
      <p>Follow one power flow from a home to the grid before touching training code.</p>
      <strong>Begin Tutorial 1 →</strong>
    </a>
    <a class="sf-path-card sf-path-featured" href="tutorials/04_training_tutorial_1.html">
      <span>Ready to train</span>
      <h3>Train, validate, evaluate, and plot dispatch</h3>
      <p>Run the complete lifecycle while preserving an untouched chronological test split.</p>
      <strong>Begin Tutorial 4 →</strong>
    </a>
    <a class="sf-path-card" href="tutorials/10_custom_algorithm.html">
      <span>Building new methods</span>
      <h3>Map your own algorithm directly to its equations</h3>
      <p>Use the formal project-local MADDPG example as a complete extension path.</p>
      <strong>Begin Tutorial 10 →</strong>
    </a>
  </div>
</section>
```

```{raw} html
<section class="sf-status" aria-label="Project status">
  <span>Pre-1.0</span>
  <p>SAGEflex is under active development; public interfaces may still change. See the <a href="api-stability.html">API stability policy</a> before building long-lived integrations.</p>
</section>
```

```{toctree}
:maxdepth: 1
:caption: Getting Started
:hidden:

installation
training
evaluation
sweeps-and-tracking
```

```{toctree}
:maxdepth: 1
:caption: Tutorials
:hidden:

tutorials/index
```

```{toctree}
:maxdepth: 1
:caption: Developer Guide
:hidden:

contributing
releasing
benchmarks
science-baselines
architecture-roadmap
api-stability
custom-environment
custom-algorithm
custom-network-block
newcomer-issue-drafts
architecture/adr/001-environment-transition-protocol
architecture/adr/002-device-state-layout
architecture/adr/003-network-block-contract
architecture/adr/004-sibling-network-environments
architecture/adr/template
architecture/certifications/hems-v0-action-v1
architecture/certifications/hems-copper-plate-action-v2
```

```{toctree}
:maxdepth: 1
:caption: API Reference
:hidden:

autoapi/index
```
