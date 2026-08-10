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
    <div class="sf-eyebrow"><span></span> Multi-agent energy systems in JAX</div>
    <a class="sf-maturity" href="api-stability.html">Pre-1.0 · research software</a>
    <h1 id="sf-hero-title">Control and coordination<br><em>from homes to grids.</em></h1>
    <p class="sf-hero-lead">
      A research-first, JAX-native platform for researchers studying how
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

  <div class="sf-grid-visual" aria-label="Many homes coordinated through distribution feeders and a transmission network">
    <div class="sf-visual-label">coordination across scales</div>
    <svg viewBox="0 0 560 470" role="img" aria-labelledby="sf-grid-title sf-grid-desc">
      <title id="sf-grid-title">Large-scale SAGEflex grid hierarchy</title>
      <desc id="sf-grid-desc">Flexible homes connect at different buses across three coupled distribution feeders beneath a meshed transmission network.</desc>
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
        <symbol id="sf-home-mark" viewBox="0 0 18 18">
          <path d="M1 8.5 9 2l8 6.5V16h-5.5v-5h-5v5H1z"/>
        </symbol>
      </defs>

      <g class="sf-tier-labels">
        <text x="24" y="42">TRANSMISSION MESH</text>
        <text x="24" y="165">DISTRIBUTION NETWORKS</text>
        <text x="24" y="330">GRID-EDGE HOMES</text>
      </g>

      <g class="sf-transmission-mesh">
        <path d="M55 105 155 72 270 104 380 72 505 105"/>
        <path d="M55 105 165 132 270 104 390 132 505 105"/>
        <path d="M155 72 165 132M270 104 380 72M380 72 390 132"/>
        <circle cx="55" cy="105" r="5"/><circle cx="155" cy="72" r="5"/>
        <circle cx="165" cy="132" r="5"/><circle cx="270" cy="104" r="6"/>
        <circle cx="380" cy="72" r="5"/><circle cx="390" cy="132" r="5"/>
        <circle cx="505" cy="105" r="5"/>
      </g>

      <g class="sf-distribution-network">
        <path d="M165 132C150 154 126 164 110 177M270 104 280 172M390 132c16 22 44 32 60 45"/>
        <path d="M110 193v27L55 245 40 290M55 245 80 290M110 220l15 30-10 50M125 250l40 35"/>
        <path d="M280 193v27L235 245 215 290M235 245l20 55M280 220l45 25-20 45M325 245l20 55"/>
        <path d="M450 193v27L415 245 395 290M415 245l25 55M450 220l55 30-15 40M505 250l-5 50"/>
        <path class="sf-feeder-tie" d="M165 285 215 290M345 300 395 290"/>
        <g class="sf-feeder-node" transform="translate(110 183)">
          <circle class="sf-feeder-ring" r="11"/><circle class="sf-feeder-core" r="4"/>
          <text x="16" y="4">F0</text>
        </g>
        <g class="sf-feeder-node" transform="translate(280 183)">
          <circle class="sf-feeder-ring" r="11"/><circle class="sf-feeder-core" r="4"/>
          <text x="16" y="4">F1</text>
        </g>
        <g class="sf-feeder-node" transform="translate(450 183)">
          <circle class="sf-feeder-ring" r="11"/><circle class="sf-feeder-core" r="4"/>
          <text x="16" y="4">F2</text>
        </g>
        <g class="sf-distribution-buses">
          <circle cx="110" cy="220" r="3"/><circle cx="55" cy="245" r="3"/>
          <circle cx="40" cy="290" r="3"/><circle cx="80" cy="290" r="3"/>
          <circle cx="125" cy="250" r="3"/><circle cx="115" cy="300" r="3"/><circle cx="165" cy="285" r="3"/>
          <circle cx="280" cy="220" r="3"/><circle cx="235" cy="245" r="3"/>
          <circle cx="215" cy="290" r="3"/><circle cx="255" cy="300" r="3"/>
          <circle cx="325" cy="245" r="3"/><circle cx="305" cy="290" r="3"/><circle cx="345" cy="300" r="3"/>
          <circle cx="450" cy="220" r="3"/><circle cx="415" cy="245" r="3"/>
          <circle cx="395" cy="290" r="3"/><circle cx="440" cy="300" r="3"/>
          <circle cx="505" cy="250" r="3"/><circle cx="490" cy="290" r="3"/><circle cx="500" cy="300" r="3"/>
        </g>
      </g>

      <g class="sf-home-links">
        <path d="M40 290 29 345M80 290 61 345M115 300 99 345M165 285 139 345M40 290 46 405M115 300 91 405M165 285 144 405"/>
        <path d="M215 290 204 345M235 245 236 345M255 300 269 345M305 290 304 345M215 290 224 405M305 290 269 405M345 300 324 405"/>
        <path d="M395 290 389 345M415 245 424 345M440 300 459 345M490 290 494 345M395 290 404 405M440 300 454 405M500 300 509 405"/>
      </g>

      <g class="sf-home-field">
        <use href="#sf-home-mark" x="20" y="345" width="18" height="18" class="sf-home-green" style="--delay:-0.2s"/>
        <use href="#sf-home-mark" x="52" y="345" width="18" height="18"/>
        <use href="#sf-home-mark" x="90" y="345" width="18" height="18" class="sf-home-cyan" style="--delay:-1.3s"/>
        <use href="#sf-home-mark" x="130" y="345" width="18" height="18"/>
        <use href="#sf-home-mark" x="37" y="405" width="18" height="18"/>
        <use href="#sf-home-mark" x="82" y="405" width="18" height="18" class="sf-home-violet" style="--delay:-2.1s"/>
        <use href="#sf-home-mark" x="135" y="405" width="18" height="18"/>

        <use href="#sf-home-mark" x="195" y="345" width="18" height="18"/>
        <use href="#sf-home-mark" x="227" y="345" width="18" height="18" class="sf-home-violet" style="--delay:-0.8s"/>
        <use href="#sf-home-mark" x="260" y="345" width="18" height="18"/>
        <use href="#sf-home-mark" x="295" y="345" width="18" height="18" class="sf-home-green" style="--delay:-1.8s"/>
        <use href="#sf-home-mark" x="215" y="405" width="18" height="18" class="sf-home-cyan" style="--delay:-2.6s"/>
        <use href="#sf-home-mark" x="260" y="405" width="18" height="18"/>
        <use href="#sf-home-mark" x="315" y="405" width="18" height="18"/>

        <use href="#sf-home-mark" x="380" y="345" width="18" height="18" class="sf-home-green" style="--delay:-2.4s"/>
        <use href="#sf-home-mark" x="415" y="345" width="18" height="18"/>
        <use href="#sf-home-mark" x="450" y="345" width="18" height="18" class="sf-home-cyan" style="--delay:-0.5s"/>
        <use href="#sf-home-mark" x="485" y="345" width="18" height="18"/>
        <use href="#sf-home-mark" x="395" y="405" width="18" height="18"/>
        <use href="#sf-home-mark" x="445" y="405" width="18" height="18" class="sf-home-violet" style="--delay:-1.5s"/>
        <use href="#sf-home-mark" x="500" y="405" width="18" height="18"/>
      </g>

      <g class="sf-scale-flow">
        <path d="M29 345 40 290 55 245 110 220v-27c0-20 29-35 55-61l105-28 110-32 125 33" style="--delay:-0.2s"/>
        <path d="M91 405 115 300 125 250 110 220v-27c0-20 29-35 55-61L55 105" style="--delay:-1.1s"/>
        <path d="M204 345 215 290 235 245 280 220v-27l-10-89 110-32" style="--delay:-2.0s"/>
        <path d="M324 405 345 300 325 245 280 220v-27l-10-89-115-32" style="--delay:-2.8s"/>
        <path d="M389 345 395 290 415 245 450 220v-27c0-20-34-35-60-61L270 104 155 72" style="--delay:-0.7s"/>
        <path d="M509 405 500 300 505 250 450 220v-27c0-20-34-35-60-61l115-27" style="--delay:-1.7s"/>
        <path class="sf-local-coordination" d="M144 405 165 285 215 290 204 345" style="--delay:-2.4s"/>
        <path class="sf-local-coordination" d="M324 405 345 300 395 290 389 345" style="--delay:-0.9s"/>
      </g>

      <g class="sf-resource-legend">
        <circle cx="163" cy="451" r="3"/><circle cx="185" cy="451" r="3"/>
        <circle cx="207" cy="451" r="3"/><circle cx="229" cy="451" r="3"/>
        <text x="245" y="455">batteries · heat pumps · demand · solar</text>
      </g>
      <circle class="sf-network-core" cx="270" cy="104" r="6" filter="url(#sf-glow)"/>
    </svg>
  </div>
</section>
```

```{raw} html
<section class="sf-section sf-quickstart" aria-labelledby="sf-quickstart-title">
  <div class="sf-section-copy">
    <div class="sf-kicker">Verified first run</div>
    <h2 id="sf-quickstart-title">Prove the complete workflow on CPU.</h2>
    <p>
      Initialize and verify bundled profiles, run one small IPPO update,
      evaluate the saved policy, and create a dispatch figure. This smoke run
      checks the interface; it is not evidence that the policy has converged.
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
      <a href="how-to/add-algorithm.html">Bring a project-local algorithm →</a>
    </article>
    <article>
      <span class="sf-number">03</span>
      <h3>Data</h3>
      <p>Default profiles · verified CSV · shared, sampled, or unique assignment</p>
      <a href="how-to/manage-data.html">Author a reusable dataset →</a>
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
