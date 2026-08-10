# Documentation audit

This audit was recorded before the August 2026 research-interface rewrite.
Scores use `0` (absent) to `5` (complete and routinely verified).

| Category | Before | Main issue found |
| --- | ---: | --- |
| Information architecture | 2.5 | Navigation mixed tasks, module catalogues, and a 14k-word history page |
| Time to first successful run | 3.0 | Real commands existed, but no measured CPU train→evaluate→plot path |
| Conceptual clarity | 3.0 | Strong tutorials, no concise end-to-end mental model |
| Scientific transparency | 3.5 | Equations existed across source/tutorials, not as consistent contracts |
| Reproducibility | 4.5 | Excellent artifacts and split rules, difficult to discover |
| Extensibility | 3.0 | Complete guides were long and mixed several tasks |
| API/config/data reference | 2.0 | AutoAPI exposed a source catalogue; public lookup pages were incomplete |
| JAX-specific correctness | 3.5 | Correct implementation, guidance scattered across architecture prose |
| Benchmark credibility | 4.0 | Strong machine-readable evidence, weak framing by benchmark class |
| Contributor experience | 3.5 | Good commands and invariants, duplicated navigation and historical detail |
| Accessibility/visual usability | 3.5 | Strong homepage; dense body pages and no retained tutorial outputs |
| Documentation maintainability | 2.5 | Whole-tree AutoAPI warnings, duplicated defaults, notebooks rendered empty |

## Highest-value changes

The rewrite introduced task-oriented navigation, a measured account-free CPU
quickstart, a source-controlled mental-model diagram, scientific contracts for
environments/devices/networks, focused extension guides, public-only reference,
artifact and benchmark methodology pages, JAX troubleshooting, and selected
reproducible tutorial media. Sphinx now treats maintained warnings as errors,
removes stale generated pages, and checks generated local links and anchors.
CI exercises both CLI and Python forms of the account-free golden path.

## Post-change assessment

| Category | After |
| --- | ---: |
| Information architecture | 4.5 |
| Time to first successful run | 4.5 |
| Conceptual clarity | 4.5 |
| Scientific transparency | 4.5 |
| Reproducibility | 4.5 |
| Extensibility | 4.0 |
| API/config/data reference | 4.5 |
| JAX-specific correctness | 4.5 |
| Benchmark credibility | 4.5 |
| Contributor experience | 4.0 |
| Accessibility/visual usability | 4.5 |
| Documentation maintainability | 4.5 |

The remaining point is deliberate: pre-1.0 provisional APIs, historical
baseline protocols, and incomplete differentiability certification require
future code/evidence work rather than stronger prose.
