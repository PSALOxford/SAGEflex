# Paper figures and measurements

This index covers the November 21, 2026 manuscript. Figure numbers refer to
that version. The manuscript is a separate repository at `sageflex-paper/`;
it is not required to redraw the benchmark figures.

| Figures | Study | Saved inputs | Plotting code and exports |
| --- | --- | --- | --- |
| 4–5 | Three environments, grid penalty on/off | `environment_coupling/figures/measurements.json` and six NPZ files | `environment_coupling/plot.py`, `environment_coupling/figures/` |
| 6–7 | CS1 compilation and CPU workers | `case_study_1/records/2026-11-15-agent-env-boundaries-gpu1.json`, `2026-11-15-agents3000-gpu1.json` | `case_study_1/jit_plots.py`, `archive_plots.py`, `figures/` |
| 8–9 | CS2 power flow | `case_study_2/records/2026-11-16-primary-matched/`, native extension summaries and `2026-11-21-native-direct-v3/` | `case_study_2/forward_comparison.py`, `figures/` |
| 10 | CS3 algorithm comparison | `case_study_3/records/` | `case_study_3/plots.py`, `figures/` |
| 11–13 | CS4 independent fleets, training and dispatch | `multi_gpu/arc_independent180_paper/paper_data.npz`, `paper_metrics.json`, `normalized-test31/` | `multi_gpu/arc_independent180_paper/plot.py`, `plot_topology.py`, `figures/` |
| Appendices | CS2 gradients and solver revisions | `case_study_2/records/2026-11-21-native-direct-v3/` | Frozen reporting scripts in `experiment/`; current per-instance tables in `case_study_2/figures/` |

The three architecture diagrams are LaTeX sources in the paper repository,
not benchmark outputs. Historical measurements retain their source revisions,
hardware, failed cases and hashes. A newer SAGEflex revision is not evidence
that historical timings will repeat exactly.

## Redraw without training

Run from the SAGEflex root with the project environment installed. Install
Times New Roman for the paper typography. No GPU or external account is
needed. These commands overwrite only figure exports, not measurements.

```bash
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python -m benchmarks.environment_coupling.plot --output benchmarks/environment_coupling/figures
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python -m benchmarks.case_study_2.forward_comparison --extension benchmarks/case_study_2/records/2026-11-16-native-direct/extension/summary.json --native-direct benchmarks/case_study_2/records/2026-11-21-native-direct-v3/forward/summary.json --output benchmarks/case_study_2/figures
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python -m benchmarks.multi_gpu.arc_independent180_paper.plot
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python -m benchmarks.multi_gpu.arc_independent180_paper.plot_topology
```

For CS1 and CS3, call the existing plotting functions:

```python
import json
from pathlib import Path
from benchmarks.case_study_1.archive_plots import plot_worker_scaling
from benchmarks.case_study_1.jit_plots import plot_jit_boundaries
from benchmarks.case_study_3.plots import validation_curves

cs1 = Path("benchmarks/case_study_1")
boundaries = json.loads((cs1 / "records/2026-11-15-agent-env-boundaries-gpu1.json").read_text())
workers = json.loads((cs1 / "records/2026-11-15-agents3000-gpu1.json").read_text())
plot_jit_boundaries(boundaries["jit_records"], cs1 / "figures")
plot_worker_scaling(workers["worker_records"], workers["gpu_records"], cs1 / "figures")

cs3 = Path("benchmarks/case_study_3")
(cs3 / "figures").mkdir(exist_ok=True)
curves = json.loads((cs3 / "records/curves.json").read_text())
validation_curves(curves, cs3 / "figures", clock=False)
```

CS2 raw timings are complete-batch measurements. Figures and timing tables
divide them by the submitted batch size to report milliseconds per instance.
The frozen appendix scripts retain their original reporting convention;
`records/2026-11-21-per-instance/render.py` documents the conversion used for
the manuscript tables and requires the separate paper checkout.

## What is kept in Git

The selected records are explicit exceptions to the general `records/` and
`results/` ignore rules. New experiment output remains ignored. Files larger
than 25 MiB, model/optimizer checkpoints, full profile and normalization
arrays, caches and loose console logs are not included. Small frozen source
archives are retained when they identify the implementation behind a reported
timing. Their original diagnostic logs remain inside the archives so that
published hashes and failure evidence are preserved.

The ARC source record retains the original configuration, launch script,
400-update report, paired naive costs and sampled fleet. The fleet archive is
needed to redraw the actual independent placements. The 31-day replay files
contain reduced traces and display heatmaps, not full million-device states.
Training again or replaying a saved policy still requires the external dataset
and large run artifacts listed in the study README. Plotting does not.

The repeated-fleet ARC paper inputs and plotters were superseded by job
9432180 and are no longer tracked. Shared environment code and diagnostic
benchmarks remain: absence from this paper does not make a supported tool
obsolete. Local historical experiments are not deleted.
