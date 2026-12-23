# IEEE8500 frozen-control feeder

This is the complete IEEE8500 unbalanced OpenDSS circuit used in GradMA:
4,876 buses, 8,541 conductor nodes, and 2,354 single-phase constant-PQ loads.
It includes the original MV/LV transformers, split-phase services, regulator
taps and capacitor admittances. No electrical buses or conductors are removed.

The source is the IEEE 8500-node test feeder distributed with OpenDSS.
The imported files come from the author's read-only GradMA paper-reproduction
archive. `metadata.json` records the original DSS checksums and imported
array checksums. The data's provenance is separate from the SAGEflex code license.

Controls first settled in OpenDSS at 20% of each native load, including fixed
loads. The exported taps and capacitors then remain fixed. Voltage-dependent
load fallback and online controls are disabled. `native_power_va` retains the
unscaled loads; `reference_voltage_pu` is the 20%-load reference. A SAGEflex
standalone solve still defaults to full native loads unless its caller sets
`feeder_base_load_scale`. Changing load scale does not settle controls again.

- `y_normalized.npz`: sparse non-slack admittance, normalized with each
  conductor's voltage base and a 1 kVA power base.
- `network.npz`: no-load voltage, source coupling, native PQ powers, conductor
  identity, reference results, and bus-level drawing coordinates.
- `branch_current.npz`: line/reactor primitive-admittance map from physical
  conductor voltages in V to from-end conductor currents in A.
- `metadata.json`: source identity, conversion assumptions and checksums.

The solver uses the original 8,538 non-slack conductor coordinates, not ABC
padding. Secondary legs are not primary phases: displayed A/B/C groups follow
their actual upstream service transformer. Ten weakly induced auxiliary
conductors stay in the solve but are excluded from nominal-voltage constraints,
as in the original model. Delta load ports are not part of this model.

The drawing follows `revision_figures.ipynb` in GradMA, cell
`ieee8500-100000-bus-topology-plot`. Native backbone coordinates are retained
up to common translation/scaling. LV secondary/load pairs are expanded
schematically. These symbol positions never enter the electrical equations.
Saved drawing inputs contain no trained policy or fixed agent population.

Recreate the bundle from those read-only inputs with
`tests/benchmarks/numerics/power_flow/import_ieee8500.py`. OpenDSS runs on a temporary
source copy. Installed SAGEflex loads only the exported arrays and does not
need OpenDSS or access to the GradMA folder.
