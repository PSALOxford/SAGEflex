# Add a benchmark

Decide first whether the result measures a kernel, end-to-end training,
evaluation, scaling, correctness, or a scientific outcome. Do not combine
these into one unqualified steps-per-second number.

## Required record

Store machine-readable raw output with:

- source release/commit and dirty-state policy;
- scenario and exact problem dimensions;
- resolved config and algorithm;
- Python, JAX, backend, driver, and package versions;
- hardware and visible device;
- compilation inclusion, warm-up, repetitions, and seeds;
- aggregation definition, throughput unit, and memory definition;
- exact reproduction command.

For a paper experiment, use one directory per Results subsection. Put the
entry in `run.py` and saved-result plotting in `plot.ipynb`. Keep one module
per figure or table, and at most one `config.py` for a long configuration.
The default run should perform the complete experiment; explicit options may
select a subset. Remote launch scripts should call the same `run.py`.

See the {download}`paper experiment guide <../../demonstration_projects/PAPER.md>` for current examples.
The `architecture` and `science` directories contain historical evidence,
not a framework for new benchmarks. Keep raw measurements separate from plots;
do not hand-edit results to match a figure.

Use a small correct-use check for changes to an entry point. Run expensive
experiments only under their stated measurement protocol.

See {doc}`../reproducibility/methodology`, {doc}`../benchmarks`, and
{doc}`../science-baselines`.
