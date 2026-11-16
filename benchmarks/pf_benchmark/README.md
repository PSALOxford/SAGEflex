# Power-flow benchmark compatibility entry

The implementation and protocol now live in
[case_study_2](../case_study_2/README.md). Use
`python -m benchmarks.case_study_2.parallel` for heterogeneous batches with
persistent OpenDSS or pandapower CPU workers. The former
`python -m benchmarks.pf_benchmark.run` command forwards to the same entry;
there is no second solver or pool implementation.
