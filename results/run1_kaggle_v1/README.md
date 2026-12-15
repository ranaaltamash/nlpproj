# Run 1 (Kaggle kernel version 1), kept for the reproducibility check

Version 1 of `altamashmuhammad/mezo-reproduction-sst2` ran the same experiments as the final run
(2x T4, 2.3 h wall time), from the notebook as it was before the last additions (significance tests,
LP-variant study, saving the executed notebook). Its raw outputs are kept here so that run-to-run
variation can be measured: `results/` at the top level holds the final run (version 2), whose
executed notebook is `notebooks/reproduction.ipynb`.

`lp_variants_local_cpu/` was computed on a CPU-only machine (fp32) with `python -m mezo_repro.lp_variants`.
Its "raw <mask> hidden + LogReg C=1" row equals the LP runs from the GPU kernel seed for seed, a
cross-hardware check of the feature-extraction pipeline.

Model weights (`best_fp16.pt`) are not stored in the repository.
