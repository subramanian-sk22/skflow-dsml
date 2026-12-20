# Troubleshooting SKFlow

| Symptom | Action |
|---|---|
| Installation cannot find a package | Run the README offline installation with a wheel directory matching your Python and operating system. Run skflow doctor afterwards. |
| No fit completed | Increase time_budget to cover child process startup and at least one pilot. Reduce max_candidates or try quick. |
| Search stopped or a refit failed | Read skflow explain-run and inspect refit_count. Zero means the snapshot contains an earlier fit. Use the snapshot for inference. Retrain with a larger budget before relying on the result. |
| Worker exceeded memory | Increase memory_ceiling_mb. Include the interpreter and libraries. Linux virtual address space may greatly exceed physical memory. Use ram_mb alone for estimates. |
| Different winner with the same seed | Compare data hashes, versions, configuration, prior history, time limits and worker counts. Disable time limits and shared history for reproducibility. |
| Unexpected task | Set task explicitly for integer-valued regression or numeric class labels. |
| A fold lacks a class | Supply more examples or change the split design while maintaining entity and time boundaries. |
| Unstable scores | Inspect per-class recall, group sizes, stress response and holdout intervals. Compare quick and exhaustive with a separate evaluation set. |
| Snapshot rejected | Check provenance and dependency versions. Load trusted 0.6 snapshots with their matching scikit-learn version. For an incompatible file use the original environment and retrain from verified data. Never bypass the checksum. |
| CSV cache mismatch | Run the separate fetch script with --refresh and the pinned source versions. Never edit the checksum to silence a disagreement. |
| Benchmark gate exits 2 | Inspect paired losses and reproducibility counts. Keep the report and investigate regressions before rollout. |
