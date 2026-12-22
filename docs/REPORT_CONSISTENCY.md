# Report and artifact consistency

The provided eight-page PDF is preserved as `report/report.pdf`. The executed notebook derives its tables from the committed predictions and run records.

- The original committed paired-comparison files were generated with 2,000 bootstrap draws. The report specifies 10,000. The notebook explicitly recomputes 10,000 draws, including high-minus-low changes in placement gaps. RNG seed is 2026; a different analysis RNG can slightly change interval endpoints.
- `results/analysis/test/learning_curves.csv` contains **validation** learning curves, as intended by the training protocol and report. Its directory indicates the analysis invocation, not that epoch selection used test scores.
- The report states that runs were serial on the same physical GPU. Saved metadata confirms a common A100-SXM4-40GB model and software protocol, but does not record GPU UUIDs or prove absence of concurrent workloads. Some runs were resumed after session interruptions. Authors should confirm the serial-use statement; if not established, describe one A100 40 GB per run with matching recorded hardware/software and disclose interruptions. Timing counters represent committed work and exclude downtime and replayed work after a lost checkpoint.
- The notebook verifies all 30 validation and test metric files against their saved predictions. Checkpoints are excluded from Git and reside in the separate HPC backup.
- Bootstrap intervals condition on three observed seeds, resampling shared test IDs jointly across seed pairs. They are not a population-level estimate of seed variation and have no multiple-comparison correction.

No training or test selection was repeated to prepare this submission notebook. The original experiment source files and protocol lock are preserved.
