# Choosing a search budget

Use quick for an inexpensive first check. For higher-stakes model selection, compare it with a fixed candidate list under exhaustive validation. Keep the same held-out rows and avoid repeatedly picking winners on that test set.

| Preset | Search | Cost and risk |
|---|---|---|
| quick | At most two entries from linear and forest, one configuration per strategy | With two eligible entries and no deadline, six validation fits and one refit. Cleaning choices can occupy more than one slot. Little tuning variance. |
| balanced | Seven entries, two configurations per method and family. Linear, RBF SVM, histogram boosting, ExtraTrees and forest. Indicators and combined text n-grams. | Each eligible candidate sees one complete training fold. Weak candidates may leave after folds one and two. Remaining scores are reused. The original 25 tasks averaged 18.30 of 21 possible validation fits. |
| thorough | Up to 36 entries, three configurations each, all compatible existing families. Adds iterative imputation and an optional three-classifier vote. | More opportunities to tune, higher cost and validation uncertainty. Keeping three or more survivors for voting reduces possible savings. The vote replaces a single model only on a validation improvement. |

The original classifiers and regressors remain available. Presets set a cap rather than a promise to run every family. The candidate list and pruning history appear in the JSON report. The integer seed controls samples, imputation, models and folds. With a deadline or a memory ceiling, machine load can change which candidates finish.

## Historical 0.8 trade-off

On 250 held-out splits, balanced used 4,576 of 5,250 validation fits and matched exhaustive 248 times (99.2%). The earlier release matched 82 times while using 3,117 fits. The new default favors agreement at a measured cost of 1.654× the 0.5 runtime. It missed both cost targets. On CPU, both 0.8 policies had 12.82 MAE. On Linnerud, balanced had 21.57 versus 21.15 exhaustive. See BENCHMARK.md for confidence intervals and other regressions.

```python
import skflow_dsml as sk
from sklearn.datasets import load_diabetes

frame = load_diabetes(as_frame=True).frame
for policy in ["confidence", "exhaustive"]:
    model = sk.train(frame, "target", preset="balanced", policy=policy, seed=42)
    print(model.selection, model.score, model.run_info["budget"]["cv_fits_used"])
```

## Policy and feature controls

- `confidence` uses full training folds when unconstrained. For more than two candidates, the first round keeps candidates within 0.15 BA or 15% relative MAE of the leader. The second uses 0.10 or 10%. These are pruning heuristics. The implementation reuses fitted feature transformations and fold scores within a study.
- The untuned median linear, median forest and mean linear candidates advance when eligible and present. Controls respect the requested model list, candidate cap and feature-width limits. They do not force all historical configurations into a custom search.
- `pilots` requests the earlier 20% and 50% row schedule. Timed, memory-limited and monitored searches also use row screening. Resource limits may stop a protected fit. Their agreement is unmeasured here. `legacy` remains available. `exhaustive` evaluates the entire capped list.
- With `train_mask=None`, clean training data disables augmentation and missing training values activate 10% masking. An explicit fraction overrides that choice. On standard balanced searches, the protected median pipelines bypass automatic augmentation, using the earlier category treatment where width permits.
- `log_target=True` applies log1p to eligible nonnegative regression targets with fold skew above one and inverts predictions. `robust_scale=True` adds robust scaling without centering for eligible linear and kNN models. Both leave the default controls alone. Disable either setting to isolate its effect. Combined word and character features remain the text default.

The one-standard-error comparison is enabled below 5,000 rows. The margin is the sample standard deviation of paired fold improvements divided by the square root of the number of folds. Set one_se=False to accept any strictly positive validation improvement. The expected score always uses the reserved data.

## Adaptive search (opt-in)

Use `sk.train(frame, "target", policy="adaptive")` for a speed-oriented comparison. The default remains `confidence`. Both start with the same eligible pipelines and reuse completed folds. With more than two candidates and no resource monitor or hard limits, adaptive search applies the following rule after each of the first two folds.

1. Rank live candidates by cumulative validation score. Use balanced accuracy for classification and MAE for regression.
2. Take the gap from the leader to the last candidate in the better half, rounding the number of candidates up. Allow a minimum gap of four balanced accuracy points or 5% of the best MAE to retain close contenders. Cap this gap at the confidence policy's fold margin. For classification with at least 20 development rows in every class, these caps are 10 and 6 points.
3. Keep all candidates inside the resulting margin, including ties. Preserve eligible default controls and at least three contenders for an ensemble when available. The run events record the margin and each decision.

Time limits, memory ceilings and monitoring use the existing row pilots. A low candidate cap can exclude families before validation. A pruned model may have won after completing all folds. Compare with exhaustive validation before relying on this trade-off.

To reproduce the comparison with the offline dataset cache, run from the project root.

```bash
.venv/bin/python -m benchmarks.run --modes adaptive full --out benchmarks/results/v1-real --workers 4
```

The report compares pipeline choices across 17 observed datasets, five seeds and two outer folds. It also reports aggregate training seconds and validation fits. Fit savings exclude the final refit and can differ from elapsed time savings.

### Historical 0.9 development results, 21 December 2026

On 250 paired splits, adaptive selected the same pipeline as exhaustive search 239 times (95.60%). It used 4,102 of 5,250 validation fits (21.87% saved). Aggregate training time was 102.985 versus 125.210 seconds with five concurrent workers. The 95% agreement target passed. Savings fell short of 40%. The paired intervals included zero for all 25 datasets. These results are exploratory because the close-score rule was revised after inspecting the same suite. They do not establish equivalence on new data or runtime relative to v0.5. See the generated `benchmarks/results/adaptive/REPORT.md` for individual results.
