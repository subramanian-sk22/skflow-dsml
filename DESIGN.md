# SKFlow architecture

## Design decisions

| # | Alternatives | Selected design | Trade-off |
|---|---|---|---|
| 1 | Independent functions or a shared Study | One study owns the split and search | Changing data requires a fresh study |
| 2 | Full sort or bounded heap | Heap top-k with separate per-round trace | Full audit history still scales with candidates |
| 3 | Dense embeddings or TF-IDF | Sparse per-fold text and expanding windows | Optional n-grams increase vocabulary cost |
| 4 | Required neural runtime or scientific core | Four direct scientific dependencies | Tensor validation needs caller-supplied arrays |
| 5 | Grid search or successive halving | Screen smaller training subsets | Early results can mislead |
| 6 | Random rows or policy-driven isolation | Hash-map group IDs or ordered timestamp windows | Cannot combine group and time modes |
| 7 | Whole-frame or streamed digest | Typed, ordered chunks into SHA-256 | Requires one full pass |
| 8 | Serialized Python objects or JSON DAG | Topological compilation of approved nodes | JSON needs refit. Trusted .skf snapshots store weights. |
| 9 | Hard-coded rules or feature contract | Ranges, allowlists and required fields | User must supply domain knowledge |
| 10 | Attribution packages or feature masking | Prediction changes and holdout group errors | Associations are descriptive |
| 11 | Tracking server or local files | JSONL, JSON and Markdown | Single writer |
| 12 | Backend hooks or array checks | Shapes, finite values and scaled global norm | No automatic gradient collection |
| 13 | Floating requirements or constraints | Bounded metadata, pinned test environment and regression suite | Refresh pins deliberately |
| 14 | Backend-specific prediction or shared facade | AutoML delegates to a common Predictor | Probabilities require classification |

## Algorithm guide

Let n be rows, p input features, B serialized bytes, c candidates, f folds, g groups, k capacity, V nodes and E dependencies. P, F and Q denote preprocessing, fitting and prediction costs. S and M denote transformer plus matrix storage and model storage. Exact costs vary by estimator. Core routines contain local complexity notes.

| Operation | Time | Extra space | Location |
|---|---|---|---|
| Top-k heap | O(c log(k+1)) | O(k) | search.leaderboard |
| Successive halving | Worst case O(cf) fits plus round ranking | O(cf) decisions plus optional probability cache | search.halving |
| Recipe validation and ordering | O(V+E) | O(V+E) | recipe.compile_graph |
| Group mapping and fixed splits | O(n+g) expected | O(n+g) | validation.group_codes and partition |
| Expanding windows | O(n log n) | O(n) for three folds | validation.partition |
| Streaming digest | O(B) | O(kp+L) for longest encoded row L | provenance.fingerprint |
| Transformer LRU | O(1) hit, O(P) miss | O(kS) | Study._transform |
| Sparse TF-IDF | Typical O(T+U log U) for T tokens and U terms | O(nnz+U+n) | features.Features.build |
| Group audit | O(n) expected | O(n+g) | diagnostics.audit_groups |

The DAG constructs the selected feature branches and joins them before estimator fitting. Each LRU key contains the cleaning method and fold within a single immutable training snapshot. A separate development refit uses fold -1. No fitted transform is shared across studies.

## Execution path

1. The CLI and quickstart helpers apply configuration, presets and explicit overrides. Dataset or AutoML constructs a Study. Each study owns exactly one development partition and an untouched evaluation partition. Keep the input and configuration fixed until training ends.
2. The registry pairs estimator constructors with defaults, discrete search spaces and an ordinal complexity preference. Twelve families classify and eleven regress. The Gaussian model is classification-only. Kernels count separately. The regression linear and ridge paths share a ridge estimator. Forest defaults use 40 trees and one worker. Use n_jobs for estimators exposing that parameter.
3. The default search screens nested, seeded subsets of the first training fold against its validation set. It never samples from validation or holdout for training. Each stage clears the cache before reusing the temporary fold index. A small tree budget applies to pilot fits. Estimated time and memory combine elapsed fit time and changes in peak process memory with analytical estimates. Separate pilots add cost and can miss good configurations. Two candidates or fewer without deadlines skip screening. Legacy mode keeps the original fixed elimination schedule.
4. Finalists get three full validation folds. The highest-scoring untuned survivor is the fallback. The best tuned model needs an average paired fold advantage above one standard error when enabled. This rule is a heuristic. On missing numeric regression, a mean-imputed linear candidate without missing flags gets priority as a low-variance baseline. The dummy reference uses the fold mode or median. Utility remains available for audit and tie ordering. Its weights are 0.65 quality, 0.20 stress, minus 0.05 each for predicted memory, dropped rows and overfitting.
5. An optional three-family soft vote uses only out-of-fold probabilities. It replaces a single classifier only if its CV balanced accuracy strictly improves on every completed single model. This does not guarantee future accuracy. Voting does not estimate a training score or a training gap.
6. The predictor validates the serving schema. Masking and labeled permutation tests run after fitting. The audit field is excluded. Group intervals use a Wilson calculation for error rates or a normal approximation for MAE. The default minimum is ten held-out rows per group. Opt-in mitigation reweights the training groups inversely to their frequency within each fold. Unsupported KNN is skipped. Recheck error gaps after weighting.
7. Local model snapshots contain a checksum, versioned schema and restricted pickle payload. Treat snapshots as trusted executable data. JSON recipes contain no fitted weights. The validation history stores aggregates only. Refit and serving do not search the holdout.

8. Expected performance uses only the reserved holdout. Classification reports average per-class Wilson bounds as an approximate range. Regression reports a t interval over absolute errors. Independence is a weak assumption for grouped and ordered data. These ranges do not quantify retraining variability. The release benchmark instead uses paired differences across repeated splits.
9. Optional isolated workers receive local training partitions over private pipes. Successful deadline-limited fits are retained temporarily for fallback. Worker messages are independent of the public trusted snapshot reader. New snapshots include adjacent aggregate JSON and Markdown cards.
