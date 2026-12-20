# SKFlow DSML

**Train, compare and explain machine learning models on your CPU.** SKFlow DSML is a Python AutoML library and command-line tool for classification and regression. Give it a CSV or a pandas DataFrame with numeric, categorical or text columns. It compares candidate pipelines, reports how it selected the winner and saves a reusable model for batch predictions.

- **Inspect the search.** Compare validation scores, see which candidates were eliminated and review the held-out score separately.
- **Choose a split that matches the problem.** Keep related rows together with group-aware validation or respect time order with expanding windows.
- **Review model behavior.** Check per-class recall, feature sensitivity, group error differences and missing-data stress tests.
- **Work locally.** Training and prediction need no GPU, API key or network connection after installation. The four direct dependencies are NumPy, pandas, scikit-learn and SciPy.

## Quick start from GitHub

Use Bash or Zsh with Git and Python 3.10+. The example uses the Wine dataset bundled with scikit-learn, so you can run it without preparing a CSV.

```bash
git clone https://github.com/subramanian-sk22/skflow-dsml.git
cd skflow-dsml
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
skflow doctor
bash run_demo.sh
```

The editable install makes local Python changes available on the next run. Look for `Self-test OK` from the environment check and `Independent accuracy` from the demo. The demo trains on 80% of the rows and scores its final choice on the remaining 20%.

[Architecture](#architecture) · [File operations](#file-operations) · [Python example](#first-model) · [Keyword guide](#skflow-10-keyword-guide) · [Development](#development-and-testing) · [Troubleshooting](TROUBLESHOOTING.md)

## File operations

Start in the repository root with the virtual environment active. This example creates a new directory under `runs/` each time, so earlier predictions stay intact.

```bash
mkdir -p runs
run_dir=$(mktemp -d runs/iris.XXXXXX)
(
  set -e
  cd "$run_dir"
  python - <<'PY'
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

data = load_iris(as_frame=True).frame
train, test = train_test_split(data, test_size=30, random_state=42,
                               stratify=data["target"])
train.to_csv("train.csv", index=False)
test.drop(columns="target").to_csv("rows.csv", index=False)
PY
  skflow analyze train.csv target
  skflow train train.csv target --preset quick --save iris.skf -o run.json
  skflow predict iris.skf rows.csv -o predictions.csv
  skflow report iris.skf -o report.html
  head -n 6 predictions.csv
  ls -1
)
echo "$run_dir"
```

| File | What to do with it |
| --- | --- |
| `train.csv` | Supply one row per observation. Replace `target` in the commands with the column you want to predict. |
| `rows.csv` | Provide the same feature names and compatible types. Omit the target. |
| `iris.skf` | Reuse the fitted pipeline for future batches. Only load snapshots from a trusted source. |
| `iris.skf.card.json`, `iris.skf.card.md` | Inspect the model summary in code or read it in a Markdown viewer. |
| `run.json` | Inspect the search and compare runs. Refitting a recipe requires the original training data. |
| `predictions.csv` | Expect 30 predictions in input order. Keep an ID alongside the input if you need to join results later. |
| `report.html` | Open locally in a browser to review validation results and holdout performance. |

Keep private datasets, model files, experiment databases and reports in an ignored directory. The repository excludes `runs/`, `data/`, `artifacts/` and common credential files. Check with `git status --short` before committing. Ignore rules apply to untracked files and do not remove existing Git history.

## Architecture

Both the terminal and Python interface use the same training workflow. A **candidate** pairs a preprocessing strategy with an estimator and its settings. A **fold** is one training and validation split. The **holdout** is kept separate from candidate selection.

```mermaid
flowchart TD
    CLI["skflow train"] --> Train["skflow_dsml.train"]
    Python["Python application"] --> Train
    Train --> Study["Study prepares the split"]
    Study --> Dev["Development rows"]
    Study --> Holdout["Holdout rows"]
    Dev --> CV["Fit preprocessing and models within each fold"]
    CV --> Rank["Compare validation scores and select a pipeline"]
    Rank --> Fit["Refit on development rows when budget permits"]
    Fit --> Evaluate["Evaluate the selected pipeline"]
    Holdout --> Evaluate
    Evaluate --> Model["Predictor"]
    Model --> Batch["Batch predictions"]
    Model --> Files["Snapshot and reports"]
```

| Where to make a change | Source files in `skflow_dsml/` |
| --- | --- |
| Add a command or change a training option | `cli.py`, `quickstart.py`, `__init__.py` |
| Inspect input quality or flag leakage | `analysis.py`, `insights.py`, `rules.py` |
| Change split logic or fold preprocessing | `study.py`, `validation.py`, `features.py` |
| Register an estimator or change the search | `registry.py`, `search.py`, `selection.py`, `budget.py` |
| Change predictions, persistence or reporting | `predictor.py`, `storage.py`, `reporting.py`, `portable.py` |

See [design decisions](DESIGN.md) for trade-offs and [presets](PRESETS.md) for the cost of each search strategy.

## Development and testing

For a checkout with the pinned dependencies, run `bash setup.sh` in a fresh clone and activate `.venv`. The following commands assume the environment is active.

```bash
# Test the CLI without downloading benchmark datasets
python -m pytest -q tests/test_cli.py

# Prepare the benchmark fixtures once, then run the full checks
python benchmarks/fetch_data.py
bash run_tests.sh
```

The fixture script needs network access on first use and verifies the cached files against [checksums](benchmarks/checksums.json). See the [benchmark protocol](benchmarks/README.md) for sources. Some tests skip when optional local datasets or audio tools are missing. The test script runs Ruff and pytest, writes `evidence/tests.txt` and enforces 95% coverage when coverage.py is installed.

For a code change, create a branch with `git switch -c improve-validation`, edit the relevant module, and add a matching test under `tests/`. Run the checks above, stage only the intended files and review `git diff --cached` before committing.

## Choose how much SKFlow does

Run these commands from an installed checkout with a local CSV. Replace `result` with your target column.

```bash
skflow analyze dataset.csv result
skflow train dataset.csv result --mode suggestion -o plan.json
skflow train dataset.csv result --mode automatic --policy adaptive -o model.skf
skflow train dataset.csv result --mode manual --models linear forest -o manual.json
```

```python
import skflow_dsml as sk

profile = sk.analyze("dataset.csv", target="result")
print(profile.summary(), profile.quality_factors)

plan = sk.train("dataset.csv", "result", mode="suggestion")
print(plan.candidates)

model = sk.train("dataset.csv", "result", policy="adaptive", seed=42)
print(model.selection, model.run_info["budget"]["cv_fits_used"])
print(model.run_info["analysis"]["quality_score"])
```

- **Automatic** uses the balanced preset by default. The optional adaptive policy prunes more aggressively. Check [search trade-offs](PRESETS.md) before choosing it.
- **Manual** requires an explicit model list. It defaults to exhaustive validation with one configuration per family and cleaning strategy. You can override trials and policy.
- **Suggestion** returns an eligible search plan without fitting. Save it as JSON. A model snapshot requires training.

Standalone analysis describes the full input. Training and suggestion profiles describe normalized development rows after exclusions, leaving the holdout separate. Quality is 100 times the fraction of usable cells (including the target), the fraction of unique rows and the fraction of nonconstant features. Missing and infinite cells count as unusable. Check target copies and class imbalance separately. Even a score of 100 can coexist with leakage or poor predictions.

## Install

Use Python 3.10 or newer in a virtual environment. The distribution is `skflow-dsml`, the Python import is `skflow_dsml` and the terminal command is `skflow`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install skflow-dsml
skflow doctor
```

For a local source checkout, use `python -m pip install .` from its root. To install offline, point pip at a local directory containing the wheel and its dependencies with `python -m pip install --no-index --find-links=./wheels skflow-dsml`.

## First model

This example uses the Iris dataset bundled with scikit-learn. It reserves 30 rows before training so you can test the saved model on unseen examples.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import skflow_dsml as skflow

flowers = load_iris(as_frame=True).frame
train, test = train_test_split(
    flowers, test_size=30, stratify=flowers["target"], random_state=42
)
model = skflow.train(train, target="target", preset="quick", seed=42)
rows = test.drop(columns="target")
print(model.selection)
print(model.predict(rows).head())
model.save("flowers.skf")
model.report("flowers.html")
train.to_csv("flowers.csv", index=False)
rows.to_csv("rows.csv", index=False)
```

Run the following commands from the same directory.

```bash
skflow predict flowers.skf rows.csv -o predictions.csv
skflow report flowers.skf -o flowers.md
skflow explain-run flowers.skf
```

Saving also creates flowers.skf.card.json and flowers.skf.card.md. Read the expected score and interval at the top of the report. **Only load trusted .skf files.** Model snapshots contain pickle data and can include training examples or sensitive metadata. Versions, checksum, component restrictions and schema checks help detect mismatches. A checksum cannot authenticate the author. Use a new prediction destination for every run.

## SKFlow 1.0 keyword guide

Use functions directly or pass an operation to `sk.run`. Spaces and hyphens normalize to underscores. For example, `sk.run("improve model", model, data)` calls `sk.improve_model(model, data)`. The aliases `analyse` and `analiyes` call `analyze`. Only listed functions are callable through this interface.

The following example uses recorded flower measurements. Reserve independent evaluation data before reviewing features or comparing models.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import skflow_dsml as sk

flowers = load_iris(as_frame=True).frame
data, test = train_test_split(flowers, test_size=0.2, random_state=42,
                              stratify=flowers.target)
print(sk.run("analyze", data, "target").readiness())
print(sk.leakage_check(data, "target"))
print(sk.find(data, "target").candidates)

model = sk.train(data, "target", engineer=True, policy="adaptive",
                 memory="experiments.sqlite3")
print(sk.overfitting_check(model))
selected = sk.improve_model(model, data, max_attempts=3)
print(selected.run_info["improvement"])
print(selected.predict(test[selected.fields]).head())
selected.dashboard("evaluation.html")
```

| Keyword | Input and behavior |
|---|---|
| `analyze`, `quality_score` | Pass a CSV path or DataFrame and an optional target. Inspect `summary()`, `readiness()`, `problems()` and `solutions()`. |
| `find` | Pass training data and target to preview eligible pipelines without fitting. |
| `leakage_check` | Flags direct copies, potential identifiers, deterministic proxies and highly correlated numeric features. Check when each field becomes available before removing it. |
| `clean` | Returns missingness and IQR outlier counts by default. Use `apply=True` to trim strings and replace infinite feature values with missing values. Specify `target=` to protect labels. Deduplication requires an explicit request. |
| `engineer` | Produces signed logs, text lengths and calendar fields for named `dates`. Apply the same function at inference. Separately, `train(engineer=True)` stores fold-local numeric squares and adjacent products inside compatible pipelines. Native histogram pipelines keep their original columns. |
| `train` | Select `automatic`, `manual` or `suggestion` mode. Supply `text="note"` for a document column. |
| `diagnose`, `overfitting_check` | Inspect training and validation gaps. Classification uses a 10-point warning threshold. Regression uses 25% of validation MAE. |
| `improve_model` | Pass a model and its original table, including index and row order. Tests one to five strategies, starting with extra trials for the leading families. Accepts only a better mean validation score. A holdout improvement is never guaranteed. |
| `ensemble` | Combine two or more models using `sk.ensemble([a,b], rows, weights=[2,1])`. Use matching tasks, features and labels. Choose weights on validation data. |
| `confidence` | Call `model.confidence(rows, calibration)` with a separate labeled calibration table. Returns temperature-scaled probabilities or split-conformal regression intervals. Coverage assumes exchangeable observations. Never reuse calibration rows for training or evaluation. |
| `drift_check` | Compare matching feature tables. Numeric columns use KS distance, categorical columns use total variation. Missing-rate changes are measured separately. The default review threshold is 0.2. |
| `experiments` | Read the SQLite file passed to `memory=`. It stores timing, metrics, configuration choices, errors and numerical profiles, without source rows. Similar previous datasets can affect search order. Leave memory off for isolated comparisons. |
| `hardware` | Reports CPU count and physical RAM when available. Use `resources="auto"` for estimated budgets. Small datasets below 2,000 rows use one worker by default. Choose `optimization="speed"`, `"accuracy"`, `"balanced"`, `"low_memory"` or `"low_power"`. Low power limits work and does not measure energy. |
| `incremental` | Create an independent numeric SGD learner with `stream = sk.incremental(data, "target")`. Call `stream.update(batch)` on new labeled rows. The initial scaler and classification label set stay fixed. |
| `forecast` | Pass a numeric series in a table, target, optional unique `time_col`, `lags` and `horizon`. Without timestamps, rows must already be ordered. Each horizon uses a chronological backtest and a final fit on completed observations. |
| `train_media` | Pass a pixel batch or list of local WAV paths, matching labels and `kind="image"` or `kind="audio"`. Convert future samples with `image_features` or `audio_features`. Uses grayscale pixels up to 4096 pixels per image or sound descriptors with conventional estimators. Pass source IDs through `groups=` to keep recordings, speakers or subjects separate for evaluation. |
| `dashboard` | Write a new offline HTML file with a searchable candidate table and detailed report. |
| `export_code` | Write a new Python script that embeds SKFlow source and the selected recipe, excluding model weights. Run it with the original training CSV, features CSV and a new output CSV. Match package versions, index, dtypes and training values. For CSV replay, train from the original CSV. |

### Offline terminal workflow

Starting with the CSV created in the first model example, run each command with fresh output paths. Only open trusted snapshots.

```bash
skflow find flowers.csv target
skflow leakage_check flowers.csv target
skflow clean flowers.csv target
skflow train flowers.csv target --engineer --memory runs.sqlite3 -o base.skf
skflow improve_model base.skf flowers.csv --max-attempts 3 -o selected.skf
skflow dashboard selected.skf -o review.html
skflow export_code selected.skf -o pipeline.py
python pipeline.py flowers.csv rows.csv predictions-v1.csv
```

### Measured search trade-off

The local 1.0 benchmark used 17 observed datasets, five seeds and two outer folds. The optional adaptive policy matched the exhaustive winner in 163 of 170 comparisons (95.88%). It used 2,775 of 3,570 validation fits, saving 22.27%. Aggregate training time was 50.605 versus 62.153 seconds with four concurrent workers. The 40% fit savings goal remains open. These datasets overlap earlier development and the measurements do not establish performance on new data. The default remains confidence search.

## Choose a preset

| Preset | Families in the search | Candidate cap | Configurations per family and cleaning method | Other settings |
|---|---|---:|---:|---|
| quick | linear, forest | 2 | 1 | Basic TF-IDF and imputation |
| balanced (default for train) | linear, svm_rbf, hist, extra, forest | 7 | 2 | Numeric missing indicators and word/character n-grams |
| thorough | All compatible families | 36 | Up to 3 | Balanced features, iterative imputation option and classification soft voting |

Unconstrained balanced search evaluates complete training folds, reuses earlier scores and protects eligible untuned defaults. Time or memory limits can switch screening to 20% and 50% row samples. Use `policy="pilots"` to request row screening explicitly. Up to two candidates without a deadline use full CV directly. Set policy="exhaustive" for full CV of all capped entries. On datasets below 5,000 rows, a tuned challenger must beat the best untuned finalist by more than one paired standard error. Override with one_se=True or False. The first configuration uses defaults. Further configurations are sampled without replacement using the seed. With tuning enabled, families get priority over repeated variants. A cap can still omit candidates. Provide explicit settings to override a preset. The lower-level Dataset and AutoML interfaces retain the linear/forest search by default. A dummy reference is always evaluated separately.

## Five worked examples

### 1. Run classification and explain a prediction

```python
import skflow_dsml as sk
from sklearn.datasets import load_wine

df = load_wine(as_frame=True).frame.sample(frac=1, random_state=42)
model = sk.train(df.iloc[:-30], "target", preset="quick")
x = df[model.fields].tail(30)
print(model.predict_proba(x).head())
print(model.reasons(x).head())
print(model.permutation_importance(x, df.target.tail(30)))
print(model.view())
```

### 2. Predict continuous values

```python
import skflow_dsml as sk
from sklearn.datasets import load_diabetes

df = load_diabetes(as_frame=True).frame
m = sk.train(df.iloc[:-20], "target", task="regression", selector="variance")
print(m.predict(df[m.fields].tail(20)))
print(m.diagnose())
```

### 3. Learn from handwritten digits

```python
from sklearn.datasets import load_digits
import skflow_dsml as sk

digits = load_digits()
m = sk.train_media(digits.images[:1000], digits.target[:1000],
                   kind="image", preset="quick")
print(m.predict(sk.image_features(digits.images[1000:1005])))
```

### 4. Monitor a new batch

```python
from sklearn.datasets import load_wine
import skflow_dsml as sk

wine = load_wine(as_frame=True).data
changes = sk.drift_check(wine.iloc[:100], wine.iloc[100:])
print([name for name, result in changes.items() if result["flagged"]])
```

### 5. Repeat runs from the command line

The First model example creates flowers.csv and rows.csv. The config file is optional. Use flat YAML with simple keys, JSON scalars and inline arrays, or a JSON object. Nested YAML and executable tags are unsupported. CLI arguments override the config.

```bash
skflow init
skflow train flowers.csv target --config skflow.yaml --save flowers-balanced.skf -o balanced.json
skflow train flowers.csv target --preset quick -o quick.json
skflow compare balanced.json quick.json
skflow predict flowers-balanced.skf rows.csv --proba -o probabilities.csv
skflow report balanced.json -o balanced.html
```

## FAQ

**How does task inference work?** Text or boolean labels imply classification. Numeric targets with up to 20 integer-valued classes and at most one distinct value per five rows also imply classification. Otherwise regression is used. Override with task if ambiguous.

**Which columns are required?** Use the exact retained feature names in model.fields. Target, group, audit, time and excluded columns are omitted at inference. Missing feature values are allowed unless required. Rules run before normalization. Supply at least 20 rows, five samples per class and every class in each split. Numeric identifiers with leading zeros should be read explicitly as strings through pandas.

**Can I control validation?** Set group for entity isolation or time_col for expanding windows. They are mutually exclusive. Group splitting needs four distinct, complete IDs. Time splitting needs at least five distinct timestamps and enough extra history for the gap. Check near duplicates and features computed after the outcome manually. Use strict=True to reject exact target copies.

**How do budgets work?** Use max_candidates for a deterministic cap and time_budget="60s" for a fit deadline. A bounded run starts a child process, including startup in the budget. Overdue work is terminated. The best completed result may use a subset or fold if a full refit cannot finish. If no viable fit completes, increase the budget. Data checks, report generation and holdout inference fall outside the deadline. Avoid time limits for strict reproducibility.

**How can I bound memory?** ram_mb controls planning and Python allocation checks. memory_ceiling_mb runs fits in an isolated process. Linux applies RLIMIT_AS including virtual mappings. macOS samples process peak RSS every 25 milliseconds and rejects an excessive observed peak. It can overshoot. The parent, serialization buffers, startup and child libraries' separate processes are outside this limit. Other systems reject a requested ceiling. Use one worker for bounded jobs.

**What does a model learn about missing data?** Version 1.0 trains on the supplied observations by default, including when features are missing. An explicit `train_mask=0.10` masks each cell independently in an extra quarter-sample of the training rows. Original rows are retained. Set zero to disable. Drop-row strategies skip augmentation. The imputer, vocabulary, category map and selector learn from original training rows only. Holdout stress tests mask 10%, 20%, 30% or the entire first feature without affecting selection.

**What changed for existing users?** `Dataset(frame).workflow(...)` still offers plan, compare and run. `AutoML().fit(X, y)` supports save and AutoML.load. The old three-input predict command warns and verifies a JSON recipe against the original training data. The new two-input command needs only the trusted model and a feature CSV. Trusted 0.6 and 0.7 snapshots load with a matching scikit-learn version. Older 0.5, 0.6 and 0.7 JSON can be replayed with matching data and dependencies. Four utility weights imply zero gap penalty. Set policy="legacy" to reproduce the fixed promotion schedule. The earlier seconds option remains rejected. Use time_budget.

**Where is progress shown?** Use progress=True or --progress for terminal output. Redirected runs stay quiet. Timings are approximate. The optional history argument names a single-writer JSONL file. Recent history can influence priorities.

**What is supported for text and missing values?** One text column supports word unigrams or optional word bigrams plus character n-grams. Choose text_mode="words", "chars" or "both". Native histogram boosting also accepts categorical columns via fold-local ordinal encoding. Sparse text uses other estimators. Gaussian Naive Bayes needs numeric inputs. Rare categories are grouped with a per-field category_cap of 64 by default. KNN imputation is skipped over 3,000 development rows. Variance filtering supports sparse data. Mutual information requires dense numeric input. Imputation, vocabulary and feature selection fit within training folds.

**How do I check neural-network batches?** Call `sk.check_batch(x, y, shape=(3,), gradients=[g], min_norm=1e-8, max_norm=10)` on numeric arrays. The caller supplies gradients.

## Metric glossary

| Metric | Interpretation |
|---|---|
| Balanced accuracy | Average recall across classes. Higher is better. |
| Per-class recall | Fraction of each actual class identified correctly. |
| Macro F1 | Equal-weight average of per-class F1 scores at the model's decision threshold. |
| MAE | Average absolute prediction error in target units. Lower is better. |
| Training / CV / holdout | Scores on fitted rows, internal validation folds and untouched test rows respectively. |
| Stress / damage | Validation score after randomly masking cells, and the resulting deterioration. Search uses 20% by default. The independent report also tests other masking patterns. |
| Gap | Training advantage over validation. A large positive gap may signal overfitting. |
| Utility | Weighted validation quality and robustness minus penalties for memory, dropped rows and overfitting. |
| Spread, SD, SE | Fold variation, standard deviation and estimated uncertainty of the mean. |
| 95% CI | Approximate uncertainty interval under the stated sampling assumptions. |
| Group error / disparity | Misclassification rate or MAE per visible group and the difference between highest and lowest error. |
| Sensitivity / reasons | Prediction movement after hiding a field. A response to masking does not establish a cause. |
| Permutation importance | Score deterioration after shuffling one column of a labeled evaluation set. |
| Fits / cache hits | Pipeline fits including pilot stages and reused fold-specific transformations. The analytical dummy reference costs no estimator fit outside legacy mode. Growing trees in batches is counted as a single fitted pipeline per partition. Ensemble refits are listed separately. |
| Peak RSS / traced MiB | Process high-water memory and Python-tracked allocations. One MiB is 1,048,576 bytes. |

From a full development checkout, run `./run_tests.sh` for verification, `./run_demo.sh` for the local report or `./run_all.sh` for setup, tests, demo and the real-data CPU benchmark. The real-data benchmark requires the local cache described in benchmarks/README.md. See DESIGN.md for architecture, BENCHMARK.md for measurements and CHANGELOG.md for limitations.

## License

SKFlow DSML is licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0). The full text is included in both the wheel and the source distribution.
