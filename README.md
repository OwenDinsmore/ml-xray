# ml-xray

**Framework-agnostic ML model & dataset analysis across the training lifecycle.**

`ml-xray` inspects the things that actually move a model's quality —
**leakage, drift, label noise, class imbalance, outliers** before training,
and **where a trained model fails** and **how its embeddings shifted** after
training. It takes arrays and DataFrames, never model objects, so it drops into
any stack (scikit-learn, XGBoost, LightGBM, PyTorch, or just a CSV of
predictions) with zero coupling.

**[→ Project site & showcase](https://owendinsmore.github.io/ml-xray/)** · [GitHub](https://github.com/OwenDinsmore/ml-xray)

```bash
pip install ml-xray
```

```bash
# Gate a training pipeline on data quality (non-zero exit on ERROR findings)
ml-xray lint data.csv --target y --split split --fail-on error --html report.html
```

```python
import pandas as pd
from ml_xray.lint import Linter

df = pd.read_csv("data.csv")
report = Linter(target="y").run(df, split=df["split"])

print(report.worst(5))       # the 5 most severe findings
report.to_html("report.html")

if not report:               # False if any ERROR finding exists
    raise SystemExit("data quality gate failed")
```

## Scope — what ml-xray is *not*

> - **Not a training framework.** It never trains your model for you; it
>   analyzes data and predictions you already have.
> - **Not experiment tracking.** MLflow / Weights & Biases / Aim own that.
> - **Not schema matching.** Valentine owns that.
> - **Not a generic dataset profiler.** ydata-profiling owns generic profiling.
>   `ml-xray` is opinionated toward decisions that affect a *model* — leakage,
>   drift, label noise, and where a trained model fails — not exhaustive column
>   statistics.

Inputs are always arrays / DataFrames (`y_true`, `y_pred`, `y_proba`, a feature
`DataFrame`, or plain embedding matrices). `ml-xray` never imports or requires a
model object.

## Capabilities

| Stage | Module | What it does |
| --- | --- | --- |
| Pre-training | `ml_xray.lint` | Dataset QA: leakage, drift, label noise, duplicates, imbalance, outliers. |
| Post-training | `ml_xray.slices` | Error analysis / slice discovery — find where a model underperforms. |
| Post-training | `ml_xray.embed` | Embedding diff — compare two embedding spaces. |
| Post-training | `ml_xray.calibration` | Can the predicted probabilities be trusted? Reliability, ECE tests, temperature. |

All three modules are implemented, return structured result objects, and emit
self-contained HTML report sections that `ml-xray report` stitches into one file.

### `ml_xray.lint` — dataset QA (Phase 1)

Each check is a pluggable `Check` subclass and emits structured `Finding`s with a
severity (`INFO` / `WARN` / `ERROR`), the offending column, backing numbers, and
row indices where applicable.

- **leakage** — feature/target correlation ≈ 1, features that deterministically
  predict the target, and duplicate rows shared across a train/test split (the
  most common silent leak).
- **drift** — per-column train-vs-test distribution drift via PSI, the
  Kolmogorov–Smirnov test (numeric), and Jensen–Shannon divergence
  (categorical).
- **label_noise** — mislabel candidates from out-of-fold predictions
  (confidently-wrong / low-margin rows); delegates to
  [`cleanlab`](https://github.com/cleanlab/cleanlab) when the `[noise]` extra is
  installed.
- **duplicates** — exact duplicate rows and near-duplicate clusters via
  MinHash + LSH.
- **imbalance** — class imbalance ratio, rare categorical levels, single-value
  columns.
- **outliers** — robust-z / IQR numeric outliers, high-null-fraction columns,
  and constant columns.

### `ml_xray.slices` — slice discovery (Phase 2)

Automatically find where a trained model underperforms — e.g. *"accuracy is 0.49
on `region=EU` (n=632) vs 0.84 overall"*. Continuous features are discretized,
slices up to `max_depth` conjunctions are enumerated with Apriori-style pruning,
each is scored and tested for significance with a Benjamini–Hochberg correction
across all slices tested, and the survivors are ranked by
`|underperformance| × log(support)`.

```python
from ml_xray.slices import SliceFinder

report = SliceFinder(metric="auto", max_depth=2, min_support=30).fit(
    X, y_true, y_pred, y_proba
).report()

for s in report.slices[:5]:
    print(s.describe(), s.support, s.metric_value, s.delta, s.p_value)
```

### `ml_xray.embed` — embedding diff (Phase 3)

Compare two embedding spaces — v1 vs v2, or embeddings over time — to see what
moved: k-NN Jaccard **neighbor overlap** (local structure), **per-point drift**
(which items moved), and **cluster stability** via Adjusted Rand Index (global
structure). Spaces of different dimensionality are aligned with orthogonal
Procrustes for the projection scatter; the overlap metrics are dimension-free.

```python
from ml_xray.embed import EmbeddingDiff

report = EmbeddingDiff(k=10).fit(emb_a, emb_b, ids=ids).report()
print(report.neighbor_overlap, report.cluster_stability)
print(report.movers[:10])         # ids whose neighborhoods changed most
```

### `ml_xray.calibration` — probability calibration

`calibration_report(y_true, y_proba)` checks whether predicted probabilities
match observed frequencies. `y_proba` is the positive-class probability (binary)
or an `(n, k)` matrix (multiclass, top-label confidence vs accuracy).

- **Reliability table**: equal-width or equal-mass (`strategy="quantile"`) bins
  with a Wilson interval on each bin's observed rate. Bins are flagged with a
  Bonferroni-adjusted test, so 15 bins don't produce false alarms by chance.
- **ECE / MCE with a p-value**: labels are redrawn from the model's own
  probabilities (consistency resampling) to get the ECE a *calibrated* model
  would show at this sample size. A small test set's inflated ECE then isn't
  mistaken for miscalibration.
- **Binary**: calibration-in-the-large (mean predicted vs event rate),
  Spiegelhalter's Z test, the logistic recalibration slope and intercept
  (slope < 1 means overconfident), and the Murphy decomposition of the Brier score.
- **Multiclass**: class-wise ECE alongside the top-label ECE.
- **Temperature scaling**: the fitted `T` (> 1 overconfident, < 1
  underconfident) and the log loss and ECE after scaling, so you can see what a
  one-parameter fix would buy.

`report.calibrated` is `False` when any test rejects. The tests are
Bonferroni-combined, so a calibrated model is flagged about `alpha` (5%) of the time.

```python
from ml_xray.calibration import calibration_report

report = calibration_report(y_test, model_proba[:, 1])
print(report.summary())        # verdict, ECE (p-value), T, slope, issues
report.to_frame()              # reliability table
report.to_html("calibration.html")
html = report.section_html()   # stitch into ml_xray.report.render_report(...)
```

## Design principles

- **Framework-agnostic** array / DataFrame contracts.
- **Deterministic & reproducible** — everything is seeded; the same input
  produces the same report.
- **Report-first** — every module returns a structured result object and can
  emit a self-contained HTML report section.
- **Statistically honest** — findings carry support size and a
  significance/effect estimate; slice discovery corrects for multiple
  comparisons.
- **Lazy optional deps** — `umap-learn`, `riskplot`/`plotly`, and `cleanlab`
  live behind extras and degrade gracefully when absent.

## Installation extras

```bash
pip install ml-xray                 # core: numpy, pandas, scikit-learn, jinja2
pip install "ml-xray[embeddings]"   # umap-learn projections for embed-diff
pip install "ml-xray[viz]"          # riskplot / plotly rich charts
pip install "ml-xray[noise]"        # cleanlab confident-learning label noise
pip install "ml-xray[all]"          # everything
```

## CLI

```bash
ml-xray lint DATA --target y [--split col] [--fail-on error] [--html out.html]
ml-xray slices PREDS [--features cols] [--metric auto] [--html out.html]
ml-xray embed-diff A.npy B.npy [--ids ids.csv] [-k 10] [--html out.html]
ml-xray report --lint DATA --target y --slices PREDS --embed A.npy B.npy --html out.html
```

`PREDS` is a CSV with `y_true,y_pred[,y_proba]` columns plus the feature columns
to slice on.

## Roadmap

- **Phase 1 — done:** `ml_xray.lint` + HTML report + `ml-xray lint` CLI.
- **Phase 2 — done:** `ml_xray.slices` + `ml-xray slices`.
- **Phase 3 — done:** `ml_xray.embed` + `ml-xray embed-diff`.
- **Phase 4 — done:** unified `ml-xray report` stitching all sections into one
  self-contained HTML file, with a matplotlib viz backend (riskplot/plotly
  polish next).

## License

[MIT](LICENSE)
