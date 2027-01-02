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

### `ml_xray.reclassification` — does the new risk model improve on the old one?

Replacing a risk model (a new feature, a new lab value, a retrain) is usually
argued with a paired AUC test plus NRI/IDI, and each has known traps.
`Reclassification` takes baseline and candidate probabilities scored on the
same evaluation rows and reports DeLong's paired AUC test (tie-aware midrank
form) with CIs; with risk `cutoffs`, the old x new category tables by outcome,
the categorical NRI split into its **event** and **non-event** components, the
continuous NRI>0 and the IDI, each with Pencina's test and class-stratified
bootstrap CIs; Cook-Ridker reclassification calibration (observed vs predicted
risk in every populated old x new cell, per model) and, for the rows the
candidate moved up or down a category, which model's risk the observed rate
agrees with; and paired Brier / log-loss differences. Because NRI and IDI can
reward a miscalibrated candidate that only spreads its probabilities out, a
significant NRI/IDI gain that neither the AUC nor a proper score backs is
flagged `nri_without_score_gain`. With `groups`, groups where the candidate
discriminates significantly worse are flagged. All tests share one BH family.

```python
from ml_xray.reclassification import Reclassification

report = Reclassification(cutoffs=(0.05, 0.20)).fit(
    y_true, p_old, p_new, groups=X_eval["site"]
)
print(report.summary())           # verdict: improves / worse / mixed / nri_only / no_difference
report.auc, report.nri, report.idi, report.scores
report.tables["events"], report.cells, report.calibration, report.reclassified
report.plot(y_true, p_old, p_new)  # needs matplotlib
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
