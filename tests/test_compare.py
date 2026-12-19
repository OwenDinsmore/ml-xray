"""Tests for ModelComparison: a candidate that wins overall but regresses on a
planted slice must surface that slice as a (hidden) regression; identical or
uniformly-noisier models must not produce spurious slices; paired tests must
match their textbook definitions."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest, ttest_rel

from ml_xray.cli import main
from ml_xray.slices import ComparisonReport, ModelComparison, paired_pvalue


def _hidden_regression(n: int = 3000, seed: int = 0):
    """Model B fixes many errors everywhere but breaks region=EU."""
    rng = np.random.default_rng(seed)
    region = rng.choice(["EU", "US", "APAC"], size=n, p=[0.2, 0.5, 0.3])
    tenure = rng.uniform(0, 24, n)
    y = rng.integers(0, 2, n)
    a = y.copy()
    a[rng.uniform(size=n) < 0.20] ^= 1  # A: 80% accurate everywhere
    b = y.copy()
    eu = region == "EU"
    b[~eu & (rng.uniform(size=n) < 0.08)] ^= 1  # B: 92% outside EU
    b[eu & (rng.uniform(size=n) < 0.35)] ^= 1  # B: 65% in EU
    X = pd.DataFrame({"region": region, "tenure": tenure})
    return X, y, a, b


def test_hidden_regression_surfaces_planted_slice():
    X, y, a, b = _hidden_regression()
    rep = ModelComparison(metric="accuracy", min_support=50).fit(X, y, a, b).report()
    assert isinstance(rep, ComparisonReport)
    assert rep.overall.change > 0  # B wins on aggregate
    assert rep.overall.p_value < 1e-6
    assert rep.regressions, "the EU regression must be found"
    top = rep.regressions[0]
    assert top.predicate == {"region": "EU"}
    assert top.metric_b < top.metric_a
    assert top.delta < 0 and top.change < 0 and top.is_regression
    assert top.broken > top.fixed
    # Region-only regression: no deeper EU child survives parent pruning.
    assert all(set(s.predicate) == {"region"} for s in rep.regressions)
    assert rep.hidden_regressions == rep.regressions
    assert not rep  # falsy when any regression exists
    # Improvements are the non-EU regions.
    assert {s.predicate.get("region") for s in rep.improvements if len(s.predicate) == 1} >= {
        "US",
        "APAC",
    }
    assert "region=EU" in rep.summary()


def test_identical_models_report_nothing():
    X, y, a, _ = _hidden_regression()
    rep = ModelComparison(min_support=50).fit(X, y, a, a.copy()).report()
    assert rep.regressions == [] and rep.improvements == []
    assert rep.overall.delta == 0 and rep.overall.p_value == 1.0
    assert rep.overall.fixed == rep.overall.broken == 0
    assert bool(rep)
    assert rep.hidden_regressions == []


def test_uniform_noise_no_false_slices():
    # B is A with independent symmetric flips: no slice should be significant.
    false_hits = 0
    for seed in range(5):
        rng = np.random.default_rng(100 + seed)
        n = 2000
        X = pd.DataFrame({"region": rng.choice(list("ABCD"), size=n), "x": rng.normal(size=n)})
        y = rng.integers(0, 2, n)
        a = y.copy()
        a[rng.uniform(size=n) < 0.15] ^= 1
        b = y.copy()
        b[rng.uniform(size=n) < 0.15] ^= 1
        rep = ModelComparison(min_support=50).fit(X, y, a, b).report()
        false_hits += len(rep.regressions) + len(rep.improvements)
    assert false_hits <= 1


def test_regression_task_mse_and_mae():
    rng = np.random.default_rng(1)
    n = 1500
    seg = rng.choice(["new", "old"], size=n, p=[0.3, 0.7])
    X = pd.DataFrame({"segment": seg, "size": rng.uniform(1, 100, n)})
    y = rng.normal(10, 3, n)
    a = y + rng.normal(0, 1.0, n)
    b = y + rng.normal(0, 0.5, n)
    new = seg == "new"
    b[new] = y[new] + rng.normal(0, 2.0, new.sum())  # B worse on new customers
    for metric in ("mse", "mae"):
        rep = ModelComparison(metric=metric, min_support=50).fit(X, y, a, b).report()
        assert rep.metric == metric
        preds = [s.predicate for s in rep.regressions]
        assert {"segment": "new"} in preds
        # No regressed slice lies in the segment where B is genuinely better
        # (size bins may regress: they mix in the planted "new" rows).
        assert not any(p.get("segment") == "old" for p in preds)
        assert {"segment": "old"} in [s.predicate for s in rep.improvements]
        top = rep.regressions[preds.index({"segment": "new"})]
        # Lower-is-better metric: delta positive (worse), change negative.
        assert top.delta > 0 and top.change < 0
        assert top.metric_b > top.metric_a


def test_slice_metrics_match_direct_computation():
    X, y, a, b = _hidden_regression()
    rep = ModelComparison(metric="accuracy", min_support=50).fit(X, y, a, b).report()
    eu = (X["region"] == "EU").to_numpy()
    top = rep.regressions[0]
    assert top.support == eu.sum()
    assert top.metric_a == pytest.approx((a[eu] == y[eu]).mean())
    assert top.metric_b == pytest.approx((b[eu] == y[eu]).mean())
    assert top.fixed == int(((a != y) & (b == y))[eu].sum())
    assert top.broken == int(((a == y) & (b != y))[eu].sum())
    assert rep.overall.metric_a == pytest.approx((a == y).mean())


def test_paired_pvalue_matches_mcnemar_and_ttest():
    rng = np.random.default_rng(3)
    la = (rng.uniform(size=400) < 0.2).astype(float)
    lb = (rng.uniform(size=400) < 0.3).astype(float)
    fixed = int(((la == 1) & (lb == 0)).sum())
    broken = int(((la == 0) & (lb == 1)).sum())
    expected = binomtest(broken, fixed + broken, 0.5).pvalue
    assert paired_pvalue(la, lb, "classification") == pytest.approx(expected)

    ra = rng.exponential(1.0, 300)
    rb = ra + rng.normal(0.1, 0.5, 300)
    assert paired_pvalue(ra, rb, "regression") == pytest.approx(ttest_rel(rb, ra).pvalue)


def test_paired_pvalue_degenerate_cases():
    z = np.zeros(10)
    assert paired_pvalue(z, z, "classification") == 1.0
    assert paired_pvalue(z, z, "regression") == 1.0
    assert paired_pvalue(z, z + 1.0, "regression") == 0.0  # constant shift
    assert paired_pvalue(np.zeros(1), np.ones(1), "regression") == 1.0
    with pytest.raises(ValueError):
        paired_pvalue(np.zeros(3), np.zeros(4), "regression")


def test_input_validation():
    X, y, a, b = _hidden_regression(n=200)
    with pytest.raises(ValueError, match="same length"):
        ModelComparison().fit(X, y, a, b[:-1])
    with pytest.raises(TypeError):
        ModelComparison().fit(X.to_numpy(), y, a, b)
    with pytest.raises(ValueError, match="missing"):
        ModelComparison().fit(X, np.where(np.arange(200) == 0, np.nan, y), a, b)
    with pytest.raises(ValueError):
        ModelComparison(max_depth=0)
    with pytest.raises(ValueError):
        ModelComparison(significance=1.5)
    with pytest.raises(ValueError):
        ModelComparison(min_change=-1)
    with pytest.raises(RuntimeError):
        ModelComparison().report()
    yr = np.linspace(0, 1, 200)
    with pytest.raises(ValueError, match="NaN"):
        ModelComparison().fit(X, yr, yr, np.where(np.arange(200) == 5, np.nan, yr))


def test_min_change_and_top_k():
    X, y, a, b = _hidden_regression()
    rep = (
        ModelComparison(metric="accuracy", min_support=50, min_change=0.5).fit(X, y, a, b).report()
    )
    assert rep.regressions == [] and rep.improvements == []
    rep = ModelComparison(metric="accuracy", min_support=50, top_k=1).fit(X, y, a, b).report()
    assert len(rep.regressions) <= 1 and len(rep.improvements) <= 1


def test_ranking_descending_and_names():
    X, y, a, b = _hidden_regression()
    rep = (
        ModelComparison(metric="accuracy", min_support=50)
        .fit(X, y, a, b, names=("v1", "v2"))
        .report()
    )
    harms = [abs(s.change) * np.log(max(s.support, 2)) for s in rep.improvements]
    assert harms == sorted(harms, reverse=True)
    assert rep.name_a == "v1" and rep.name_b == "v2"
    assert rep.summary().startswith("v2 vs v1")


def test_to_dict_is_json_safe_and_frame_shape():
    X, y, a, b = _hidden_regression()
    X = X.assign(code=np.where(X["region"] == "EU", 7, 3).astype(np.int64))
    rep = ModelComparison(metric="accuracy", min_support=50).fit(X, y, a, b).report()
    d = json.loads(json.dumps(rep.to_dict()))
    assert d["hidden_regression"] is True
    assert d["regressions"][0]["change"] < 0
    df = rep.to_frame()
    assert list(df["kind"].unique())[0] == "regression"
    assert len(df) == len(rep.regressions) + len(rep.improvements)
    empty = ModelComparison().fit(X, y, a, a).report().to_frame()
    assert empty.empty and "slice" in empty.columns


def test_string_labels_and_f1():
    X, y, a, b = _hidden_regression()
    labels = np.array(["no", "yes"])
    rep = (
        ModelComparison(metric="f1", min_support=50)
        .fit(X, labels[y], labels[a], labels[b])
        .report()
    )
    assert rep.metric == "f1"
    assert rep.regressions[0].predicate == {"region": "EU"}


def test_cli_compare(tmp_path, capsys):
    X, y, a, b = _hidden_regression()
    path = tmp_path / "preds.csv"
    X.assign(y_true=y, y_pred_a=a, y_pred_b=b).to_csv(path, index=False)

    assert main(["compare", str(path), "--min-support", "50"]) == 0
    out = capsys.readouterr().out
    assert "region=EU" in out and "not worse overall" in out

    assert main(["compare", str(path), "--min-support", "50", "--fail-on-regression"]) == 1
    capsys.readouterr()

    out_json = tmp_path / "cmp.json"
    assert main(["compare", str(path), "--min-support", "50", "--json", str(out_json)]) == 0
    assert json.loads(out_json.read_text())["regressions"][0]["predicate"] == {"region": "EU"}
    capsys.readouterr()

    assert main(["compare", str(path), "--min-support", "50", "--json", "-"]) == 0
    assert json.loads(capsys.readouterr().out)["metric"] == "accuracy"


def test_cli_compare_bad_input(tmp_path, capsys):
    path = tmp_path / "p.csv"
    pd.DataFrame({"y_true": [0, 1], "y_pred_a": [0, 1], "f": [1, 2]}).to_csv(path, index=False)
    assert main(["compare", str(path)]) == 2
    assert "y_pred_b" in capsys.readouterr().err
    assert main(["compare", str(path), "--b", "y_pred_a", "--features", "nope"]) == 2
    assert "nope" in capsys.readouterr().err
