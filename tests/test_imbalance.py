"""Tests for the imbalance check: a tiny minority class and single-value columns
must be flagged; a balanced target must not be."""

from __future__ import annotations

import synthetic
from ml_xray.lint import Severity
from ml_xray.lint.base import LintContext
from ml_xray.lint.checks.imbalance import ImbalanceCheck


def test_class_imbalance_flagged():
    planted = synthetic.with_imbalance(n=1000, minority=5)
    ctx = LintContext(df=planted.df, target=planted.target)
    findings = ImbalanceCheck().run(ctx)
    imbalance = [f for f in findings if f.detail.get("kind") == "class_imbalance"]
    assert imbalance, "expected class imbalance to be flagged"
    assert imbalance[0].severity is Severity.ERROR
    assert imbalance[0].detail["ratio"] >= 100


def test_single_value_column_flagged():
    planted = synthetic.with_outliers_and_nulls()
    ctx = LintContext(df=planted.df, target=planted.target)
    findings = ImbalanceCheck().run(ctx)
    single = [f for f in findings if f.detail.get("kind") == "single_value"]
    assert any(f.column == "constant" for f in single)


def test_balanced_target_not_flagged():
    planted = synthetic.clean_classification(n=600)
    ctx = LintContext(df=planted.df, target=planted.target)
    findings = ImbalanceCheck().run(ctx)
    imbalance = [f for f in findings if f.detail.get("kind") == "class_imbalance"]
    assert imbalance == []


def _ctx(df, target="y"):
    return LintContext(df=df, target=target)


def _kinds(findings, kind):
    return [f for f in findings if f.detail.get("kind") == kind]


def test_tiny_class_flagged_even_with_mild_ratio():
    import pandas as pd

    # Ratio 6/1 is below the imbalance warning threshold, but a single-row class
    # makes any stratified split fail.
    y = ["a"] * 6 + ["b"] * 6 + ["c"]
    df = pd.DataFrame({"x": range(len(y)), "y": y})
    findings = ImbalanceCheck().run(_ctx(df))
    assert _kinds(findings, "class_imbalance") == []
    tiny = _kinds(findings, "tiny_class")
    assert len(tiny) == 1
    assert tiny[0].severity is Severity.ERROR
    assert tiny[0].detail["tiny_classes"] == {"c": 1}
    assert tiny[0].detail["max_stratified_folds"] == 1


def test_tiny_class_warns_when_some_folds_possible():
    import pandas as pd

    y = ["a"] * 20 + ["b"] * 20 + ["c"] * 3
    df = pd.DataFrame({"x": range(len(y)), "y": y})
    tiny = _kinds(ImbalanceCheck().run(_ctx(df)), "tiny_class")
    assert len(tiny) == 1
    assert tiny[0].severity is Severity.WARN
    assert tiny[0].detail["max_stratified_folds"] == 3


def test_no_tiny_class_on_balanced_target():
    planted = synthetic.clean_classification(n=600)
    ctx = LintContext(df=planted.df, target=planted.target)
    assert _kinds(ImbalanceCheck().run(ctx), "tiny_class") == []


def test_tiny_class_skipped_for_regression():
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=200), "y": rng.normal(size=200)})
    assert _kinds(ImbalanceCheck().run(_ctx(df)), "tiny_class") == []


def test_all_underrepresented_classes_listed():
    import pandas as pd

    y = ["a"] * 500 + ["b"] * 30 + ["c"] * 20 + ["d"] * 200
    df = pd.DataFrame({"x": range(len(y)), "y": y})
    imb = _kinds(ImbalanceCheck().run(_ctx(df)), "class_imbalance")
    assert len(imb) == 1
    assert imb[0].detail["underrepresented_classes"] == {"b": 30, "c": 20}
    assert "2 classes under-represented" in imb[0].message


def test_all_missing_column_reported_separately():
    import numpy as np
    import pandas as pd

    df = pd.DataFrame(
        {
            "x": range(40),
            "empty": [np.nan] * 40,
            "flagged": [1.0] * 30 + [np.nan] * 10,
            "y": [0, 1] * 20,
        }
    )
    findings = ImbalanceCheck().run(_ctx(df))
    missing = _kinds(findings, "all_missing")
    single = _kinds(findings, "single_value")
    assert [f.column for f in missing] == ["empty"]
    assert [f.column for f in single] == ["flagged"]
    assert single[0].detail["n_missing"] == 10
    assert "only missingness varies" in single[0].message
