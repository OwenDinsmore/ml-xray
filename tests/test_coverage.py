"""Tests for the coverage check: unseen categorical levels and numeric values
outside the training range in evaluation splits."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml_xray import Linter
from ml_xray.lint import Severity
from ml_xray.lint.base import LintContext, get_registry
from ml_xray.lint.checks.coverage import CoverageCheck


def _run(df, split, **kwargs):
    ctx = LintContext(df=df, target="y" if "y" in df else None, split=split)
    return CoverageCheck(**kwargs).run(ctx)


def _kind(findings, kind):
    return [f for f in findings if f.detail.get("kind") == kind]


def _iid_frame(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "u": rng.random(size=n),
            "heavy": rng.standard_t(3, size=n),
            "region": rng.choice(["EU", "US", "APAC"], size=n),
            "flag": rng.integers(0, 2, size=n).astype(bool),
            "y": rng.integers(0, 2, size=n),
        }
    )
    split = pd.Series(np.where(rng.random(n) < 0.7, "train", "test"))
    return df, split


def test_registered():
    assert "coverage" in get_registry()


def test_no_split_no_findings():
    df, _ = _iid_frame()
    assert _run(df, None) == []


@pytest.mark.parametrize("seed", range(10))
def test_iid_split_is_quiet(seed):
    # Random splits of the same distribution: test values overshoot the train range
    # by chance (seed 0 has 7 normal draws below the train min), which the exact
    # beta-binomial null absorbs.
    df, split = _iid_frame(seed=seed)
    assert _run(df, split) == []


def test_unseen_level_flagged_with_rows_and_severity():
    df, split = _iid_frame()
    test_pos = np.flatnonzero(split.to_numpy() == "test")
    planted = test_pos[:60]  # ~10% of ~600 test rows
    df.loc[planted, "region"] = "LATAM"
    df.loc[planted[:5], "region"] = "MEA"
    findings = _kind(_run(df, split), "unseen_levels")
    assert len(findings) == 1
    f = findings[0]
    assert f.column == "region"
    assert sorted(f.rows) == sorted(int(i) for i in planted)
    assert f.detail["n_unseen_levels"] == 2
    assert f.detail["unseen_levels"][0] == {"level": "LATAM", "rows": 55}
    assert f.detail["reference_split"] == "train"
    assert f.detail["comparison_split"] == "test"
    expected_share = 60 / len(test_pos)
    assert f.detail["share"] == pytest.approx(expected_share)
    assert f.severity is (Severity.ERROR if expected_share >= 0.10 else Severity.WARN)


def test_unseen_level_severity_scales_with_share():
    df, split = _iid_frame()
    test_pos = np.flatnonzero(split.to_numpy() == "test")
    df.loc[test_pos[:1], "region"] = "LATAM"
    (f,) = _kind(_run(df, split), "unseen_levels")
    assert f.severity is Severity.INFO
    df.loc[test_pos[:20], "region"] = "LATAM"
    (f,) = _kind(_run(df, split), "unseen_levels")
    assert f.severity is Severity.WARN


def test_level_only_in_train_is_not_flagged():
    df, split = _iid_frame()
    train_pos = np.flatnonzero(split.to_numpy() == "train")
    df.loc[train_pos[:30], "region"] = "LATAM"
    assert _kind(_run(df, split), "unseen_levels") == []


def test_nulls_are_not_unseen_levels():
    df, split = _iid_frame()
    test_pos = np.flatnonzero(split.to_numpy() == "test")
    df["region"] = df["region"].astype(object)
    df.loc[test_pos[:100], "region"] = None
    assert _kind(_run(df, split), "unseen_levels") == []


def test_out_of_range_flagged():
    df, split = _iid_frame()
    test_pos = np.flatnonzero(split.to_numpy() == "test")
    df.loc[test_pos[:150], "u"] += 10.0  # far beyond the train max
    findings = _kind(_run(df, split), "out_of_range")
    assert [f.column for f in findings] == ["u"]
    f = findings[0]
    # Planted rows plus at most a couple of chance overshoots of the bounded column.
    assert 150 <= f.detail["n_above"] + f.detail["n_below"] <= 153
    assert {int(i) for i in test_pos[:150]} <= set(f.rows)
    assert f.detail["p_value"] < 1e-10
    assert f.detail["max_excess_sd"] > 5
    assert f.severity is Severity.ERROR  # 150 / ~600 > 20%


def test_out_of_range_below_and_warn():
    df, split = _iid_frame()
    test_pos = np.flatnonzero(split.to_numpy() == "test")
    df.loc[test_pos[:40], "u"] -= 10.0  # ~6-7% of the test split
    (f,) = _kind(_run(df, split), "out_of_range")
    assert 40 <= f.detail["n_below"] <= 43
    assert f.severity is Severity.WARN


def test_small_overshoot_needs_share_and_significance():
    df, split = _iid_frame()
    test_pos = np.flatnonzero(split.to_numpy() == "test")
    df.loc[test_pos[:5], "u"] += 10.0  # <1% of test rows, p ~ 0.01 under the null
    assert _kind(_run(df, split), "out_of_range") == []
    loose = _kind(_run(df, split, range_min_share=0.0), "out_of_range")
    assert [f for f in loose if f.column == "u"] == []  # p ~ 0.01 > alpha=1e-3
    looser = _kind(_run(df, split, range_min_share=0.0, alpha=0.05), "out_of_range")
    (f,) = [f for f in looser if f.column == "u"]
    assert f.severity is Severity.INFO
    assert f.detail["p_value"] < 0.05


def test_integer_codes_beyond_train_range():
    # Ordinal / integer-coded categories that only appear at evaluation time.
    rng = np.random.default_rng(3)
    n = 1000
    df = pd.DataFrame({"grade": rng.integers(1, 6, size=n)})
    split = pd.Series(["train"] * 800 + ["test"] * 200)
    df.loc[900:, "grade"] = 6
    (f,) = _run(df, split)
    assert f.detail["kind"] == "out_of_range"
    assert f.detail["n_above"] == 100
    assert f.severity is Severity.ERROR


def test_identifier_and_split_and_datetime_columns_skipped():
    rng = np.random.default_rng(0)
    n = 400
    split = pd.Series(np.where(np.arange(n) < 300, "train", "test"))
    df = pd.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(n)],
            "split": split.to_numpy(),
            "ts": pd.date_range("2024-01-01", periods=n, freq="D"),
            "x": rng.normal(size=n),
            "u": rng.random(size=n),
        }
    )
    assert _run(df, split) == []


def test_reference_falls_back_to_largest_split_and_multiple_comparisons():
    rng = np.random.default_rng(1)
    n = 900
    split = pd.Series(["fit"] * 600 + ["val"] * 150 + ["holdout"] * 150)
    df = pd.DataFrame({"c": rng.choice(["a", "b"], size=n)})
    df.loc[600:609, "c"] = "z"  # val
    df.loc[750:799, "c"] = "z"  # holdout
    findings = _run(df, split)
    assert {f.detail["comparison_split"] for f in findings} == {"val", "holdout"}
    assert all(f.detail["reference_split"] == "fit" for f in findings)
    by_split = {f.detail["comparison_split"]: f for f in findings}
    assert by_split["val"].detail["n_rows"] == 10
    assert by_split["holdout"].detail["n_rows"] == 50
    assert by_split["holdout"].severity is Severity.ERROR


def test_numeric_split_labels_and_json_serializable():
    rng = np.random.default_rng(2)
    n = 500
    split = pd.Series(np.where(np.arange(n) < 400, 0, 1))
    df = pd.DataFrame({"code": rng.choice([10, 20], size=n).astype(object)})
    df.loc[450:, "code"] = 30
    findings = _run(df, split)
    assert len(findings) == 1
    payload = json.dumps([f.to_dict() for f in findings])
    assert '"level": 30' in payload
    assert findings[0].detail["reference_split"] == 0


def test_max_rows_caps_row_list():
    df, split = _iid_frame()
    test_pos = np.flatnonzero(split.to_numpy() == "test")
    df.loc[test_pos[:100], "region"] = "LATAM"
    (f,) = _kind(_run(df, split, max_rows=7), "unseen_levels")
    assert len(f.rows) == 7
    assert f.detail["n_rows"] == 100


def test_invalid_parameters():
    with pytest.raises(ValueError):
        CoverageCheck(unseen_warn=0.5, unseen_error=0.1)
    with pytest.raises(ValueError):
        CoverageCheck(range_warn=0.5, range_error=0.1)
    with pytest.raises(ValueError):
        CoverageCheck(alpha=0)


def test_linter_integration_gates_on_unseen_levels():
    df, split = _iid_frame()
    test_pos = np.flatnonzero(split.to_numpy() == "test")
    df.loc[test_pos[:200], "region"] = "LATAM"
    report = Linter(checks=[CoverageCheck()], target="y").run(df, split=split)
    assert not report
    assert report.findings[0].check == "coverage"
