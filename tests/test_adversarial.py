"""Tests for ml_xray.adversarial (train-vs-test domain classifier)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml_xray.adversarial import AdversarialValidation, encode_frame


def _frame(rng, n, *, shift=0.0, scale=1.0, id_offset=None, null_rate=0.0, cat_p=None):
    df = pd.DataFrame(
        {
            "a": rng.normal(shift, 1.0, n),
            "b": rng.normal(0.0, scale, n),
            "c": rng.choice(list("xyz"), n, p=cat_p),
            "d": rng.normal(0.0, 1.0, n),
        }
    )
    if null_rate:
        df.loc[rng.random(n) < null_rate, "d"] = np.nan
    if id_offset is not None:
        df.insert(0, "row_id", np.arange(id_offset, id_offset + n))
    return df


def _col(res, name):
    return next(c for c in res.columns if c.column == name)


# --------------------------------------------------------------------------- #
# encode_frame
# --------------------------------------------------------------------------- #


def test_encode_frame_types_and_sources():
    df = pd.DataFrame(
        {
            "num": [1.0, np.nan, 3.0, np.inf],
            "flag": [True, False, True, False],
            "cat": ["a", "b", None, "a"],
            "when": pd.to_datetime(["2020-01-01", None, "2020-01-03", "2020-01-04"], utc=True),
            "dur": pd.to_timedelta([1, 2, 3, 4], unit="s"),
        }
    )
    X, names, sources = encode_frame(df)
    assert X.shape == (4, len(names)) == (4, len(sources))
    assert names == ["num", "flag", "cat=a", "cat=b", "cat=<missing>", "when", "dur"]
    assert sources == ["num", "flag", "cat", "cat", "cat", "when", "dur"]
    # NaN and inf survive as NaN (not imputed) so missingness shift is visible.
    assert np.isnan(X[1, 0]) and np.isnan(X[3, 0])
    assert np.isnan(X[1, names.index("when")])
    assert X[2, names.index("when")] - X[0, names.index("when")] == pytest.approx(2 * 86400)
    assert X[:, names.index("cat=<missing>")].tolist() == [0, 0, 1, 0]
    assert X[:, names.index("dur")].tolist() == [1, 2, 3, 4]
    # The input frame is untouched.
    assert np.isinf(df["num"].iloc[3])


def test_encode_frame_high_cardinality_uses_frequency():
    df = pd.DataFrame({"k": [f"id{i}" for i in range(30)] + ["id0"] * 10})
    X, names, sources = encode_frame(df, max_onehot=5)
    assert names == ["k<freq>"] and sources == ["k"]
    assert X[0, 0] == pytest.approx(11 / 40)
    assert X[1, 0] == pytest.approx(1 / 40)


def test_encode_frame_skips_all_null_object_column():
    X, names, _ = encode_frame(pd.DataFrame({"e": [None, None], "n": [1, 2]}))
    assert names == ["n"] and X.shape == (2, 1)


# --------------------------------------------------------------------------- #
# Verdicts and significance
# --------------------------------------------------------------------------- #


def test_identical_distributions_are_indistinguishable():
    rng = np.random.default_rng(0)
    res = AdversarialValidation(random_state=0).fit(_frame(rng, 800), _frame(rng, 400))
    assert res.verdict == "indistinguishable"
    assert res.ok
    assert 0.4 < res.auc < 0.56
    assert res.auc_ci[0] <= res.auc <= res.auc_ci[1]
    assert len(res.fold_aucs) == 5
    assert "cannot tell the datasets apart" in res.summary()


def test_null_false_positive_rate_is_controlled():
    # The per-fold Bonferroni test must hold its level under H0 (the pooled
    # out-of-fold Mann-Whitney does not).
    from sklearn.ensemble import HistGradientBoostingClassifier

    model = HistGradientBoostingClassifier(max_iter=30, random_state=0)
    rejections = 0
    for seed in range(40):
        rng = np.random.default_rng(seed + 123)
        a = pd.DataFrame({"x": rng.normal(size=300), "y": rng.normal(size=300)})
        b = pd.DataFrame({"x": rng.normal(size=150), "y": rng.normal(size=150)})
        res = AdversarialValidation(model=model, random_state=seed, n_repeats=1).fit(a, b)
        rejections += res.p_value < 0.05
        assert 0.0 <= res.p_value <= 1.0
    assert rejections <= 6  # nominal 2 of 40; generous binomial slack


def test_location_shift_is_detected_and_attributed():
    rng = np.random.default_rng(1)
    res = AdversarialValidation(random_state=0).fit(_frame(rng, 1500), _frame(rng, 1500, shift=1.0))
    assert res.verdict in ("moderate", "severe")
    assert not res.ok
    assert res.p_value < 1e-6
    assert res.columns[0].column == "a"
    assert res.columns[0].share > 0.7
    assert _col(res, "a").univariate_auc > 0.65
    assert _col(res, "b").univariate_auc < 0.58


def test_scale_shift_is_detected_not_just_location():
    rng = np.random.default_rng(2)
    res = AdversarialValidation(random_state=0).fit(_frame(rng, 1500), _frame(rng, 1500, scale=3.0))
    assert res.verdict != "indistinguishable"
    assert res.columns[0].column == "b"
    # Single-feature model (not a rank AUC) sees variance changes.
    assert _col(res, "b").univariate_auc > 0.65


def test_missingness_shift_is_detected():
    rng = np.random.default_rng(3)
    res = AdversarialValidation(random_state=0).fit(
        _frame(rng, 1500), _frame(rng, 1500, null_rate=0.5)
    )
    assert res.verdict != "indistinguishable"
    assert res.columns[0].column == "d"


def test_categorical_shift_groups_one_hot_columns():
    rng = np.random.default_rng(4)
    res = AdversarialValidation(random_state=0).fit(
        _frame(rng, 1500, cat_p=[0.6, 0.3, 0.1]), _frame(rng, 1500, cat_p=[0.1, 0.3, 0.6])
    )
    names = [c.column for c in res.columns]
    assert names[0] == "c"
    assert sorted(names) == ["a", "b", "c", "d"]  # one entry per source column


def test_interaction_shift_invisible_to_marginals():
    # Same marginals, flipped correlation: a joint shift per-column drift misses.
    rng = np.random.default_rng(5)
    n = 2000
    cov_pos = [[1, 0.9], [0.9, 1]]
    cov_neg = [[1, -0.9], [-0.9, 1]]
    a = pd.DataFrame(rng.multivariate_normal([0, 0], cov_pos, n), columns=["u", "v"])
    b = pd.DataFrame(rng.multivariate_normal([0, 0], cov_neg, n), columns=["u", "v"])
    res = AdversarialValidation(random_state=0).fit(a, b)
    assert res.verdict in ("moderate", "severe")
    for c in res.columns:
        assert c.univariate_auc < 0.58
        assert c.importance > 0.05


# --------------------------------------------------------------------------- #
# Identifier columns
# --------------------------------------------------------------------------- #


def test_row_id_with_disjoint_ranges_is_flagged():
    rng = np.random.default_rng(6)
    res = AdversarialValidation(random_state=0).fit(
        _frame(rng, 600, id_offset=0), _frame(rng, 300, id_offset=600)
    )
    assert res.verdict == "severe"
    top = res.columns[0]
    assert top.column == "row_id"
    assert "non-overlapping" in top.id_like
    assert _col(res, "a").id_like is None
    assert "id-like" in res.summary()


def test_string_key_is_flagged():
    rng = np.random.default_rng(7)
    a = _frame(rng, 300)
    b = _frame(rng, 300)
    a["key"] = [f"u{i}" for i in range(300)]
    b["key"] = [f"u{i}" for i in range(300, 600)]
    res = AdversarialValidation(random_state=0).fit(a, b)
    assert _col(res, "key").id_like == "unique string key (one value per row)"


def test_detect_ids_off():
    rng = np.random.default_rng(6)
    res = AdversarialValidation(random_state=0, detect_ids=False).fit(
        _frame(rng, 300, id_offset=0), _frame(rng, 300, id_offset=300)
    )
    assert all(c.id_like is None for c in res.columns)


# --------------------------------------------------------------------------- #
# Follow-ups
# --------------------------------------------------------------------------- #


def test_suggest_drops_removes_leaky_id_first():
    rng = np.random.default_rng(8)
    res = AdversarialValidation(random_state=0).fit(
        _frame(rng, 600, id_offset=0), _frame(rng, 300, id_offset=600)
    )
    steps = res.suggest_drops()
    assert steps[0] == {"dropped": [], "auc": res.auc, "verdict": res.verdict}
    assert steps[1]["dropped"] == ["row_id"]
    assert steps[-1]["auc"] <= 0.55
    assert len(steps) == 2


def test_suggest_drops_respects_max_steps():
    rng = np.random.default_rng(9)
    res = AdversarialValidation(random_state=0).fit(
        _frame(rng, 800), _frame(rng, 800, shift=1.0, scale=3.0)
    )
    steps = res.suggest_drops(target_auc=0.5, max_steps=1)
    assert len(steps) == 2
    assert steps[1]["auc"] < steps[0]["auc"]


def test_importance_weights_correct_the_shift():
    rng = np.random.default_rng(10)
    ref = _frame(rng, 3000)
    cmp_ = _frame(rng, 1500, shift=0.7)
    res = AdversarialValidation(random_state=0).fit(ref, cmp_)
    w, ess = res.importance_weights()
    assert w.shape == (3000,)
    assert np.all(w > 0)
    assert w.mean() == pytest.approx(1.0)
    assert 1 < ess < 3000
    weighted_mean = np.average(ref["a"], weights=w)
    assert abs(weighted_mean - cmp_["a"].mean()) < abs(ref["a"].mean() - cmp_["a"].mean()) / 2
    # Uncapped weights are at least as dispersed as capped ones.
    w2, ess2 = res.importance_weights(max_weight=None)
    assert ess2 <= ess + 1e-9


def test_importance_weights_validation():
    rng = np.random.default_rng(11)
    res = AdversarialValidation(random_state=0).fit(_frame(rng, 100), _frame(rng, 100))
    with pytest.raises(ValueError):
        res.importance_weights(clip=0.6)
    with pytest.raises(ValueError):
        res.importance_weights(max_weight=0)


def test_most_comparison_like_rows():
    rng = np.random.default_rng(12)
    ref = _frame(rng, 1000)
    res = AdversarialValidation(random_state=0).fit(ref, _frame(rng, 1000, shift=1.5))
    idx = res.most_comparison_like(0.1)
    assert len(idx) == 100 and len(set(idx)) == 100
    assert ref["a"].iloc[idx].mean() > ref["a"].mean() + 0.5
    assert len(res.most_comparison_like(5)) == 5
    assert len(res.most_comparison_like(10_000)) == 1000
    with pytest.raises(ValueError):
        res.most_comparison_like(0)


# --------------------------------------------------------------------------- #
# API surface and validation
# --------------------------------------------------------------------------- #


def test_exports_and_json_roundtrip():
    rng = np.random.default_rng(13)
    res = AdversarialValidation(random_state=0).fit(_frame(rng, 200), _frame(rng, 200, shift=1.0))
    frame = res.to_frame()
    assert list(frame.columns) == [
        "column",
        "importance",
        "importance_std",
        "univariate_auc",
        "share",
        "id_like",
    ]
    assert len(frame) == 4
    assert frame["share"].sum() == pytest.approx(1.0)
    payload = json.loads(res.to_json())
    assert payload["verdict"] == res.verdict
    assert payload["ok"] == res.ok
    assert len(payload["fold_aucs"]) == 5
    assert "scores" not in payload
    assert res.reference_scores.shape == (200,) and res.comparison_scores.shape == (200,)
    assert res.top_columns(2) == res.columns[:2]


def test_deterministic_given_seed():
    rng = np.random.default_rng(14)
    a, b = _frame(rng, 300), _frame(rng, 300, shift=0.5)
    r1 = AdversarialValidation(random_state=3).fit(a, b)
    r2 = AdversarialValidation(random_state=3).fit(a, b)
    assert r1.auc == r2.auc
    assert r1.to_dict() == r2.to_dict()


def test_column_selection_and_shared_columns_only():
    rng = np.random.default_rng(15)
    a = _frame(rng, 200)
    b = _frame(rng, 200).drop(columns=["d"])
    b["only_b"] = 1.0
    res = AdversarialValidation(random_state=0).fit(a, b, exclude=["c"])
    assert sorted(c.column for c in res.columns) == ["a", "b"]
    res = AdversarialValidation(random_state=0).fit(a, b, columns=["a"])
    assert [c.column for c in res.columns] == ["a"]
    with pytest.raises(ValueError, match="not present in both"):
        AdversarialValidation().fit(a, b, columns=["d"])


def test_max_rows_subsamples():
    rng = np.random.default_rng(16)
    res = AdversarialValidation(random_state=0, max_rows=150).fit(
        _frame(rng, 1000), _frame(rng, 120)
    )
    assert res.n_reference == 150 and res.n_comparison == 120
    assert res.scores.shape == (270,)


def test_custom_model():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(17)
    a = pd.DataFrame({"x": rng.normal(size=400)})
    b = pd.DataFrame({"x": rng.normal(1.0, size=400)})
    res = AdversarialValidation(model=LogisticRegression(), random_state=0).fit(a, b)
    assert res.auc > 0.7


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_splits": 1},
        {"n_repeats": 0},
        {"thresholds": (0.7, 0.6, 0.8)},
        {"thresholds": (0.4, 0.6, 0.8)},
        {"alpha": 0.0},
        {"max_rows": 2},
    ],
)
def test_constructor_validation(kwargs):
    with pytest.raises(ValueError):
        AdversarialValidation(**kwargs)


def test_fit_validation():
    v = AdversarialValidation()
    df = pd.DataFrame({"a": range(10)})
    with pytest.raises(TypeError):
        v.fit(df.to_numpy(), df)
    with pytest.raises(ValueError, match="no shared"):
        v.fit(df, pd.DataFrame({"b": range(10)}))
    with pytest.raises(ValueError, match="at least n_splits"):
        v.fit(df, df.head(3))
    dup = pd.DataFrame([[1, 2]] * 10, columns=["a", "a"])
    with pytest.raises(ValueError, match="duplicate"):
        v.fit(dup, df)


def test_constant_columns_give_chance():
    a = pd.DataFrame({"k": [1.0] * 50, "e": [None] * 50})
    b = pd.DataFrame({"k": [1.0] * 50, "e": [None] * 50})
    res = AdversarialValidation(random_state=0).fit(a, b)
    assert res.verdict == "indistinguishable"
    assert res.auc == pytest.approx(0.5)
