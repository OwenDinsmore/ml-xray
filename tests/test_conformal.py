"""Tests for ml_xray.conformal (split-conformal prediction sets)."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from ml_xray.conformal import (
    ConformalSets,
    conformal_quantile,
    nonconformity_scores,
    wilson_interval,
)


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def calibrated(n=4000, k=5, seed=0, temp=1.5):
    """Probabilities from a random logit model; labels drawn from them (perfect calibration)."""
    rng = np.random.default_rng(seed)
    p = _softmax(rng.normal(size=(n, k)) * temp)
    y = np.array([rng.choice(k, p=row) for row in p])
    return y, p


def hard_class(n=6000, k=4, seed=1):
    """Class 3 rows get probabilities that look like class 0 rows (model blind to class 3)."""
    rng = np.random.default_rng(seed)
    y = rng.choice(k, size=n, p=[0.3, 0.3, 0.25, 0.15])
    logits = rng.normal(scale=0.3, size=(n, k))
    easy = y < 3
    logits[easy, y[easy]] += 3.0
    logits[~easy, 0] += 3.0  # class 3 looks like class 0
    logits[~easy, 3] += 1.0
    return y, _softmax(logits)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def test_conformal_quantile_rank_and_small_n():
    s = np.arange(1, 10, dtype=float)  # n=9, ceil(10*0.9)=9 -> 9th smallest
    assert conformal_quantile(s, 0.1) == 9.0
    assert conformal_quantile(s, 0.5) == 5.0  # ceil(10*0.5)=5
    assert math.isinf(conformal_quantile(s[:5], 0.1))  # ceil(6*0.9)=6 > 5
    assert math.isinf(conformal_quantile(np.array([]), 0.1))


def test_aps_and_raps_scores_by_hand():
    p = np.array([[0.5, 0.3, 0.2]])
    aps = nonconformity_scores(p, "aps")
    np.testing.assert_allclose(aps, [[0.5, 0.8, 1.0]])
    raps = nonconformity_scores(p, "raps", raps_lambda=0.1, k_reg=1)
    np.testing.assert_allclose(raps, [[0.5, 0.9, 1.2]])
    rand = nonconformity_scores(p, "aps", u=np.array([0.0]))
    np.testing.assert_allclose(rand, [[0.0, 0.5, 0.8]])
    np.testing.assert_allclose(nonconformity_scores(p, "lac"), 1 - p)
    with pytest.raises(ValueError):
        nonconformity_scores(p, "bogus")


def test_wilson_interval_contains_estimate():
    lo, hi = wilson_interval(90, 100)
    assert lo < 0.9 < hi
    assert 0.82 < lo < 0.84 and 0.94 < hi < 0.95
    assert all(math.isnan(v) for v in wilson_interval(0, 0))


# --------------------------------------------------------------------------
# calibrated model: all methods valid
# --------------------------------------------------------------------------


def test_calibrated_model_all_methods_cover():
    y, p = calibrated()
    res = ConformalSets(alpha=0.1, seed=3).fit(y, p)
    assert res.n_calib == 2000 and res.n_eval == 2000
    for m in res.methods.values():
        assert m.coverage > 0.87, m.method
        assert not m.undercovered, m.method
        assert m.n_undercovered_classes == 0, m.method
        assert 0.0 <= m.empty_rate <= 1.0
    assert res.ok and bool(res)
    lo, hi = res.expected_band
    assert lo < 0.9 < hi
    # LAC minimises expected set size for calibrated probabilities.
    assert res["lac"].mean_size <= res["aps"].mean_size + 1e-9


@pytest.mark.parametrize("method", ["lac", "aps", "raps", "mondrian"])
def test_marginal_coverage_guarantee_over_splits(method):
    y, p = calibrated(n=1000, k=4, seed=11)
    covs = [
        ConformalSets(alpha=0.2, methods=[method], seed=s).fit(y, p)[method].coverage
        for s in range(30)
    ]
    assert np.mean(covs) >= 0.8 - 0.01


def test_randomized_aps_is_tighter_and_still_covers():
    y, p = calibrated(n=6000, seed=5)
    det = ConformalSets(alpha=0.1, methods=["aps"], seed=1).fit(y, p)["aps"]
    rnd = ConformalSets(alpha=0.1, methods=["aps"], randomized=True, seed=1).fit(y, p)["aps"]
    assert rnd.mean_size < det.mean_size
    assert abs(rnd.coverage - 0.9) < 0.02


# --------------------------------------------------------------------------
# class-conditional failure and the Mondrian fix
# --------------------------------------------------------------------------


def test_hard_class_flagged_and_mondrian_recommended():
    y, p = hard_class()
    res = ConformalSets(alpha=0.1, seed=1).fit(y, p)
    lac = res.class_frame("lac").set_index("class")
    assert lac.loc[3, "undercovered"]
    assert lac.loc[3, "coverage"] < 0.8
    assert not res["lac"].undercovered  # marginal guarantee still holds
    mon = res.class_frame("mondrian").set_index("class")
    assert not mon["undercovered"].any()
    assert mon.loc[3, "coverage"] > 0.85
    assert res.recommended == "mondrian"
    assert res.ok
    assert isinstance(res["mondrian"].threshold, np.ndarray)


def test_summary_mentions_failures_and_fix():
    y, p = hard_class()
    res = ConformalSets(alpha=0.1, methods=["lac", "aps", "mondrian"], seed=0).fit(y, p)
    forced = ConformalSets(alpha=0.1, methods=["lac", "mondrian"], seed=0).fit(y, p)
    text = res.summary()
    assert "recommended 'mondrian'" in text
    assert "verdict: OK" in text
    only_lac = ConformalSets(alpha=0.1, methods=["lac"], seed=0).fit(y, p)
    assert not only_lac.ok
    t2 = only_lac.summary()
    assert "NOT OK" in t2 and "class 3" in t2
    assert forced.recommended == "mondrian"


# --------------------------------------------------------------------------
# size strata, slices, predict_sets
# --------------------------------------------------------------------------


def test_size_frame_consistent_with_totals():
    y, p = calibrated(seed=2)
    res = ConformalSets(alpha=0.1, seed=0).fit(y, p)
    for method in res.methods:
        sf = res.size_frame(method)
        m = res[method]
        assert sf["n"].sum() == m.n_eval
        assert sf["covered"].sum() == round(m.coverage * m.n_eval)
        if (sf["set_size"] == 0).any():
            assert sf.loc[sf["set_size"] == 0, "coverage"].iloc[0] == 0.0
        mean = (sf["set_size"] * sf["n"]).sum() / sf["n"].sum()
        assert mean == pytest.approx(m.mean_size)
        if (sf["set_size"] == 1).any():
            single = sf.loc[sf["set_size"] == 1].iloc[0]
            assert single["coverage"] == pytest.approx(m.singleton_accuracy)
        assert np.isnan(m.sscv) or 0 <= m.sscv <= 0.9


def test_slice_with_noisy_labels_is_flagged():
    y, p = calibrated(n=6000, k=4, seed=7)
    rng = np.random.default_rng(0)
    groups = np.where(rng.uniform(size=y.size) < 0.2, "noisy", "clean")
    y = y.copy()
    noisy = groups == "noisy"
    y[noisy] = rng.choice(4, size=int(noisy.sum()))  # labels unrelated to proba
    res = ConformalSets(alpha=0.1, methods=["lac", "aps"], seed=0).fit(y, p, groups=groups)
    sl = res.slice_frame("lac").set_index("slice")
    assert sl.loc["noisy", "undercovered"]
    assert sl.loc["noisy", "coverage"] < sl.loc["clean", "coverage"]
    assert "slice 'noisy'" in res.summary()


def test_predict_sets_reproduces_evaluation():
    y, p = calibrated(n=3000, seed=9)
    mask = np.zeros(y.size, dtype=bool)
    mask[:1500] = True
    res = ConformalSets(alpha=0.1, seed=0).fit(y, p, calib_mask=mask)
    for method in res.methods:
        member = res.predict_sets(p[~mask], method)
        cov = member[np.arange(1500), y[~mask]].mean()
        assert cov == pytest.approx(res[method].coverage)
        assert member.sum(axis=1).mean() == pytest.approx(res[method].mean_size)
    labels = res.predict_labels(p[:3])
    assert len(labels) == 3 and all(isinstance(s, list) for s in labels)
    with pytest.raises(KeyError):
        ConformalSets(methods=["lac"]).fit(y, p).predict_sets(p, "aps")
    with pytest.raises(ValueError):
        res.predict_sets(p[:, :3])


def test_raps_auto_k_reg_and_penalty_trims_sets():
    y, p = calibrated(n=4000, k=8, seed=4, temp=1.0)
    res = ConformalSets(alpha=0.1, methods=["aps", "raps"], raps_lambda=0.5, seed=0).fit(y, p)
    assert 1 <= res.k_reg <= 8
    assert res["raps"].mean_size <= res["aps"].mean_size
    assert res["raps"].full_rate <= res["aps"].full_rate


# --------------------------------------------------------------------------
# edge cases and I/O
# --------------------------------------------------------------------------


def test_too_small_calibration_gives_full_sets():
    y, p = calibrated(n=12, k=3, seed=0)
    res = ConformalSets(alpha=0.05, methods=["lac", "mondrian"], seed=0).fit(y, p)
    assert math.isinf(res["lac"].threshold)
    assert res["lac"].full_rate == 1.0 and res["lac"].coverage == 1.0
    assert any("cannot certify" in n for n in res.notes)
    assert any("mondrian" in n for n in res["mondrian"].notes)
    json.loads(res.to_json())  # inf thresholds serialise as null


def test_dataframe_string_labels_and_json():
    y, p = calibrated(n=1000, k=3, seed=0)
    names = np.array(["cat", "dog", "fox"])
    df = pd.DataFrame(p, columns=list(names))
    res = ConformalSets(alpha=0.1, seed=0).fit(names[y], df)
    assert res.classes == ["cat", "dog", "fox"]
    assert set(res.class_frame()["class"]) == {"cat", "dog", "fox"}
    d = json.loads(res.to_json())
    assert d["recommended"] in d["methods"]
    assert d["methods"]["mondrian"]["threshold"] and len(d["methods"]["mondrian"]["threshold"]) == 3
    mf = res.methods_frame()
    assert mf["recommended"].sum() == 1
    assert set(mf.index) == {"lac", "aps", "raps", "mondrian"}
    assert all(set(s) <= {"cat", "dog", "fox"} for s in res.predict_labels(df.to_numpy()[:5]))


def test_unnormalised_probabilities_note():
    y, p = calibrated(n=500, k=3, seed=0)
    res = ConformalSets(methods=["lac"]).fit(y, p * 2)
    assert any("do not sum to 1" in n for n in res.notes)


def test_marginal_test_uses_beta_binomial_null():
    y, p = calibrated(n=4000, k=4, seed=12)
    pvals = [
        ConformalSets(alpha=0.1, methods=["lac"], seed=s).fit(y, p)["lac"].p_value
        for s in range(40)
    ]
    # Valid method: p-values roughly uniform, few false alarms at 5%.
    assert np.mean(np.array(pvals) < 0.05) <= 0.15
    # Shifted evaluation rows (labels scrambled) are flagged.
    mask = np.zeros(y.size, dtype=bool)
    mask[:2000] = True
    y2 = y.copy()
    y2[2000:] = np.random.default_rng(0).permutation(y2[2000:])
    res = ConformalSets(alpha=0.1, methods=["lac"]).fit(y2, p, calib_mask=mask)
    assert res["lac"].undercovered and res["lac"].p_value < 1e-6


def test_input_validation():
    y, p = calibrated(n=100, k=3, seed=0)
    with pytest.raises(ValueError):
        ConformalSets(alpha=0)
    with pytest.raises(ValueError):
        ConformalSets(methods=["nope"])
    with pytest.raises(ValueError):
        ConformalSets(methods=[])
    with pytest.raises(ValueError):
        ConformalSets(calib_fraction=1.0)
    with pytest.raises(ValueError):
        ConformalSets().fit(y[:50], p)
    with pytest.raises(ValueError):
        ConformalSets().fit(y + 10, p)
    with pytest.raises(ValueError):
        ConformalSets().fit(y, p[:, 0])
    bad = p.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        ConformalSets().fit(y, bad)
    with pytest.raises(ValueError):
        ConformalSets().fit(y, p, classes=["a", "b"])
    with pytest.raises(ValueError):
        ConformalSets().fit(y, p, calib_mask=np.ones(100, dtype=bool))
    with pytest.raises(ValueError):
        ConformalSets().fit(y, p, groups=np.zeros(5))
