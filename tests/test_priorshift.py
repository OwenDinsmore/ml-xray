"""Tests for ml_xray.priorshift (label-shift diagnostics from unlabelled predictions)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml_xray.priorshift import PriorShift, adjust_proba, bbse_prior, em_prior

MEANS = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
SOURCE = np.array([0.5, 0.3, 0.2])
TARGET = np.array([0.2, 0.3, 0.5])


def _sample(n, prior, rng, shift=0.0):
    y = rng.choice(len(prior), n, p=prior)
    return y, MEANS[y] + rng.normal(size=(n, 2)) + shift


def _posterior(x, prior):
    """Exact Bayes posterior of the 3-Gaussian problem under ``prior`` (calibrated)."""
    ll = -0.5 * ((x[:, None, :] - MEANS[None]) ** 2).sum(-1) + np.log(prior)
    ll -= ll.max(axis=1, keepdims=True)
    p = np.exp(ll)
    return p / p.sum(axis=1, keepdims=True)


def _case(seed, target=SOURCE, shift=0.0, n=2000, model_prior=SOURCE):
    rng = np.random.default_rng(seed)
    y, x = _sample(n, SOURCE, rng)
    yt, xt = _sample(n, target, rng, shift)
    return y, _posterior(x, model_prior), yt, _posterior(xt, model_prior)


def test_no_shift_is_quiet_across_seeds():
    for seed in range(4):
        y, ps, _, pt = _case(seed)
        r = PriorShift(n_bootstrap=100).fit(y, ps, pt)
        assert not r.shift["detected"]
        assert not r.assumption["rejected"]
        assert not r.calibration["miscalibrated"]
        assert r.recommended == "mlls"
        assert r.ok, r.findings
        assert np.abs(r.target_prior - SOURCE).max() < 0.04


def test_label_shift_recovered_by_all_estimators_with_ci_coverage():
    y, ps, yt, pt = _case(1, target=TARGET)
    r = PriorShift(n_bootstrap=150).fit(y, ps, pt)
    assert r.shift["detected"]
    assert r.shift["tvd"] > 0.2
    assert not r.assumption["rejected"]
    true_prior = np.bincount(yt, minlength=3) / len(yt)
    for m in ("bbse", "mlls", "signature"):
        assert np.abs(r.estimate(m) - true_prior).max() < 0.04, m
    lo = r.priors["target_lo"].to_numpy()
    hi = r.priors["target_hi"].to_numpy()
    assert np.all(lo <= true_prior + 0.01) and np.all(true_prior - 0.01 <= hi)
    assert any("label shift" in f for f in r.findings)


def test_performance_estimates_match_actual_target_accuracy():
    y, ps, yt, pt = _case(2, target=TARGET)
    r = PriorShift(n_bootstrap=100).fit(y, ps, pt)
    perf = r.performance
    actual = float((pt.argmax(1) == yt).mean())
    actual_corrected = float((r.adjust(pt).argmax(1) == yt).mean())
    assert abs(perf["target_accuracy"] - actual) < 0.03
    assert abs(perf["corrected_accuracy"] - actual_corrected) < 0.03
    assert perf["correction_gain"] > 0.03
    assert perf["correction_gain_lo"] > 0
    assert perf["log_loss_change"] < 0
    assert any("prior correction expected to raise" in f for f in r.findings)
    # class 0 shrinks from 50% to 20%: its precision must fall under the new prior
    assert r.per_class.loc[0, "precision_change"] < -0.1
    # recall is invariant under label shift; check against target labels
    rec0 = float((pt.argmax(1)[yt == 0] == 0).mean())
    assert abs(r.per_class.loc[0, "recall"] - rec0) < 0.05


def test_covariate_shift_rejects_label_shift_assumption():
    reports = []
    for seed in range(3):
        y, ps, _, pt = _case(seed, shift=1.2, n=3000)
        reports.append(PriorShift(n_bootstrap=200).fit(y, ps, pt))
    rejected = [r for r in reports if r.assumption["rejected"]]
    assert len(rejected) >= 2
    for r in rejected:
        assert any("assumption rejected" in f for f in r.findings)
        # unreliable correction is not advertised
        assert not any("prior correction expected" in f for f in r.findings)


def test_miscalibrated_model_switches_to_signature():
    # model posteriors computed for a uniform prior while the source is 50/30/20
    uniform = np.full(3, 1 / 3)
    y, ps, yt, pt = _case(3, target=TARGET, model_prior=uniform)
    r = PriorShift(n_bootstrap=100).fit(y, ps, pt)
    assert r.calibration["miscalibrated"]
    assert r.recommended == "signature"
    true_prior = np.bincount(yt, minlength=3) / len(yt)
    assert np.abs(r.estimate("signature") - true_prior).max() < 0.04
    assert np.abs(r.estimate("bbse") - true_prior).max() < 0.05
    # naive EM with a miscalibrated model is biased
    assert (
        np.abs(r.estimate("mlls") - true_prior).max()
        > np.abs(r.estimate("signature") - true_prior).max()
    )
    assert any("miscalibrated" in f for f in r.findings)


def test_uninformative_model_flagged_not_identifiable():
    rng = np.random.default_rng(0)
    y = rng.choice(3, 1000, p=SOURCE)
    ps = rng.dirichlet(np.ones(3), size=1000)
    pt = rng.dirichlet(np.ones(3), size=1000)
    r = PriorShift(n_bootstrap=20).fit(y, ps, pt)
    assert not r.diagnostics["identifiable"]
    assert any("barely separate" in f for f in r.findings)


def test_em_and_bbse_helpers_exact_on_population():
    # population-level confusion: BBSE must invert exactly
    cond = np.array([[0.8, 0.1, 0.1], [0.15, 0.7, 0.2], [0.05, 0.2, 0.7]])
    joint = cond * SOURCE[None, :]
    mu = cond @ TARGET
    q, w = bbse_prior(joint, mu)
    np.testing.assert_allclose(q, TARGET, atol=1e-10)
    np.testing.assert_allclose(w, TARGET / SOURCE, atol=1e-10)
    # EM recovers the prior of data whose posteriors are exact
    rng = np.random.default_rng(5)
    _, xt = _sample(20000, TARGET, rng)
    q_em, n_iter = em_prior(_posterior(xt, SOURCE), SOURCE)
    assert n_iter < 1000
    np.testing.assert_allclose(q_em, TARGET, atol=0.02)


def test_adjust_proba_properties():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(3), size=50)
    same = adjust_proba(p, SOURCE, SOURCE)
    np.testing.assert_allclose(same, p)
    adj = adjust_proba(p, SOURCE, TARGET)
    np.testing.assert_allclose(adj.sum(axis=1), 1.0)
    assert (adj[:, 2] >= p[:, 2] - 1e-12).all()
    # exact Bayes identity: adjusting posteriors equals recomputing them at the new prior
    _, x = _sample(100, SOURCE, rng)
    np.testing.assert_allclose(
        adjust_proba(_posterior(x, SOURCE), SOURCE, TARGET), _posterior(x, TARGET), atol=1e-10
    )


def test_source_weights_reproduce_target_prior():
    y, ps, _, pt = _case(4, target=TARGET)
    r = PriorShift(n_bootstrap=0).fit(y, ps, pt)
    w = r.source_weights(y)
    weighted = np.array([w[y == j].sum() for j in range(3)]) / w.sum()
    np.testing.assert_allclose(weighted, r.target_prior, atol=1e-10)
    with pytest.raises(ValueError, match="unknown label"):
        r.source_weights([0, 1, 7])


def test_string_labels_dataframe_columns_and_json():
    y, ps, _, pt = _case(5, target=TARGET, n=800)
    names = np.array(["cat", "dog", "fox"])
    cols = ["dog", "cat", "fox"]  # column order differs from sorted order
    order = [1, 0, 2]
    ps_df = pd.DataFrame(ps[:, order], columns=cols)
    pt_df = pd.DataFrame(pt[:, order], columns=cols)
    r = PriorShift(n_bootstrap=30).fit(names[y], ps_df, pt_df)
    assert r.labels == cols
    assert r.priors.loc["fox", "target"] > r.priors.loc["fox", "source"] + 0.15
    payload = json.loads(r.to_json(allow_nan=False))
    assert payload["labels"] == cols
    assert payload["priors"][0]["label"] == "dog"
    assert "PriorShift" in r.summary()
    assert "PriorShiftReport" in repr(r)
    assert r.adjust(pt_df).shape == (800, 3)


def test_no_bootstrap_gives_nan_intervals_and_chi2_assumption_test():
    y, ps, _, pt = _case(6, n=600)
    r = PriorShift(n_bootstrap=0).fit(y, ps, pt)
    assert r.priors["target_lo"].isna().all()
    assert r.assumption["method"] == "chi-square"
    assert np.isfinite(r.assumption["p_value"])
    json.dumps(r.to_dict(), allow_nan=False)


def test_single_bin_disables_assumption_test():
    y, ps, _, pt = _case(7, target=TARGET, n=600)
    r = PriorShift(n_conf_bins=1, n_bootstrap=20).fit(y, ps, pt)
    assert np.isnan(r.assumption["p_value"])
    assert not r.assumption["rejected"]
    # with one bin per class, signature is MLE-BBSE and close to BBSE
    assert np.abs(r.estimate("signature") - r.estimate("bbse")).max() < 0.05


def test_deterministic():
    y, ps, _, pt = _case(8, target=TARGET, n=500)
    a = PriorShift(n_bootstrap=30, random_state=3).fit(y, ps, pt).to_dict()
    b = PriorShift(n_bootstrap=30, random_state=3).fit(y, ps, pt).to_dict()
    assert a == b


def test_class_missing_from_source_is_reported():
    y, ps, _, pt = _case(9, n=600)
    keep = y != 2
    r = PriorShift(n_bootstrap=0).fit(y[keep], ps[keep], pt, labels=[0, 1, 2])
    assert r.diagnostics["missing_source_classes"] == [2]
    assert any("absent from y_source" in f for f in r.findings)
    json.dumps(r.to_dict(), allow_nan=False)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"confidence": 1.0},
        {"n_bootstrap": -1},
        {"n_conf_bins": 0},
        {"alpha": 0.0},
        {"min_shift": 2.0},
        {"calibration_tol": 0.0},
        {"max_condition": 1.0},
    ],
)
def test_parameter_validation(kwargs):
    with pytest.raises(ValueError):
        PriorShift(**kwargs)


def test_input_validation():
    y, ps, _, pt = _case(0, n=100)
    est = PriorShift(n_bootstrap=0)
    with pytest.raises(ValueError, match="rows"):
        est.fit(y[:-1], ps, pt)
    with pytest.raises(ValueError, match="columns"):
        est.fit(y, ps, pt[:, :2])
    with pytest.raises(ValueError, match="negative"):
        est.fit(y, ps - 1.0, pt)
    with pytest.raises(ValueError, match="non-finite"):
        bad = ps.copy()
        bad[0, 0] = np.nan
        est.fit(y, bad, pt)
    with pytest.raises(ValueError, match="not in labels"):
        est.fit(y, ps, pt, labels=[0, 1, 5])
    with pytest.raises(ValueError, match="labels"):
        est.fit(y, ps, pt, labels=[0, 1])
    with pytest.raises(ValueError, match="2-D"):
        est.fit(y, ps[:, 0], pt)
    with pytest.raises(ValueError, match="empty"):
        est.fit(y, ps, pt[:0])
    with pytest.raises(ValueError, match="method"):
        est.fit(y, ps, pt).estimate("kmm")
