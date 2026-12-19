"""Tests for probability calibration diagnostics: calibrated synthetic
probabilities pass, sharpened/softened ones are caught with the right
direction, and the building blocks match closed forms / scikit-learn."""

from __future__ import annotations

import json

import numpy as np
import pytest
from sklearn.calibration import calibration_curve

from ml_xray.calibration import (
    calibration_report,
    expected_calibration_error,
    fit_temperature,
    reliability_bins,
    spiegelhalter_z,
)


def _binary(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.beta(2, 2, n)
    y = (rng.random(n) < p).astype(int)
    return y, p


def _sharpen(p, t):
    logit = np.log(p / (1 - p)) / t
    return 1 / (1 + np.exp(-logit))


def _multiclass(n=3000, k=4, seed=1):
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 1.5, (n, k))
    P = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(k, p=row) for row in P])
    return y, P


def test_calibrated_binary_passes():
    y, p = _binary()
    r = calibration_report(y, p, n_resamples=200)
    assert r.calibrated and bool(r)
    assert r.direction == "calibrated"
    assert r.metrics["ece_pvalue"] > 0.05 / 4  # per-test level in the verdict
    assert 0.9 < r.metrics["temperature"] < 1.1
    assert 0.8 < r.metrics["slope"] < 1.2


def test_overconfident_binary_detected():
    y, p = _binary()
    r = calibration_report(y, _sharpen(p, 0.5), n_resamples=200)
    assert not r.calibrated
    assert r.direction == "overconfident"
    assert r.metrics["temperature"] > 1.5
    assert r.metrics["slope"] < 0.7
    assert r.metrics["ece_pvalue"] < 0.01
    assert r.metrics["ece_tempered"] < r.metrics["ece"] / 2
    assert r.metrics["log_loss_tempered"] < r.metrics["log_loss"]
    assert r.bins["significant"].any()


def test_underconfident_binary_detected():
    y, p = _binary()
    r = calibration_report(y, _sharpen(p, 2.0), n_resamples=200)
    assert r.direction == "underconfident"
    assert r.metrics["temperature"] < 0.7
    assert r.metrics["slope"] > 1.5


def test_in_the_large_shift_detected():
    y, p = _binary()
    r = calibration_report(y, np.clip(p + 0.08, 0, 1), n_resamples=0)
    assert r.metrics["in_the_large_pvalue"] < 1e-6
    assert any("over-predicts" in i for i in r.issues)
    assert np.isnan(r.metrics["ece_pvalue"])


def test_small_sample_ece_not_flagged():
    # ECE is biased upwards at small n; consistency resampling must absorb it.
    y, p = _binary(n=120, seed=3)
    r = calibration_report(y, p, n_resamples=300)
    assert r.metrics["ece"] > 0.03  # raw ECE looks "bad" ...
    assert r.metrics["ece_pvalue"] > 0.05  # ... but is just noise
    assert r.calibrated


def test_bins_match_sklearn_calibration_curve():
    y, p = _binary(n=2000, seed=5)
    bins = reliability_bins(p, y, n_bins=10)
    obs, pred = calibration_curve(y, p, n_bins=10, strategy="uniform")
    np.testing.assert_allclose(bins["observed"], obs, atol=1e-12)
    np.testing.assert_allclose(bins["mean_predicted"], pred, atol=1e-12)
    assert bins["count"].sum() == 2000


def test_quantile_bins_equal_mass():
    y, p = _binary(n=1000, seed=6)
    bins = reliability_bins(p, y, n_bins=10, strategy="quantile")
    assert len(bins) == 10
    assert bins["count"].between(95, 105).all()
    with pytest.raises(ValueError):
        reliability_bins(p, y, strategy="kmeans")


def test_ece_closed_form():
    p = np.array([0.1, 0.1, 0.9, 0.9])
    y = np.array([0, 1, 1, 1])
    # bin (0.0667,0.133]: obs 0.5 vs 0.1; bin (0.867,0.933]: obs 1 vs 0.9
    assert expected_calibration_error(p, y) == pytest.approx(0.5 * 0.4 + 0.5 * 0.1)


def test_spiegelhalter_closed_form():
    y = np.array([1, 0, 1, 1])
    p = np.array([0.2, 0.4, 0.7, 0.9])
    num = np.sum((y - p) * (1 - 2 * p))
    den = np.sqrt(np.sum((1 - 2 * p) ** 2 * p * (1 - p)))
    z, pv = spiegelhalter_z(y, p)
    assert z == pytest.approx(num / den)
    assert 0 < pv < 1
    assert np.isnan(spiegelhalter_z([0, 1], [0.5, 0.5])[0])


def test_fit_temperature_recovers_known_t():
    y, P = _multiclass()
    sharp = P**3 / (P**3).sum(1, keepdims=True)  # = temperature 1/3
    t = fit_temperature(sharp, y)
    assert t == pytest.approx(3.0, rel=0.15)


def test_multiclass_calibrated_and_overconfident():
    y, P = _multiclass()
    ok = calibration_report(y, P, n_resamples=200)
    assert ok.task == "multiclass"
    assert ok.calibrated, ok.issues
    assert "classwise_ece" in ok.metrics
    assert set(ok.metrics["classwise_ece_per_class"]) == {"0", "1", "2", "3"}

    sharp = P**3 / (P**3).sum(1, keepdims=True)
    bad = calibration_report(y, sharp, n_resamples=200)
    assert not bad.calibrated
    assert bad.direction == "overconfident"
    assert bad.metrics["mean_confidence"] > bad.metrics["accuracy"] + 0.1


def test_string_labels_and_classes_order():
    y, p = _binary(n=500, seed=7)
    labels = np.where(y == 1, "fraud", "ok")
    r = calibration_report(labels, p, classes=["ok", "fraud"], n_resamples=0)
    assert r.metrics["event_rate"] == pytest.approx(y.mean())
    with pytest.raises(ValueError, match="only one class"):
        calibration_report(np.array(["a"] * 5), np.full(5, 0.3))
    with pytest.raises(ValueError, match="not in classes"):
        calibration_report(labels, p, classes=["ok", "spam"])


def test_input_validation_and_missing_rows():
    y, p = _binary(n=300, seed=8)
    p2 = p.copy()
    p2[:5] = np.nan
    yf = y.astype(float)
    yf[5:8] = np.nan
    r = calibration_report(yf, p2, n_resamples=0)
    assert r.n == 292 and r.params["dropped_rows"] == 8
    with pytest.raises(ValueError, match="rows"):
        calibration_report(y[:-1], p)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        calibration_report(y, p * 2)
    with pytest.raises(ValueError, match="sum to 1"):
        calibration_report(y, np.column_stack([p, p]))
    with pytest.raises(ValueError, match="binary"):
        calibration_report(np.arange(300) % 3, p)


def test_two_column_matrix_equals_1d():
    y, p = _binary(n=800, seed=9)
    a = calibration_report(y, p, n_resamples=50)
    b = calibration_report(y, np.column_stack([1 - p, p]), n_resamples=50)
    assert a.task == b.task == "binary"
    assert a.metrics["ece"] == pytest.approx(b.metrics["ece"])
    assert a.metrics["ece_pvalue"] == pytest.approx(b.metrics["ece_pvalue"])


def test_exports_are_json_safe_and_render():
    y, p = _binary(n=500, seed=10)
    r = calibration_report(y, _sharpen(p, 0.5), n_resamples=50)
    d = r.to_dict()
    json.dumps(d)  # NaN-free, numpy-free
    assert d["direction"] == "overconfident"
    assert len(d["bins"]) == len(r.to_frame())
    assert "ECE" in r.summary()
    html = r.to_html()
    assert html.startswith("<!DOCTYPE html>") and "miscalibrated" in html
    from ml_xray.report import render_report

    assert "Calibration (binary" in render_report(r.section_html())


def test_plot_reliability_diagram():
    pytest.importorskip("matplotlib")
    y, p = _binary(n=500, seed=11)
    ax = calibration_report(y, p, n_resamples=0).plot()
    assert ax.get_xlabel() == "predicted probability"
