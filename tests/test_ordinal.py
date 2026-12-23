import json
import math

import numpy as np
import pytest
from scipy import stats

from ml_xray.ordinal import (
    OrdinalDiagnostics,
    is_unimodal,
    ranked_probability_score,
    stuart_maxwell,
    weighted_kappa,
)

CUTS = np.array([-1.5, -0.5, 0.5, 1.5])  # 5 classes
LABELS = ["none", "mild", "moderate", "severe", "critical"]


def _data(n=4000, seed=0, sigma=0.7, model_sigma=None, shift=0.0):
    """Latent x + logistic-ish noise -> ordinal y; cumulative-probit model probs."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1.2, n)
    z = x + rng.normal(0, sigma, n)
    y = np.searchsorted(CUTS, z)
    ms = sigma if model_sigma is None else model_sigma
    F = stats.norm.cdf((CUTS[None, :] - (x[:, None] + shift)) / ms)
    F = np.hstack([np.zeros((n, 1)), F, np.ones((n, 1))])
    P = np.diff(F, axis=1)
    return x, y, P


def test_weighted_kappa_matches_known_values():
    t = np.array([0, 1, 2, 0, 1, 2])
    assert weighted_kappa(t, t, 3) == pytest.approx(1.0)
    # sklearn-documented example: cohen_kappa_score([0,1,2,0,1,2],[0,2,1,0,0,1],"quadratic")
    p = np.array([0, 2, 1, 0, 0, 1])
    cm = np.zeros((3, 3))
    for a, b in zip(t, p):
        cm[a, b] += 1
    w = np.array([[(i - j) ** 2 for j in range(3)] for i in range(3)], dtype=float)
    e = np.outer(cm.sum(1), cm.sum(0)) / 6
    expected = 1 - (w * cm).sum() / (w * e).sum()
    assert weighted_kappa(t, p, 3) == pytest.approx(expected)
    assert weighted_kappa(t, p, 3, power=1) < 1
    with pytest.raises(ValueError):
        weighted_kappa([0, 1], [0], 2)


def test_rps_definition():
    P = np.array([[1.0, 0.0, 0.0], [0.2, 0.3, 0.5]])
    r = ranked_probability_score([0, 2], P)
    assert r[0] == 0.0
    # F = [0.2, 0.5], obs = [0, 0] -> (0.04 + 0.25) / 2
    assert r[1] == pytest.approx(0.145)
    with pytest.raises(ValueError):
        ranked_probability_score([0], np.ones((1, 1)))


def test_stuart_maxwell_symmetric_table_is_null():
    cm = np.array([[10, 3, 1], [3, 12, 2], [1, 2, 9]])
    stat, p, df = stuart_maxwell(cm)
    assert stat == pytest.approx(0.0)
    assert p == pytest.approx(1.0)
    assert df == 2
    shifted = np.array([[10, 15, 1], [0, 12, 12], [0, 0, 9]])
    assert stuart_maxwell(shifted)[1] < 1e-3


def test_unimodality():
    P = np.array(
        [
            [0.1, 0.2, 0.4, 0.2, 0.1],
            [0.4, 0.1, 0.0, 0.1, 0.4],
            [0.2, 0.2, 0.2, 0.2, 0.2],
            [0.6, 0.3, 0.1, 0.0, 0.0],
        ]
    )
    assert is_unimodal(P).tolist() == [True, False, True, True]
    assert is_unimodal(np.array([[0.5, 0.5]])).all()


def test_well_specified_model_is_healthy():
    _, y, P = _data()
    r = OrdinalDiagnostics().fit(y, proba=P, y_train=_data(seed=9)[1])
    assert r.has_proba
    assert r.qwk > 0.7 and r.qwk_ci[0] > 0
    assert r.far_error_rate < r.chance_far_error_rate
    assert r.multimodal_rate == 0
    assert not r.miscalibrated_cuts()
    assert r.rps_skill > 0.3 and r.rps_diff_ci[1] < 0
    assert r.baseline_source == "training"
    # argmax of a well-specified model is a little compressed (regression to the mean)
    assert r.slope < 1
    assert not any("cumulative cut" in f for f in r.findings)
    assert not any("chance" in f for f in r.findings)


def test_overconfident_shift_flags_cuts_and_direction():
    _, y, P = _data(shift=0.6, model_sigma=0.3)
    r = OrdinalDiagnostics().fit(y, proba=P)
    assert r.miscalibrated_cuts()
    assert r.n_over > r.n_under and r.sign_p_value < 0.05
    assert any("over-predicts" in f for f in r.findings)
    assert any("cumulative cut" in f for f in r.findings)
    assert r.marginal_p_value < 0.05


def test_random_predictions_no_better_than_chance():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 5, 3000)
    pred = rng.integers(0, 5, 3000)
    r = OrdinalDiagnostics(n_boot=300).fit(y, pred)
    assert not r.has_proba and not r.cuts
    assert r.qwk_ci[0] < 0 < r.qwk_ci[1]
    assert any("not better than chance" in f for f in r.findings)
    assert any("far errors" in f for f in r.findings)
    assert not r.ok


def test_compressed_predictions_detected():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 5, 3000)
    pred = np.clip(np.round(2 + 0.4 * (y - 2) + rng.normal(0, 0.3, y.size)), 0, 4).astype(int)
    r = OrdinalDiagnostics(n_boot=300).fit(y, pred)
    assert r.slope_ci[1] < 1
    assert r.range_shape == "compressed toward the middle"
    assert any("compressed" in f for f in r.findings)
    shifts = {c.index: c.count_shift for c in r.classes}
    assert shifts[0] < 0 and shifts[4] < 0 and shifts[2] > 0


def test_nominal_bimodal_probabilities_flagged_and_median_rule_helps():
    rng = np.random.default_rng(3)
    n = 3000
    y = rng.integers(0, 5, n)
    P = np.full((n, 5), 0.02)
    P[np.arange(n), y] = 0.45
    far = (y + 2) % 5  # second spurious peak two classes away
    P[np.arange(n), far] += 0.38
    P = P / P.sum(1, keepdims=True)
    r = OrdinalDiagnostics(n_boot=200).fit(y, proba=P)
    assert r.multimodal_rate > 0.5
    assert any("two or more peaks" in f for f in r.findings)
    assert r.prediction_source == "argmax of proba"
    assert r.accuracy == pytest.approx(1.0)
    # argmax is right; median can only be worse here, so no median finding
    assert not any("median class" in f for f in r.findings)


def test_median_rule_beats_argmax_on_skewed_rows():
    rng = np.random.default_rng(4)
    n = 4000
    # mass 0.4 at class 0 and 0.6 spread over 2..4: argmax=0, median=2
    P = np.tile([0.4, 0.0, 0.2, 0.2, 0.2], (n, 1))
    y = np.array([rng.choice(5, p=row) for row in P])
    r = OrdinalDiagnostics(n_boot=100).fit(y, proba=P)
    assert r.median_mae < r.argmax_mae
    assert any("median class" in f for f in r.findings)


def test_string_labels_with_explicit_order_and_y_pred():
    _, y, P = _data(n=1500)
    names = np.array(LABELS, dtype=object)
    yt = names[y]
    yp = names[np.argmax(P, axis=1)]
    r = OrdinalDiagnostics(classes=LABELS, n_boot=100).fit(yt, yp, proba=P)
    assert r.labels == LABELS
    assert [c.label for c in r.classes] == LABELS
    assert r.prediction_source == "y_pred"
    assert sum(c.support for c in r.classes) == r.n
    # alphabetical order would be wrong, so classes= is required for proba
    with pytest.raises(ValueError):
        OrdinalDiagnostics().fit(yt[:10], proba=P[:10, :4])


def test_validation_errors():
    with pytest.raises(ValueError):
        OrdinalDiagnostics().fit([0, 1, 2])
    with pytest.raises(ValueError):
        OrdinalDiagnostics(classes=[0, 1]).fit([0, 1, 2], [0, 1, 1])
    with pytest.raises(ValueError):
        OrdinalDiagnostics().fit([0, 1], [0, 1, 1])
    with pytest.raises(ValueError):
        OrdinalDiagnostics().fit([0, 1], proba=[[0.9, 0.3], [0.5, 0.5]])
    with pytest.raises(ValueError):
        OrdinalDiagnostics().fit([0, 1], proba=[[-0.1, 1.1], [0.5, 0.5]])
    with pytest.raises(ValueError):
        OrdinalDiagnostics(classes=[0, 0, 1])
    with pytest.raises(ValueError):
        OrdinalDiagnostics(fdr=0)


def test_missing_rows_dropped():
    _, y, P = _data(n=500)
    y = y.astype(object)
    y[:5] = None
    P = P.copy()
    P[5:8] = np.nan
    r = OrdinalDiagnostics(classes=range(5), n_boot=50).fit(y, proba=P)
    assert r.n == 492 and r.n_dropped == 8


def test_distance_counts_and_far_share():
    y = np.array([0, 1, 2, 3, 4, 0, 4])
    p = np.array([0, 2, 2, 1, 4, 3, 4])
    r = OrdinalDiagnostics(n_boot=20).fit(y, p)
    assert r.distance_counts[1] == 1 and r.distance_counts[-2] == 1 and r.distance_counts[3] == 1
    assert sum(r.distance_counts.values()) == 7
    assert r.far_share_of_errors == pytest.approx(2 / 3)
    assert r.mae == pytest.approx(6 / 7)
    assert r.adjacent_accuracy == pytest.approx(5 / 7)


def test_serialisation_summary_and_html(tmp_path):
    _, y, P = _data(n=800, shift=0.4)
    r = OrdinalDiagnostics(n_boot=50).fit(y, proba=P, prior=np.ones(5))
    d = json.loads(r.to_json(str(tmp_path / "o.json")))
    assert d["n"] == 800 and len(d["cuts"]) == 4 and len(d["classes"]) == 5
    assert d["baseline_source"] == "prior"
    assert (tmp_path / "o.json").exists()
    text = r.summary()
    assert "QWK" in text and "RPS" in text and "cut" in text
    html = r.to_html(str(tmp_path / "o.html"))
    assert "Ordinal predictions" in html and "<table>" in html
    assert len(r.classes_frame()) == 5 and len(r.cuts_frame()) == 4
    hard = OrdinalDiagnostics(n_boot=10).fit(y, np.argmax(P, axis=1))
    dh = json.loads(hard.to_json())
    assert dh["rps"] is None and dh["cuts"] == []
    assert "RPS" not in hard.summary()


def test_deterministic_given_seed():
    _, y, P = _data(n=600)
    a = OrdinalDiagnostics(random_state=5, n_boot=100).fit(y, proba=P)
    b = OrdinalDiagnostics(random_state=5, n_boot=100).fit(y, proba=P)
    assert a.qwk_ci == b.qwk_ci and a.slope_ci == b.slope_ci
    assert not math.isnan(a.kendall_tau)
