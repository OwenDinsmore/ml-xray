import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, hamming_loss, roc_auc_score

from ml_xray.multilabel import MultilabelDiagnostics, MultilabelReport, wilson_interval


def _data(n=1500, L=5, seed=0, noise=0.6):
    rng = np.random.default_rng(seed)
    prev = np.linspace(0.15, 0.45, L)
    Y = (rng.random((n, L)) < prev).astype(int)
    S = 1 / (1 + np.exp(-(3 * (Y - 0.5) + rng.normal(0, noise, (n, L)))))
    return Y, S


def kinds(report):
    return {f.kind for f in report.findings}


def test_good_model_is_ok_and_matches_sklearn():
    Y, S = _data()
    r = MultilabelDiagnostics(n_bootstrap=50).fit(Y, S)
    assert isinstance(r, MultilabelReport)
    assert r.ok, r.summary()
    P = (S >= 0.5).astype(int)
    o = r.overall
    assert o["micro_f1"] == pytest.approx(f1_score(Y, P, average="micro"))
    assert o["macro_f1"] == pytest.approx(f1_score(Y, P, average="macro"))
    assert o["samples_f1"] == pytest.approx(f1_score(Y, P, average="samples", zero_division=1))
    assert o["hamming_loss"] == pytest.approx(hamming_loss(Y, P))
    for j in range(Y.shape[1]):
        assert r.labels["auc"][j] == pytest.approx(roc_auc_score(Y[:, j], S[:, j]))
    lo, hi = o["micro_f1_ci"]
    assert lo <= o["micro_f1"] <= hi
    assert not r.weak_labels


def test_chance_label_is_weak_error():
    Y, S = _data(seed=1)
    rng = np.random.default_rng(5)
    S[:, 2] = rng.random(len(S))
    r = MultilabelDiagnostics(n_bootstrap=0).fit(Y, S)
    assert r.weak_labels == ["2"]
    assert "chance_ranking" in kinds(r)
    assert not r.ok


def test_never_predicted_label():
    Y, S = _data(seed=2)
    S[:, 0] = S[:, 0] * 0.4  # below threshold everywhere but still ranks well
    r = MultilabelDiagnostics(n_bootstrap=0).fit(Y, S)
    assert "never_predicted" in kinds(r)
    row = r.labels.iloc[0]
    assert row["predicted"] == 0 and row["weak"]
    assert row["bias"] == "under"
    assert "under_predicted" in kinds(r)


def test_over_prediction_and_cardinality_bias():
    Y, S = _data(seed=3)
    r = MultilabelDiagnostics(threshold=0.15, n_bootstrap=0).fit(Y, S)
    assert (r.labels["bias"] == "over").all()
    assert "cardinality_bias" in kinds(r)
    assert r.cardinality["mean_difference"] > 0
    assert r.cardinality["p_value"] < 0.05


def test_high_threshold_flags_empty_predictions():
    Y, S = _data(seed=4)
    r = MultilabelDiagnostics(threshold=0.9, n_bootstrap=0).fit(Y, S)
    assert r.cardinality["empty_prediction_rate"] > 0.1
    assert "empty_predictions" in kinds(r)


def test_label_substitution_detected():
    rng = np.random.default_rng(7)
    n = 2000
    Y = (rng.random((n, 4)) < 0.3).astype(int)
    P = Y.copy()
    # When a row has label 0 but not 1, the model often says 1 instead of 0.
    swap = (Y[:, 0] == 1) & (Y[:, 1] == 0) & (rng.random(n) < 0.3)
    P[swap, 0] = 0
    P[swap, 1] = 1
    # Unrelated independent noise elsewhere.
    flip = rng.random((n, 4)) < 0.03
    P[:, 2:] ^= flip[:, 2:]
    r = MultilabelDiagnostics(n_bootstrap=0).fit(Y, y_pred=P, labels=["cat", "dog", "x", "y"])
    sig = r.confusions[r.confusions["significant"]]
    assert ("cat", "dog") in set(zip(sig["true_label"], sig["predicted_label"]))
    assert ("dog", "cat") not in set(zip(sig["true_label"], sig["predicted_label"]))
    assert "label_substitution" in kinds(r)
    assert not r.has_scores
    assert np.isnan(r.overall["macro_auc"])


def test_spurious_co_prediction():
    rng = np.random.default_rng(8)
    n = 1500
    Y = (rng.random((n, 3)) < 0.3).astype(int)
    P = Y ^ (rng.random((n, 3)) < 0.1)
    # Whenever label a is predicted, label b is often predicted too.
    P[:, 1] = np.maximum(P[:, 1], P[:, 0] * (rng.random(n) < 0.6))
    r = MultilabelDiagnostics(n_bootstrap=0).fit(Y, y_pred=P, labels=["a", "b", "c"])
    sig = r.co_predictions[r.co_predictions["significant"]]
    assert ("a", "b") in set(zip(sig["label_a"], sig["label_b"]))
    assert "spurious_co_prediction" in kinds(r)


def test_independent_errors_no_pair_findings():
    rng = np.random.default_rng(9)
    n = 2000
    Y = (rng.random((n, 6)) < 0.3).astype(int)
    P = Y ^ (rng.random((n, 6)) < 0.1)
    r = MultilabelDiagnostics(n_bootstrap=0).fit(Y, y_pred=P)
    assert "label_substitution" not in kinds(r)
    assert "spurious_co_prediction" not in kinds(r)


def test_rare_and_untestable_labels():
    Y, S = _data(n=400, L=4, seed=10)
    Y[:, 3] = 0
    Y[:5, 3] = 1
    Y[:, 2] = 0
    r = MultilabelDiagnostics(n_bootstrap=0).fit(Y, S)
    assert "3" in r.rare_labels
    assert "untestable_labels" in kinds(r)
    assert "rare_labels" in kinds(r)
    assert np.isnan(r.labels["auc"][2])
    assert not r.labels["weak"][2] and not r.labels["weak"][3]


def test_macro_gap():
    rng = np.random.default_rng(11)
    n = 3000
    Y = np.zeros((n, 6), dtype=int)
    Y[:, 0] = rng.random(n) < 0.8
    Y[:, 1:] = rng.random((n, 5)) < 0.05
    P = Y.copy()
    P[:, 1:] = Y[:, 1:] & (rng.random((n, 5)) < 0.2)
    r = MultilabelDiagnostics(n_bootstrap=0).fit(Y, y_pred=P)
    assert "macro_gap" in kinds(r)


def test_dataframe_input_names_and_per_label_threshold():
    Y, S = _data(L=3, seed=12)
    cols = ["sports", "politics", "tech"]
    r = MultilabelDiagnostics(threshold=[0.5, 0.6, 0.4], n_bootstrap=0).fit(
        pd.DataFrame(Y, columns=cols), pd.DataFrame(S, columns=cols)
    )
    assert r.labels["label"].tolist() == cols
    assert r.thresholds.tolist() == [0.5, 0.6, 0.4]
    assert r.labels["predicted"][1] == int((S[:, 1] >= 0.6).sum())


def test_wilson_interval():
    lo, hi = wilson_interval(50, 100)
    assert lo < 0.5 < hi
    assert lo == pytest.approx(0.4038, abs=1e-3)
    assert wilson_interval(0, 10)[0] == 0.0
    assert np.isnan(wilson_interval(0, 0)[0])


def test_outputs_serialise():
    Y, S = _data(n=300, seed=13)
    r = MultilabelDiagnostics(n_bootstrap=20).fit(Y, S)
    d = json.loads(r.to_json())
    assert d["n"] == 300 and d["ok"] == r.ok
    assert len(d["labels"]) == 5
    html = r.to_html()
    assert "Multi-label classifier" in html and "<table>" in html
    assert "Multi-label diagnostics" in r.summary()


def test_html_written(tmp_path):
    Y, S = _data(n=200, seed=14)
    r = MultilabelDiagnostics(n_bootstrap=0).fit(Y, S)
    path = tmp_path / "ml.html"
    r.to_html(str(path))
    r.to_json(str(tmp_path / "ml.json"))
    assert path.read_text().startswith("<!")


def test_bootstrap_reproducible():
    Y, S = _data(n=300, seed=15)
    a = MultilabelDiagnostics(n_bootstrap=30, random_state=1).fit(Y, S)
    b = MultilabelDiagnostics(n_bootstrap=30, random_state=1).fit(Y, S)
    assert a.overall["macro_f1_ci"] == b.overall["macro_f1_ci"]


@pytest.mark.parametrize(
    "kwargs, msg",
    [({"alpha": 0}, "alpha"), ({"min_support": 0}, "min_support"), ({"n_bootstrap": -1}, "boot")],
)
def test_bad_params(kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        MultilabelDiagnostics(**kwargs)


def test_input_validation():
    Y, S = _data(n=50, seed=16)
    d = MultilabelDiagnostics(n_bootstrap=0)
    with pytest.raises(ValueError, match="y_score and/or y_pred"):
        d.fit(Y)
    with pytest.raises(ValueError, match="shape"):
        d.fit(Y, S[:, :2])
    with pytest.raises(ValueError, match="0/1"):
        d.fit(Y * 2, S)
    with pytest.raises(ValueError, match="2-D"):
        d.fit(Y[:, 0], S[:, 0])
    bad = S.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        d.fit(Y, bad)
    with pytest.raises(ValueError, match="names"):
        d.fit(Y, S, labels=["a"])
    with pytest.raises(ValueError, match="unique"):
        d.fit(Y, S, labels=["a"] * Y.shape[1])


def test_perfect_predictions():
    Y, _ = _data(n=200, seed=17)
    r = MultilabelDiagnostics(n_bootstrap=10).fit(Y, y_pred=Y)
    assert r.overall["subset_accuracy"] == 1.0
    assert r.overall["hamming_loss"] == 0.0
    assert r.cardinality["p_value"] == 1.0
    assert r.ok
