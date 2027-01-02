import json
import math

import numpy as np
import pytest

from ml_xray.longtail import (
    LongTailAudit,
    assign_buckets,
    balanced_accuracy,
    logit_adjust,
    wilson_interval,
)

K = 30
TRAIN_COUNTS = (1000 * np.arange(1, K + 1) ** -1.5).astype(int) + 1


def _make(bias: float, n: int = 3000, seed: int = 1, signal: float = 2.5):
    """Balanced eval set; model logits carry ``bias`` x log training prior."""
    rng = np.random.default_rng(seed)
    prior = TRAIN_COUNTS / TRAIN_COUNTS.sum()
    y = rng.integers(0, K, n)
    logit = rng.normal(0, 1, (n, K)) + bias * np.log(prior)[None, :]
    logit[np.arange(n), y] += signal
    p = np.exp(logit - logit.max(1, keepdims=True))
    return y, p / p.sum(1, keepdims=True)


def _fit(y, p, **kw):
    return LongTailAudit(n_boot=200, **kw).fit(
        y, proba=p, classes=list(range(K)), train_counts=dict(enumerate(TRAIN_COUNTS))
    )


# ----------------------------------------------------------------- helpers


def test_wilson_interval_known_values():
    lo, hi = wilson_interval(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3)
    assert hi == pytest.approx(0.7634, abs=1e-3)
    assert all(math.isnan(v) for v in wilson_interval(0, 0))
    assert wilson_interval(0, 20)[0] == 0.0


def test_assign_buckets_edges():
    b = assign_buckets(np.array([0, 1, 19, 20, 100, 101]), few=20, many=100)
    assert list(b) == ["zero", "few", "few", "medium", "medium", "many"]


def test_balanced_accuracy_matches_sklearn():
    from sklearn.metrics import balanced_accuracy_score

    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 400)
    pred = np.where(rng.random(400) < 0.6, y, rng.integers(0, 5, 400))
    assert balanced_accuracy(y, pred, 7) == pytest.approx(balanced_accuracy_score(y, pred))


def test_logit_adjust_tau_zero_is_argmax():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(4), 50)
    prior = np.array([0.7, 0.1, 0.1, 0.1])
    assert np.array_equal(logit_adjust(p, prior, 0.0), p.argmax(1))
    # a strong tau pushes predictions away from the dominant prior class
    assert (logit_adjust(p, prior, 3.0) == 0).sum() < (p.argmax(1) == 0).sum()


# ----------------------------------------------------------------- audit


def test_head_biased_model_is_flagged_and_adjustment_helps():
    y, p = _make(bias=1.0)
    r = _fit(y, p)
    kinds = {f.kind for f in r.findings}
    assert {"tail_gap", "frequency_trend", "head_sink", "adjustment_helps"} <= kinds
    b = r.buckets.set_index("bucket")
    assert b.loc["few", "balanced_accuracy"] < b.loc["many", "balanced_accuracy"]
    assert r.trend_rho > 0.8
    a = r.adjustment
    # bias is exactly 1 x log prior, so the cross-fitted tau should land near 1
    assert 0.5 <= a["tau_median"] <= 1.5
    assert a["gain"] > 0.2 and a["gain_ci"][0] > 0
    assert "prior correction" in r.verdict


def test_unbiased_model_is_clean():
    y, p = _make(bias=0.0, seed=3)
    r = _fit(y, p)
    kinds = {f.kind for f in r.findings}
    assert not kinds & {"tail_gap", "head_sink", "dead_classes", "frequency_trend"}
    assert r.adjustment["tau_median"] <= 0.5
    assert r.adjustment["gain_ci"][0] <= 0.0 + 1e-12
    assert r.verdict.startswith("no significant")


def test_error_sink_null_is_calibrated():
    # unbiased models: the head-sink test should reject about alpha of the time
    rejections = 0
    for s in range(40):
        y, p = _make(bias=0.0, seed=100 + s, n=1500)
        r = LongTailAudit(n_boot=50).fit(
            y, proba=p, classes=list(range(K)), train_counts=dict(enumerate(TRAIN_COUNTS))
        )
        rejections += r.error_sink["pvalue"] < 0.05
    assert rejections <= 6


def test_per_class_table_and_prediction_ratio():
    y, p = _make(bias=1.0)
    r = _fit(y, p)
    pc = r.per_class
    assert len(pc) == K
    assert pc["support"].sum() == len(y)
    assert pc["n_predicted"].sum() == len(y)
    head = pc[pc["bucket"] == "many"]
    tail = pc[pc["bucket"] == "few"]
    assert head["prediction_ratio"].mean() > 1 > tail["prediction_ratio"].mean()
    assert ((pc["recall_ci_low"] <= pc["recall"]) & (pc["recall"] <= pc["recall_ci_high"])).all()


def test_labels_and_train_labels_input():
    rng = np.random.default_rng(0)
    train = np.array(["cat"] * 500 + ["dog"] * 200 + ["emu"] * 5)
    y = rng.choice(["cat", "dog", "emu"], 300)
    pred = np.where(y == "emu", "cat", y)  # emu is never recognised
    r = LongTailAudit(n_boot=100).fit(y, pred, train_labels=train)
    assert r.adjustment is None
    pc = r.per_class.set_index("class")
    assert pc.loc["emu", "bucket"] == "few"
    assert pc.loc["emu", "recall"] == 0.0
    kinds = {f.kind for f in r.findings}
    assert {"dead_classes", "never_predicted", "tail_gap"} <= kinds


def test_zero_shot_class_and_unseen_in_eval():
    y = np.array([0, 0, 1, 1, 2, 2] * 20)
    pred = y.copy()
    pred[y == 2] = 0
    r = LongTailAudit(n_boot=60).fit(y, pred, classes=[0, 1, 2, 3], train_counts={0: 500, 1: 50})
    pc = r.per_class.set_index("class")
    assert pc.loc[2, "bucket"] == "zero"
    assert pc.loc[3, "support"] == 0 and math.isnan(pc.loc[3, "recall"])
    assert "zero" in set(r.buckets["bucket"])


def test_to_dict_is_json_safe_and_summary():
    y, p = _make(bias=1.0, n=900)
    r = _fit(y, p)
    d = r.to_dict()
    json.dumps(d, allow_nan=False)
    assert d["n_classes"] == K
    s = r.summary()
    assert "balanced accuracy" in s and "verdict" in s


def test_deterministic_with_seed():
    y, p = _make(bias=1.0, n=900)
    a, b = _fit(y, p), _fit(y, p)
    assert a.balanced_accuracy_ci == b.balanced_accuracy_ci
    assert a.adjustment["gain_ci"] == b.adjustment["gain_ci"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"few": 0},
        {"few": 50, "many": 10},
        {"n_boot": 10},
        {"n_folds": 1},
        {"alpha": 1.5},
    ],
)
def test_bad_params(kwargs):
    with pytest.raises(ValueError):
        LongTailAudit(**kwargs)


def test_bad_inputs():
    a = LongTailAudit(n_boot=50)
    with pytest.raises(ValueError, match="exactly one"):
        a.fit([0, 1], [0, 1])
    with pytest.raises(ValueError, match="y_pred or proba"):
        a.fit([0, 1], train_counts={0: 1})
    with pytest.raises(ValueError, match="classes is required"):
        a.fit([0, 1], proba=np.eye(2), train_counts={0: 1})
    with pytest.raises(ValueError, match="not in classes"):
        a.fit([0, 5], proba=np.eye(2), classes=[0, 1], train_counts={0: 1})
    with pytest.raises(ValueError, match="lengths differ"):
        a.fit([0, 1], [0], train_counts={0: 1})
    with pytest.raises(ValueError, match="empty"):
        a.fit([], [], train_counts={0: 1})
