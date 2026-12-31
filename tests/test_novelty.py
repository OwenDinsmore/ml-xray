import json

import numpy as np
import pandas as pd
import pytest

from ml_xray.novelty import NoveltyAudit, NoveltyReport, _bh, _mix

FAST = dict(n_boot=200, n_perm=199)


def _world(seed=0, n_train=1500, d=4):
    rng = np.random.default_rng(seed)
    Xtr = rng.normal(size=(n_train, d))
    w = rng.normal(size=d)
    ytr = (Xtr @ w + rng.normal(size=n_train) > 0).astype(int)
    return rng, Xtr, w, ytr


def _checks(report):
    return {f["check"] for f in report.findings}


def test_near_duplicates_inflate_score_and_target_mix_corrects_it():
    rng, Xtr, w, ytr = _world(1)
    dup = rng.choice(len(Xtr), 300, replace=False)
    Xf = rng.normal(size=(700, 4))
    yf = (Xf @ w + rng.normal(size=700) > 0).astype(int)
    X = np.vstack([Xtr[dup], Xf])
    y = np.r_[ytr[dup], yf]
    # memorised on duplicates, 75% elsewhere independent of distance
    pred = np.r_[ytr[dup], np.where(rng.random(700) < 0.75, yf, 1 - yf)]
    Xt = rng.normal(size=(800, 4))
    r = NoveltyAudit(**FAST).fit(Xtr, X, y, pred, X_target=Xt)
    assert isinstance(r, NoveltyReport)
    assert r.metric == "accuracy"
    assert r.exact_dup_share == pytest.approx(0.3)
    assert r.near_dup_share == pytest.approx(0.3)
    assert r.inflation > 0.05
    assert r.inflation_ci[0] > 0
    assert "near_dup_inflation" in _checks(r)
    assert "target_dup_shift" in _checks(r)
    assert "distance_trend" not in _checks(r)
    assert not r.ok
    true_clean = (pred[300:] == y[300:]).mean()
    assert r.clean_score == pytest.approx(true_clean)
    # target has no duplicates, so the reweighted score drops to the clean level
    lo, hi = r.target_score_ci
    assert lo <= true_clean <= hi
    assert r.target_score < r.score
    bins = r.bins_frame()
    assert bins["stratum"].iloc[0] == "near_dup"
    assert bins["n"].sum() == len(y)
    assert bins["target_share"].sum() == pytest.approx(1.0)
    assert bins["target_share"].iloc[0] == 0


def test_errors_growing_with_distance_are_flagged():
    rng, Xtr, w, ytr = _world(2)
    X = rng.normal(size=(1200, 4)) * rng.choice([0.5, 1.0, 2.5], size=(1200, 1))
    y = (X @ w > 0).astype(int)
    radius = np.linalg.norm(X, axis=1)
    p_err = np.clip(0.03 + 0.08 * radius, 0, 0.6)
    pred = np.where(rng.random(1200) < p_err, 1 - y, y)
    r = NoveltyAudit(**FAST).fit(Xtr, X, y, pred)
    assert r.trend_rho > 0
    assert r.trend_p < 0.01
    assert r.gap_far_minus_near < 0
    assert r.gap_ci[1] < 0
    assert "distance_trend" in _checks(r)
    assert "out_of_support_gap" in _checks(r)
    assert r.oos_score < r.in_support_score
    scores = r.bins_frame()["score"].to_numpy()[1:]
    assert scores[0] > scores[-1]


def test_regression_abs_error_trend_and_squared_error():
    rng, Xtr, w, _ = _world(3)
    X = rng.normal(size=(900, 4)) * 1.5
    y = X @ w
    noise = rng.normal(size=900) * (0.1 + 0.5 * np.linalg.norm(X, axis=1))
    pred = y + noise
    r = NoveltyAudit(**FAST).fit(Xtr, X, y, pred)
    assert r.metric == "abs_error"
    assert not r.higher_is_better
    assert r.gap_far_minus_near > 0  # loss rises with distance
    assert "distance_trend" in _checks(r)
    r2 = NoveltyAudit(metric="squared_error", **FAST).fit(Xtr, X, y, pred)
    assert r2.score == pytest.approx(np.mean(noise**2))


def test_false_alarm_rate_when_errors_ignore_distance():
    hits = 0
    seeds = range(30)
    for s in seeds:
        rng, Xtr, w, _ = _world(100 + s, n_train=400)
        X = rng.normal(size=(300, 4)) * 1.3
        y = (X @ w > 0).astype(int)
        pred = np.where(rng.random(300) < 0.8, y, 1 - y)
        Xt = rng.normal(size=(300, 4)) * 1.3
        r = NoveltyAudit(n_boot=50, n_perm=199, random_state=s).fit(Xtr, X, y, pred, X_target=Xt)
        hits += any(f["severity"] == "warning" for f in r.findings)
    assert hits / len(seeds) <= 0.15


def test_lookup_baseline():
    rng, Xtr, w, ytr = _world(4)
    dup = rng.choice(len(Xtr), 200, replace=False)
    Xf = rng.normal(size=(400, 4))
    yf = (Xf @ w + rng.normal(size=400) > 0).astype(int)
    X = np.vstack([Xtr[dup], Xf])
    y = np.r_[ytr[dup], yf]
    first = NoveltyAudit(**FAST).fit(Xtr, X, y, y)
    nn_pred = ytr[first.to_frame()["nearest_train_index"].to_numpy()]
    r = NoveltyAudit(**FAST).fit(Xtr, X, y, nn_pred, y_train=ytr)
    assert r.lookup_diff == pytest.approx(0.0)
    assert "no_better_than_lookup" in _checks(r)
    bins = r.bins_frame()
    assert bins.loc[0, "lookup_score"] == pytest.approx(1.0)
    # a linear model beats the 1-NN lookup on novel rows
    good = np.r_[ytr[dup], (Xf @ w > 0).astype(int)]
    r2 = NoveltyAudit(**FAST).fit(Xtr, X, y, good, y_train=ytr)
    assert r2.lookup_diff > 0
    assert "no_better_than_lookup" not in _checks(r2)
    assert "lookup_score" in r2.to_frame().columns


def test_probabilities_log_loss_brier_and_classes():
    rng, Xtr, w, ytr = _world(5)
    X = rng.normal(size=(300, 4))
    y = (X @ w > 0).astype(int)
    p = np.clip(1 / (1 + np.exp(-(X @ w))), 0.01, 0.99)
    r = NoveltyAudit(**FAST).fit(Xtr, X, y, y_proba=p)
    assert r.metric == "log_loss"
    expect = -np.mean(np.where(y == 1, np.log(p), np.log(1 - p)))
    assert r.score == pytest.approx(expect)
    P = np.column_stack([1 - p, p])
    rb = NoveltyAudit(metric="brier", **FAST).fit(Xtr, X, y, y_proba=P)
    assert rb.score == pytest.approx(np.mean(2 * (p - y) ** 2))
    labels = np.where(y == 1, "yes", "no")
    rc = NoveltyAudit(**FAST).fit(Xtr, X, labels, y_proba=P, classes=["no", "yes"])
    assert rc.score == pytest.approx(expect)
    with pytest.raises(ValueError, match="not among"):
        NoveltyAudit(**FAST).fit(Xtr, X, labels, y_proba=P, classes=["no", "maybe"])


def test_custom_loss():
    rng, Xtr, _, _ = _world(6)
    X = rng.normal(size=(200, 4))
    loss = rng.random(200)
    r = NoveltyAudit(**FAST).fit(Xtr, X, np.zeros(200), loss=loss)
    assert r.metric == "custom"
    assert r.score == pytest.approx(loss.mean())


def test_dataframe_with_categoricals_and_missing_values():
    rng = np.random.default_rng(7)
    tr = pd.DataFrame(
        {
            "a": rng.normal(size=500),
            "b": rng.normal(size=500) * 10,
            "c": rng.choice(["x", "y", "z"], size=500),
        }
    )
    ev = tr.sample(100, random_state=0).reset_index(drop=True)
    new = pd.DataFrame(
        {"a": rng.normal(size=100), "b": rng.normal(size=100) * 10, "c": ["w"] * 100}
    )
    new.loc[::10, "a"] = np.nan
    ev = pd.concat([ev, new], ignore_index=True)
    y = np.ones(200, dtype=int)
    r = NoveltyAudit(**FAST).fit(tr, ev, y, y)
    assert r.exact_dup_share == pytest.approx(0.5)
    rows = r.to_frame()
    # an unseen category level adds distance
    assert rows["distance"].iloc[100:].min() > 0
    with pytest.raises(ValueError, match="columns missing"):
        NoveltyAudit(**FAST).fit(tr, ev.drop(columns="c"), y, y)
    with pytest.raises(TypeError):
        NoveltyAudit(**FAST).fit(tr, ev.to_numpy(), y, y)


def test_training_duplicates_do_not_break_reference_scale():
    rng = np.random.default_rng(8)
    base = rng.normal(size=(300, 3))
    Xtr = np.vstack([base, base[:150]])  # half the rows appear twice
    X = rng.normal(size=(200, 3))
    y = np.zeros(200, dtype=int)
    r = NoveltyAudit(**FAST).fit(Xtr, X, y, y)
    assert r.distance_scale > 0
    assert r.near_dup_share < 0.05


def test_all_rows_duplicated_and_cosine_distance():
    rng, Xtr, _, ytr = _world(9)
    idx = rng.choice(len(Xtr), 100, replace=False)
    r = NoveltyAudit(**FAST).fit(Xtr, Xtr[idx], ytr[idx], ytr[idx], X_target=Xtr[:50])
    assert r.near_dup_share == 1.0
    assert np.isnan(r.clean_score)
    assert len(r.bins_frame()) == 1
    assert r.target_score == pytest.approx(1.0)
    rc = NoveltyAudit(distance="cosine", **FAST).fit(
        Xtr, rng.normal(size=(100, 4)), np.zeros(100), np.zeros(100)
    )
    assert np.isfinite(rc.distance_scale)


def test_validation_errors():
    rng, Xtr, _, _ = _world(10)
    X = rng.normal(size=(50, 4))
    y = np.zeros(50)
    with pytest.raises(ValueError):
        NoveltyAudit(metric="auc")
    with pytest.raises(ValueError):
        NoveltyAudit(distance="manhattan")
    with pytest.raises(ValueError):
        NoveltyAudit(n_bins=1)
    with pytest.raises(ValueError):
        NoveltyAudit(support_quantile=1.2)
    with pytest.raises(ValueError, match="needs y_proba"):
        NoveltyAudit(metric="log_loss").fit(Xtr, X, y, y)
    with pytest.raises(ValueError, match="pass y_pred"):
        NoveltyAudit().fit(Xtr, X, y)
    with pytest.raises(ValueError, match="at least"):
        NoveltyAudit().fit(Xtr, X[:5], y[:5], y[:5])
    with pytest.raises(ValueError, match="one entry per"):
        NoveltyAudit().fit(Xtr, X, y, y[:10])
    with pytest.raises(ValueError, match="feature count"):
        NoveltyAudit().fit(Xtr, X[:, :2], y, y)
    with pytest.raises(ValueError, match="y_train length"):
        NoveltyAudit().fit(Xtr, X, y, y, y_train=np.zeros(3))


def test_serialisation_summary_html_and_determinism():
    rng, Xtr, w, ytr = _world(11)
    X = np.vstack([Xtr[:50], rng.normal(size=(150, 4))])
    y = (X @ w > 0).astype(int)
    a = NoveltyAudit(**FAST).fit(Xtr, X, y, y, y_train=ytr, X_target=X[60:])
    b = NoveltyAudit(**FAST).fit(Xtr, X, y, y, y_train=ytr, X_target=X[60:])
    assert a.to_json() == b.to_json()
    d = json.loads(a.to_json())
    assert d["n_eval"] == 200 and isinstance(d["bins"], list) and "ok" in d
    s = a.summary()
    assert "NoveltyAudit" in s and "lookup" in s and "target" in s
    html = a.to_html()
    assert html.startswith("<section") and "<table" in html


def test_helpers():
    q = _bh([0.01, 0.04, np.nan, 0.03])
    assert np.isnan(q[2])
    assert q[0] == pytest.approx(0.03)
    assert q[1] == pytest.approx(0.04)
    assert _mix(np.array([0.0, 1.0]), np.array([np.nan, 0.5])) == 0.5
    assert np.isnan(_mix(np.array([0.5, 0.5]), np.array([np.nan, 0.5])))
