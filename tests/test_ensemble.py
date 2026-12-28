"""Tests for ml_xray.ensemble."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml_xray.ensemble import (
    EnsembleAudit,
    ambiguity_decomposition,
    coincident_failures,
    pairwise_oracle_diversity,
)

N = 1500


def _proba_member(y, rng, noise=1.5, shared=None):
    z = (2 * y - 1) * 1.0 + rng.normal(0, noise, y.size)
    if shared is not None:
        z = z + shared
    return 1 / (1 + np.exp(-z))


@pytest.fixture
def binary():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, N)
    members = {k: _proba_member(y, rng) for k in ("a", "b", "c")}
    return y, members, rng


# --------------------------------------------------------------- helpers


def test_pairwise_oracle_diversity_matches_hand_counts():
    a = np.array([1, 1, 1, 0, 0, 1, 0, 1], dtype=bool)
    b = np.array([1, 0, 1, 0, 1, 1, 0, 0], dtype=bool)
    # n11=3, n10=2, n01=1, n00=2
    d = pairwise_oracle_diversity(a, b)
    assert d["disagreement"] == pytest.approx(3 / 8)
    assert d["q"] == pytest.approx((3 * 2 - 1 * 2) / (3 * 2 + 1 * 2))
    assert d["double_fault"] == pytest.approx(2 / 8)
    assert d["double_fault_ratio"] == pytest.approx((2 / 8) / ((3 / 8) * (4 / 8)))
    phi = (3 * 2 - 2 * 1) / np.sqrt(5 * 3 * 4 * 4)
    assert d["correlation"] == pytest.approx(phi)


def test_pairwise_oracle_diversity_identical_and_validation():
    a = np.array([1, 0, 1, 1, 0], dtype=bool)
    d = pairwise_oracle_diversity(a, a)
    assert d["disagreement"] == 0 and d["q"] == pytest.approx(1.0)
    assert np.isnan(pairwise_oracle_diversity(np.ones(4, bool), np.ones(4, bool))["q"])
    with pytest.raises(ValueError):
        pairwise_oracle_diversity(a, a[:3])


def test_coincident_failures_independent_vs_identical():
    rng = np.random.default_rng(0)
    c = rng.random((20000, 3)) < np.array([0.7, 0.8, 0.9])
    cf = coincident_failures(c)
    assert cf["observed"].sum() == pytest.approx(1.0)
    assert cf["expected"].sum() == pytest.approx(1.0)
    assert np.allclose(cf["observed"], cf["expected"], atol=0.01)
    col = rng.random(5000) < 0.8
    same = np.column_stack([col, col, col])
    cf2 = coincident_failures(same)
    assert cf2.loc[1, "observed"] == 0 and cf2.loc[2, "observed"] == 0
    err = 1 - col.mean()
    # all-wrong share is err, independence predicts err**3: ratio 1 / err**2
    assert cf2.loc[3, "ratio"] == pytest.approx(1 / err**2)


def test_ambiguity_decomposition_is_exact():
    rng = np.random.default_rng(1)
    y = rng.normal(size=300)
    f = y[:, None] + rng.normal(0, [0.3, 0.6, 1.0], (300, 3))
    w = np.array([0.5, 0.3, 0.2])
    d = ambiguity_decomposition(y, f, w)
    ens = np.mean((f @ w - y) ** 2)
    assert d["ensemble_error"] == pytest.approx(ens)
    assert d["ensemble_error"] == pytest.approx(d["mean_member_error"] - d["ambiguity"])
    # probabilities (Brier): (n, M, k) with one-hot target
    yi = rng.integers(0, 3, 200)
    p = rng.dirichlet(np.ones(3), size=(200, 4))
    onehot = np.eye(3)[yi]
    d2 = ambiguity_decomposition(onehot, p)
    brier = np.mean(np.sum((p.mean(axis=1) - onehot) ** 2, axis=1))
    assert d2["ensemble_error"] == pytest.approx(brier)
    assert d2["ensemble_error"] == pytest.approx(d2["mean_member_error"] - d2["ambiguity"])
    with pytest.raises(ValueError):
        ambiguity_decomposition(y, f, [1, -1, 1])


# ------------------------------------------------------- classification


def test_diverse_ensemble_beats_best_member(binary):
    y, members, _ = binary
    r = EnsembleAudit(random_state=0).fit(y, members)
    assert r.task == "classification" and r.combine == "soft average"
    assert r.gain["gain"] > 0 and r.gain["gain_lo"] > 0 and r.gain["p_value"] < 0.05
    assert not any(f.kind in ("no_gain", "worse_than_best") for f in r.findings)
    assert set(r.leave_one_out["verdict"]) == {"helps"}
    ens = r.members.set_index("member").loc["<ensemble>"]
    assert ens["accuracy"] == pytest.approx(ens["score"])
    # independent members: Q and interrater kappa near zero, oracle above ensemble
    assert abs(r.diversity["mean_q"]) < 0.2
    assert abs(r.diversity["interrater_kappa"]) < 0.1
    assert r.diversity["oracle_accuracy"] > ens["accuracy"]
    assert r.decomposition["loss"] == "brier"
    assert r.decomposition["ambiguity"] > 0


def test_kohavi_wolpert_matches_disagreement_identity(binary):
    # KW variance = (M - 1) / (2M) x mean pairwise disagreement (Kuncheva & Whitaker 2003)
    y, members, rng = binary
    members = {**members, "d": _proba_member(y, rng, noise=2.5)}
    r = EnsembleAudit(n_bootstrap=100).fit(y, members)
    m = 4
    expected = (m - 1) / (2 * m) * r.diversity["mean_disagreement"]
    assert r.diversity["kohavi_wolpert_variance"] == pytest.approx(expected)


def test_identical_members_are_duplicates_and_no_gain(binary):
    y, members, _ = binary
    p = members["a"]
    r = EnsembleAudit(random_state=1).fit(y, {"a": p, "a2": p.copy(), "a3": p.copy()})
    kinds = {f.kind for f in r.findings}
    assert "no_gain" in kinds and "near_duplicate" in kinds
    assert set(r.leave_one_out["verdict"]) == {"redundant"}
    assert np.allclose(r.leave_one_out["delta"], 0)
    assert r.diversity["mean_disagreement"] == 0
    assert r.decomposition["ambiguity"] == pytest.approx(0)


def test_junk_member_is_harmful(binary):
    y, members, rng = binary
    members = {**members, "junk": rng.uniform(0, 1, y.size)}
    r = EnsembleAudit(random_state=2).fit(y, members)
    assert r.verdict("junk") == "harmful"
    f = [f for f in r.findings if f.kind == "harmful_member"]
    assert f and f[0].members == ["junk"]
    assert r.verdict("a") == "helps"


def test_worse_than_best_with_vote():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 3000)
    good = np.where(rng.random(y.size) < 0.95, y, 1 - y)
    bad1 = np.where(rng.random(y.size) < 0.55, y, 1 - y)
    bad2 = np.where(rng.random(y.size) < 0.55, y, 1 - y)
    r = EnsembleAudit(random_state=0).fit(y, {"good": good, "bad1": bad1, "bad2": bad2})
    assert r.combine == "plurality vote"
    assert r.gain["best_member"] == "good"
    assert any(f.kind == "worse_than_best" and f.severity == "error" for f in r.findings)
    assert r.findings[0].severity == "error"  # errors sorted first
    assert "log_loss" not in r.members.columns


def test_string_labels_vote_and_ties():
    y = np.array(["cat", "dog", "cat", "bird", "dog"] * 10)
    m1 = np.array(["cat", "dog", "dog", "bird", "cat"] * 10)
    m2 = np.array(["dog", "dog", "cat", "bird", "cat"] * 10)
    r = EnsembleAudit(n_bootstrap=100).fit(y, {"m1": m1, "m2": m2})
    # ties between two classes go to the lowest (sorted) class: bird < cat < dog
    # row0: cat vs dog -> cat (right); row1 dog; row2 dog vs cat -> cat (right);
    # row3 bird; row4 cat vs cat -> cat (wrong)
    ens = r.members.set_index("member").loc["<ensemble>", "accuracy"]
    assert ens == pytest.approx(4 / 5)


def test_weights_tilt_vote_and_zero_weight_is_redundant():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 1000)
    good = np.where(rng.random(y.size) < 0.9, y, 1 - y)
    other = np.where(rng.random(y.size) < 0.6, y, 1 - y)
    third = np.where(rng.random(y.size) < 0.6, y, 1 - y)
    members = {"good": good, "other": other, "third": third}
    r = EnsembleAudit(weights={"good": 1.0, "other": 0.0, "third": 0.0}, n_bootstrap=200).fit(
        y, members
    )
    ens = r.members.set_index("member").loc["<ensemble>", "accuracy"]
    assert ens == pytest.approx(np.mean(good == y))
    assert r.verdict("other") == "redundant" and r.verdict("third") == "redundant"
    # removing the only weighted member falls back to equal weights over the rest
    assert r.leave_one_out.set_index("member").loc["good", "delta"] > 0
    with pytest.raises(ValueError):
        EnsembleAudit(weights={"good": 1.0}).fit(y, members)
    with pytest.raises(ValueError):
        EnsembleAudit(weights=[1, 2]).fit(y, members)


def test_multiclass_probability_matrices_and_metrics():
    rng = np.random.default_rng(5)
    k, n = 3, 1200
    y = rng.integers(0, k, n)

    def member(noise):
        logits = np.eye(k)[y] * 1.5 + rng.normal(0, noise, (n, k))
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    members = {"x": member(1.2), "y": member(1.2), "z": member(1.2)}
    for metric in ("accuracy", "log_loss", "brier"):
        r = EnsembleAudit(metric=metric, n_bootstrap=200).fit(y, members)
        assert r.metric == metric
        assert r.gain["gain"] > 0
    assert "log_loss" in r.members.columns
    ens = r.members.set_index("member").loc["<ensemble>"]
    assert ens["score"] == pytest.approx(r.decomposition["ensemble_error"])
    with pytest.raises(ValueError, match="columns"):
        EnsembleAudit().fit(y, {"x": members["x"][:, :2], "y": members["y"]})


def test_log_loss_needs_probabilities():
    y = np.array([0, 1] * 20)
    with pytest.raises(ValueError, match="probabilities"):
        EnsembleAudit(metric="log_loss").fit(y, {"a": y, "b": 1 - y})
    with pytest.raises(ValueError, match="not a classification metric"):
        EnsembleAudit(metric="mse").fit(y, {"a": y, "b": 1 - y})


def test_shared_blind_spot_finding():
    rng = np.random.default_rng(6)
    y = rng.integers(0, 2, 4000)
    hard = rng.random(y.size) < 0.1  # rows everyone gets wrong
    members = {}
    for name in ("a", "b", "c"):
        pred = np.where(rng.random(y.size) < 0.85, y, 1 - y)
        members[name] = np.where(hard, 1 - y, pred)
    r = EnsembleAudit(n_bootstrap=100).fit(y, members)
    assert any(f.kind == "shared_blind_spot" for f in r.findings)
    assert r.diversity["mean_q"] > 0.3
    assert r.diversity["all_wrong"] >= 0.1


# ----------------------------------------------------------- regression


def test_regression_decomposition_and_dataframe_input():
    rng = np.random.default_rng(8)
    y = rng.normal(size=N)
    shared = rng.normal(0, 0.4, N)
    df = pd.DataFrame({k: y + shared + rng.normal(0, 0.5, N) for k in ("p", "q", "r")})
    r = EnsembleAudit(random_state=0).fit(y, df)
    assert r.task == "regression" and r.metric == "mse"
    d = r.decomposition
    assert d["ensemble_error"] == pytest.approx(d["mean_member_error"] - d["ambiguity"])
    assert d["own_error_term"] + d["cross_error_term"] == pytest.approx(d["ensemble_error"])
    assert d["cross_share"] > 0.3  # the shared error component survives averaging
    assert 0.2 < r.diversity["mean_residual_corr"] < 0.6
    ens = r.members.set_index("member").loc["<ensemble>"]
    assert ens["mse"] == pytest.approx(d["ensemble_error"])
    assert r.gain["gain"] > 0 and r.gain["p_value"] < 0.05
    mat = r.diversity_matrix("residual_corr")
    assert np.allclose(mat.to_numpy(), mat.to_numpy().T, equal_nan=True)


def test_regression_duplicates_mae_and_forced_task():
    rng = np.random.default_rng(9)
    y = rng.integers(0, 5, 800)  # integer target: auto would say classification
    base = y + rng.normal(0, 0.7, y.size)
    members = {"m": base, "m_copy": base + 1e-6, "other": y + rng.normal(0, 0.7, y.size)}
    r = EnsembleAudit(task="regression", metric="mae", n_bootstrap=200).fit(y, members)
    assert r.task == "regression" and r.metric == "mae"
    dup = [f for f in r.findings if f.kind == "near_duplicate"]
    assert dup and set(dup[0].members) == {"m", "m_copy"}


def test_biased_member_flagged_harmful_in_regression():
    rng = np.random.default_rng(10)
    y = rng.normal(size=2000)
    members = {k: y + rng.normal(0, 0.5, y.size) for k in ("a", "b", "c")}
    members["biased"] = y + 2.0 + rng.normal(0, 0.5, y.size)
    r = EnsembleAudit(random_state=0).fit(y, members)
    assert r.verdict("biased") == "harmful"
    assert r.members.set_index("member").loc["biased", "bias"] == pytest.approx(2.0, abs=0.1)


# --------------------------------------------------------------- output


def test_outputs_round_trip(binary, tmp_path):
    y, members, _ = binary
    r = EnsembleAudit(n_bootstrap=100).fit(y, members)
    d = json.loads(r.to_json())
    assert d["task"] == "classification" and len(d["members"]) == 4
    assert len(d["pairwise"]) == 3 and len(d["coincident"]) == 4
    md = r.to_markdown()
    assert md.startswith("## Ensemble audit") and "| <ensemble> |" in md
    s = r.summary()
    assert "Oracle accuracy" in s and "without a" in s
    q = r.diversity_matrix()
    assert list(q.index) == ["a", "b", "c"]
    with pytest.raises(KeyError):
        r.diversity_matrix("nope")
    with pytest.raises(KeyError):
        r.verdict("nope")


def test_plot_runs(binary):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    y, members, _ = binary
    axes = EnsembleAudit(n_bootstrap=100).fit(y, members).plot()
    assert len(axes) == 2


# ----------------------------------------------------------- validation


def test_input_validation():
    y = np.array([0, 1] * 20)
    with pytest.raises(ValueError, match="two members"):
        EnsembleAudit().fit(y, {"a": y})
    with pytest.raises(ValueError, match="lengths"):
        EnsembleAudit().fit(y, {"a": y[:-2], "b": y[:-2]})
    with pytest.raises(ValueError, match="one prediction per row"):
        EnsembleAudit().fit(y, {"a": y, "b": y[:-1]})
    with pytest.raises(ValueError, match="not in classes"):
        EnsembleAudit().fit(y, {"a": y, "b": y + 5})
    bad = np.full((40, 2), 0.7)
    with pytest.raises(ValueError, match="sum to 1"):
        EnsembleAudit().fit(y, {"a": bad, "b": bad})
    with pytest.raises(ValueError):
        EnsembleAudit().fit(y[:5], {"a": y[:5], "b": y[:5]})
    with pytest.raises(TypeError):
        EnsembleAudit().fit(y, "nope")
    for kwargs in (
        {"task": "x"},
        {"metric": "auc"},
        {"n_bootstrap": 10},
        {"confidence": 1.5},
        {"alpha": 0},
        {"duplicate_threshold": 1.0},
    ):
        with pytest.raises(ValueError):
            EnsembleAudit(**kwargs)
    yr = np.linspace(0, 1, 40) + 0.123
    with pytest.raises(ValueError, match="non-finite"):
        EnsembleAudit().fit(yr, {"a": np.full(40, np.nan), "b": yr})


def test_list_and_array_inputs_and_determinism(binary):
    y, members, _ = binary
    arr = np.column_stack(list(members.values()))
    r1 = EnsembleAudit(n_bootstrap=100, random_state=3).fit(y, arr)
    r2 = EnsembleAudit(n_bootstrap=100, random_state=3).fit(y, list(members.values()))
    assert r1.member_names == ["m0", "m1", "m2"]
    pd.testing.assert_frame_equal(r1.members, r2.members)
    pd.testing.assert_frame_equal(r1.leave_one_out, r2.leave_one_out)
