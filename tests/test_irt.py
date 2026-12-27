"""Tests for the IRT benchmark audit: parameter recovery on simulated 2PL data,
planted mislabeled / saturated items, Rasch sufficiency (no ranking flips),
aberrant (contaminated) models, held-out skill, subsets, and input handling."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from ml_xray.irt import IRTEval, bh_qvalues, fit_irt, item_rest_correlation


def simulate(M=40, J=300, seed=0, a_scale=0.3, flip=0):
    rng = np.random.default_rng(seed)
    theta = np.linspace(-2, 2, M)
    b = rng.normal(0, 1.2, J)
    a = rng.lognormal(0.2, a_scale, J)
    Y = (rng.random((M, J)) < expit(a * (theta[:, None] - b))).astype(float)
    if flip:
        Y[:, :flip] = 1 - Y[:, :flip]
    names = [f"m{i:02d}" for i in range(M)]
    return pd.DataFrame(Y, index=names, columns=[f"q{j}" for j in range(J)]), theta, b, a


def test_fit_irt_recovers_parameters():
    df, theta, b, a = simulate(M=60, J=400, seed=1)
    fit = fit_irt(df.to_numpy(), model="2pl")
    assert fit["converged"]
    assert np.corrcoef(fit["theta"], theta)[0, 1] > 0.98
    assert np.corrcoef(fit["b"], b)[0, 1] > 0.9
    assert np.corrcoef(fit["a"], a)[0, 1] > 0.4
    assert np.all(fit["theta_se"] > 0)


def test_fit_irt_converges_to_same_map_from_perturbed_start():
    rng = np.random.default_rng(3)
    Y = (rng.random((6, 8)) < 0.5).astype(float)
    mask = rng.random((6, 8)) > 0.1
    # the MAP is unique: a perturbed warm start converges back to it
    f1 = fit_irt(Y, mask, model="2pl")
    f2 = fit_irt(
        Y, mask, model="2pl", init={"theta": f1["theta"] + 0.3, "b": f1["b"], "a": f1["a"]}
    )
    np.testing.assert_allclose(f1["theta"], f2["theta"], atol=1e-3)


def test_rasch_complete_matrix_has_no_flips_and_theta_monotone_in_accuracy():
    df, *_ = simulate(M=25, J=200, seed=2)
    r = IRTEval(model="rasch", n_boot=20).fit(df)
    assert len(r.flips) == 0
    m = r.models
    acc_rank = m["accuracy"].rank(method="dense")
    th_rank = m["theta"].round(8).rank(method="dense")
    assert (acc_rank == th_rank).all()


def test_mislabeled_items_flagged_negative_discrimination():
    df, *_ = simulate(M=80, J=300, seed=4, flip=6)
    r = IRTEval(n_boot=10, holdout=0).fit(df)
    flagged = set(r.items.index[r.items["status"] == "negative_discrimination"])
    planted = {f"q{j}" for j in range(6)}
    assert len(flagged & planted) >= 4
    assert len(flagged - planted) <= 1
    assert (r.items.loc[list(flagged & planted), "discrimination"] < 0).all()
    assert any("mislabeled" in f.message for f in r.findings)


def test_saturated_items_excluded_and_reported():
    df, *_ = simulate(M=20, J=100, seed=5)
    df["easy"] = 1.0
    df["broken"] = 0.0
    r = IRTEval(n_boot=10).fit(df)
    assert r.items.at["easy", "status"] == "all_correct"
    assert r.items.at["broken", "status"] == "all_wrong"
    assert np.isnan(r.items.at["easy", "difficulty"])
    assert r.items.at["broken", "info_at_models"] == 0
    assert r.n_fitted_items <= 100
    msgs = " ".join(f.message for f in r.findings)
    assert "every model" in msgs and "broken answer keys" in msgs


def test_contaminated_model_is_aberrant():
    df, theta, b, _ = simulate(M=30, J=300, seed=6)
    hard = np.argsort(b)[-60:]
    easy = np.argsort(b)[:60]
    row = df.iloc[3].to_numpy().copy()  # a weak model
    row[hard] = 1.0  # memorised the hard items
    row[easy] = 0.0
    df.iloc[3] = row
    r = IRTEval(n_boot=10).fit(df)
    assert bool(r.models.at["m03", "aberrant"])
    assert r.models["aberrant"].sum() == 1
    assert any("contamination" in f.message for f in r.findings)


def test_bootstrap_cis_and_rank_ranges():
    df, theta, *_ = simulate(M=15, J=250, seed=7)
    r = IRTEval(n_boot=60).fit(df)
    m = r.models
    assert (m["theta_lo"] <= m["theta"] + 1e-6).all()
    assert (m["theta_hi"] >= m["theta"] - 1e-6).all()
    assert (m["accuracy_lo"] <= m["accuracy"] + 1e-9).all()
    assert (m["rank_lo"] <= m["rank_theta"]).all() and (m["rank_hi"] >= m["rank_theta"]).all()
    assert m.index[0] == "m14"
    po = r.p_order.to_numpy()
    off = ~np.eye(len(po), dtype=bool)
    np.testing.assert_allclose((po + po.T)[off], 1.0, atol=1e-9)
    assert np.isnan(m["p_above_next"].iloc[-1])


def test_identical_models_not_separated():
    df, *_ = simulate(M=10, J=150, seed=8)
    df.loc["m09_copy"] = df.loc["m09"]
    r = IRTEval(n_boot=30).fit(df)
    assert r.p_order.at["m09", "m09_copy"] == 0.0  # never strictly ahead
    assert r.models.at["m09", "theta"] == pytest.approx(r.models.at["m09_copy", "theta"], abs=1e-4)


def test_heldout_irt_beats_marginals_on_structured_data():
    df, *_ = simulate(M=40, J=200, seed=9)
    r = IRTEval(n_boot=0, holdout=0.15).fit(df)
    h = r.heldout
    assert set(h.index) == {"rasch", "2pl", "item_mean", "model_mean"}
    assert h.at["rasch", "log_loss"] < h.at["item_mean", "log_loss"]
    assert h.at["rasch", "log_loss"] < h.at["model_mean", "log_loss"]


def test_pure_noise_benchmark_flags_no_ability_signal():
    rng = np.random.default_rng(10)
    p = rng.uniform(0.2, 0.8, 200)
    Y = (rng.random((30, 200)) < p).astype(float)
    r = IRTEval(n_boot=0, holdout=0.2).fit(Y)
    assert any("little signal" in f.message for f in r.findings)


def test_subset_most_informative_beats_random():
    df, *_ = simulate(M=30, J=400, seed=11, a_scale=0.8)
    r = IRTEval(n_boot=0).fit(df)
    s = r.subset(30, n_random=40)
    assert s["k"] == 30 and len(s["items"]) == 30
    assert s["tau_selected"] >= s["tau_random_mean"]
    assert 0 < s["info_share"] <= 1
    with pytest.raises(ValueError):
        r.subset(0)


def test_effective_items_and_information_curve():
    df, *_ = simulate(M=20, J=200, seed=12)
    r = IRTEval(n_boot=0).fit(df)
    assert 1 <= r.effective_items <= r.n_fitted_items
    assert r.items["info_share"].sum() == pytest.approx(1.0)
    inf = r.information
    assert (inf["information"] > 0).all()
    np.testing.assert_allclose(inf["se"], 1 / np.sqrt(inf["information"] + 1e-12))


def test_effective_size_finding_when_few_items_do_the_ranking():
    rng = np.random.default_rng(13)
    theta = np.linspace(-1.5, 1.5, 40)
    b = rng.normal(0, 0.8, 200)
    a = np.r_[np.full(20, 5.0), np.zeros(180)]  # 20 sharp items, 180 pure noise
    Y = (rng.random((40, 200)) < expit(a * (theta[:, None] - b))).astype(float)
    r = IRTEval(n_boot=0).fit(Y)
    assert r.effective_items < 0.25 * r.n_fitted_items
    assert any("effective benchmark size" in f.message for f in r.findings)
    top = r.items["info_at_models"].sort_values(ascending=False).index[:20]
    assert (np.asarray(top) < 20).mean() >= 0.8


def test_long_input_and_missing_cells():
    df, *_ = simulate(M=12, J=80, seed=14)
    long = df.stack().rename("correct").reset_index()
    long.columns = ["model", "item", "correct"]
    long = long.sample(frac=0.85, random_state=0)  # 15% of cells missing
    r = IRTEval(n_boot=10).fit(long, model_col="model", item_col="item", correct_col="correct")
    assert r.n_models == 12
    assert r.models["n_items"].lt(80).any()
    assert r.items["n_obs"].max() <= 12


def test_input_validation():
    with pytest.raises(ValueError):
        IRTEval(model="3pl")
    with pytest.raises(ValueError):
        IRTEval(holdout=0.6)
    with pytest.raises(ValueError):
        IRTEval().fit(np.array([[0, 2], [1, 0]]))
    with pytest.raises(ValueError):
        IRTEval().fit(np.ones((3, 5)))
    long = pd.DataFrame({"m": ["a", "a"], "i": ["x", "x"], "c": [1, 0]})
    with pytest.raises(ValueError):
        IRTEval().fit(long, model_col="m", item_col="i", correct_col="c")
    with pytest.raises(KeyError):
        IRTEval().fit(long, model_col="m", item_col="nope", correct_col="c")


def test_few_models_warning_and_exports():
    df, *_ = simulate(M=4, J=60, seed=15)
    r = IRTEval(n_boot=10).fit(df)
    assert any("only 4 models" in f.message for f in r.findings)
    md = r.to_markdown()
    assert md.startswith("## IRT audit") and "### Models" in md
    d = r.to_dict()
    json.dumps(d)
    assert d["n_models"] == 4 and len(d["items"]) == 60
    assert "IRT (2pl) audit" in r.summary()


def test_item_rest_correlation_and_bh():
    df, *_ = simulate(M=50, J=100, seed=16, flip=3)
    Y = df.to_numpy()
    r, p = item_rest_correlation(Y, np.ones_like(Y, bool))
    assert (r[:3] < 0).all()
    assert np.nanmean(r[3:] > 0) > 0.95
    assert np.all((p >= 0) & (p <= 1))
    q = bh_qvalues(np.array([0.01, 0.04, np.nan, 0.03]))
    np.testing.assert_allclose(q[[0, 1, 3]], [0.03, 0.04, 0.04])
    assert np.isnan(q[2])
