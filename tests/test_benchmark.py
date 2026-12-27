"""Tests for ml_xray.benchmark (multi-model, multi-dataset comparison)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ml_xray.benchmark import (
    BenchmarkEval,
    bayesian_correlated_ttest,
    bayesian_signed_rank,
    corrected_ttest,
    friedman_test,
    holm,
    nemenyi_cd,
)
from ml_xray.lint.base import Severity


def _wide(n=20, effects=(0.03, 0.02, 0.0, 0.0), noise=0.01, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.6, 0.9, n)
    cols = {}
    for name, eff in zip("ABCDEFGH", effects):
        cols[name] = base + eff + rng.normal(0, noise, n)
    return pd.DataFrame(cols, index=[f"d{i}" for i in range(n)])


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def test_holm_matches_reference():
    p = np.array([0.01, 0.04, 0.03, 0.005, np.nan])
    adj = holm(p)
    # sorted: .005*4=.02, .01*3=.03, .03*2=.06, .04*1=.04 -> monotone .06
    np.testing.assert_allclose(adj[:4], [0.03, 0.06, 0.06, 0.02])
    assert np.isnan(adj[4])
    assert np.all(holm([0.9, 0.8]) <= 1.0)
    assert holm([]).size == 0


def test_friedman_matches_scipy_with_and_without_ties():
    w = _wide(n=15)
    fr = friedman_test(w.to_numpy())
    ref = stats.friedmanchisquare(*w.to_numpy().T)
    assert fr["chi2"] == pytest.approx(ref.statistic, rel=1e-10)
    assert fr["p_value"] == pytest.approx(ref.pvalue, rel=1e-8)
    tied = np.round(w.to_numpy(), 2)
    fr2 = friedman_test(tied)
    ref2 = stats.friedmanchisquare(*tied.T)
    assert fr2["chi2"] == pytest.approx(ref2.statistic, rel=1e-10)


def test_iman_davenport_formula():
    w = _wide(n=12).to_numpy()
    fr = friedman_test(w)
    n, k = w.shape
    f = (n - 1) * fr["chi2"] / (n * (k - 1) - fr["chi2"])
    assert fr["iman_davenport_F"] == pytest.approx(f)
    assert fr["iman_davenport_p"] == pytest.approx(stats.f.sf(f, k - 1, (k - 1) * (n - 1)))
    assert fr["iman_davenport_p"] <= fr["p_value"]  # less conservative here


def test_nemenyi_cd_matches_demsar_table():
    # Demšar (2006) Table 5(a): q_0.05 for k = 2..10
    q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 10: 3.164}
    for k, qa in q.items():
        n = 30
        expected = qa * np.sqrt(k * (k + 1) / (6 * n))
        assert nemenyi_cd(k, n) == pytest.approx(expected, abs=2e-3)
    # q_0.10 for k=5 is 2.459
    assert nemenyi_cd(5, 1, alpha=0.10) == pytest.approx(2.459 * np.sqrt(5), abs=2e-3)


def test_corrected_ttest_reduces_to_paired_t():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0.8, 0.02, 10), rng.normal(0.79, 0.02, 10)
    naive = corrected_ttest(a - b, 0.0)
    ref = stats.ttest_rel(a, b)
    assert naive["t"] == pytest.approx(ref.statistic)
    assert naive["p_value"] == pytest.approx(ref.pvalue)
    corr = corrected_ttest(a - b, 1 / 9)
    assert abs(corr["t"]) < abs(naive["t"])
    assert corr["p_value"] > naive["p_value"]
    assert corrected_ttest([0.1, 0.1, 0.1], 0.1)["t"] == np.inf
    assert np.isnan(corrected_ttest([0.1], 0.1)["t"])
    with pytest.raises(ValueError):
        corrected_ttest(a - b, 0.1, alternative="bogus")


def test_bayesian_correlated_ttest_consistent_with_corrected_t():
    rng = np.random.default_rng(2)
    d = rng.normal(0.01, 0.02, 30)
    b = bayesian_correlated_ttest(d, 0.1, rope=0.0)
    one_sided = corrected_ttest(d, 0.1, alternative="greater")["p_value"]
    assert b["p_left"] == pytest.approx(one_sided)
    assert b["p_left"] + b["p_rope"] + b["p_right"] == pytest.approx(1.0)
    wide = bayesian_correlated_ttest(d, 0.1, rope=1.0)
    assert wide["p_rope"] > 0.999
    const = bayesian_correlated_ttest([0.05] * 5, 0.1, rope=0.01)
    assert const["p_right"] == 1.0


def _signed_rank_reference(d, rope, n_samples, seed):
    """Loop implementation of the Benavoli et al. signed-rank posterior."""
    z = np.concatenate([[0.0], d])
    rng = np.random.default_rng(seed)
    alpha = np.concatenate([[1.0], np.ones(len(d))])
    wins = np.zeros(3)
    for _ in range(n_samples):
        w = rng.dirichlet(alpha)
        p = np.zeros(3)
        for i in range(len(z)):
            for j in range(len(z)):
                s = z[i] + z[j]
                p[0 if s < -2 * rope else 2 if s > 2 * rope else 1] += w[i] * w[j]
        wins[np.argmax(p)] += 1
    return wins / n_samples


def test_bayesian_signed_rank_matches_loop_reference():
    rng = np.random.default_rng(3)
    d = rng.normal(0.008, 0.01, 12)
    fast = bayesian_signed_rank(d, rope=0.01, n_samples=600, seed=7)
    ref = _signed_rank_reference(d, 0.01, 600, 7)
    np.testing.assert_allclose([fast["p_left"], fast["p_rope"], fast["p_right"]], ref)


def test_bayesian_signed_rank_extremes():
    big = bayesian_signed_rank(np.full(20, 0.2), rope=0.01, n_samples=2000)
    assert big["p_right"] > 0.99
    tiny = bayesian_signed_rank(np.random.default_rng(0).normal(0, 1e-4, 30), rope=0.01)
    assert tiny["p_rope"] > 0.99
    neg = bayesian_signed_rank(np.full(20, -0.2), rope=0.01, n_samples=2000)
    assert neg["p_left"] > 0.99
    assert np.isnan(bayesian_signed_rank([], 0.01)["p_rope"])


# --------------------------------------------------------------------------- #
# evaluator
# --------------------------------------------------------------------------- #
def test_ranks_order_and_cliques():
    r = BenchmarkEval().fit(_wide())
    assert r.models.index.tolist()[:2] == ["A", "B"]
    assert r.significant
    assert r.models["mean_rank"].sum() == pytest.approx(4 * 5 / 2)
    assert r.models["n_best"].sum() == pytest.approx(r.n_datasets)
    assert ["A", "B"] in r.cliques and ["C", "D"] in r.cliques
    assert bool(r.models.at["A", "in_top_group"]) and not r.models.at["C", "in_top_group"]
    msgs = " ".join(f.message for f in r.findings)
    assert "not significantly better than B" in msgs


def test_nemenyi_p_agrees_with_cd():
    r = BenchmarkEval().fit(_wide(n=25, effects=(0.03, 0.02, 0.01, 0.0, 0.0)))
    for row in r.pairs.itertuples():
        assert (row.nemenyi_p < 0.05) == row.nemenyi_significant
        assert (abs(row.rank_diff) >= r.cd) == row.nemenyi_significant


def test_pairwise_wilcoxon_and_counts_match_scipy():
    w = _wide(n=18)
    r = BenchmarkEval().fit(w)
    row = r.pairs[(r.pairs.model_a == "A") & (r.pairs.model_b == "C")].iloc[0]
    d = (w["A"] - w["C"]).to_numpy()
    ref = stats.wilcoxon(d, zero_method="zsplit")
    assert row.wilcoxon_p == pytest.approx(ref.pvalue)
    assert row.wins == int((d > 0).sum()) and row.losses == int((d < 0).sum())
    assert row.sign_p == pytest.approx(stats.binomtest(row.wins, row.wins + row.losses).pvalue)
    np.testing.assert_allclose(r.pairs["wilcoxon_p_holm"], holm(r.pairs["wilcoxon_p"]))
    assert (r.pairs["rank_diff"] >= 0).all()  # model_a is the better-ranked one


def test_lower_is_better_flips_direction():
    w = _wide()
    loss = 1 - w
    r = BenchmarkEval(higher_is_better=False).fit(loss)
    r2 = BenchmarkEval().fit(w)
    assert r.models.index.tolist() == r2.models.index.tolist()
    pd.testing.assert_series_equal(r.models["mean_rank"], r2.models["mean_rank"])
    ab = r.pairs.iloc[0]
    assert ab.mean_diff > 0  # positive = model_a better, in either orientation


def test_tie_tolerance_and_tie_ranks():
    w = pd.DataFrame({"A": [0.9, 0.8, 0.7, 0.6], "B": [0.9, 0.8, 0.7, 0.61]})
    r = BenchmarkEval(tie_tol=0.005).fit(w)
    row = r.pairs.iloc[0]
    assert row.model_a == "B"
    assert (row.wins, row.ties, row.losses) == (1, 3, 0)
    assert r.ranks.loc[0].tolist() == [1.5, 1.5]
    assert any(f.severity == Severity.WARN and "Wilcoxon" in f.message for f in r.findings)


def test_control_holm():
    r = BenchmarkEval(control="C").fit(_wide())
    c = r.control.set_index("model")
    assert set(c.index) == {"A", "B", "D"}
    assert c.at["A", "significant"] and c.at["A", "direction"] == "better"
    assert not c.at["D", "significant"]
    np.testing.assert_allclose(c["p_holm"], holm(c["p_value"]))
    with pytest.raises(ValueError, match="control"):
        BenchmarkEval(control="Z").fit(_wide())


def test_no_difference_finding():
    r = BenchmarkEval().fit(_wide(n=20, effects=(0, 0, 0, 0)))
    assert not r.significant
    assert any("no detectable difference" in f.message for f in r.findings)


def test_practical_equivalence_and_hollow_significance():
    # tiny but perfectly consistent advantage: significant yet inside the rope
    rng = np.random.default_rng(5)
    base = rng.uniform(0.6, 0.9, 30)
    w = pd.DataFrame({"A": base + 0.002 + rng.normal(0, 1e-4, 30), "B": base})
    r = BenchmarkEval(rope=0.01).fit(w)
    row = r.pairs.iloc[0]
    assert row.wilcoxon_p_holm < 0.05
    assert row.p_rope > 0.95
    msgs = " ".join(f.message for f in r.findings)
    assert "practically equivalent" in msgs and "most likely inside" in msgs


def test_long_input_and_missing_blocks():
    w = _wide(n=10)
    long = w.reset_index(names="dataset").melt("dataset", var_name="model", value_name="score")
    long = long[~((long.dataset == "d3") & (long.model == "B"))]
    r = BenchmarkEval().fit(long)
    assert r.dropped_datasets == ["d3"]
    assert r.n_datasets == 9
    assert any("dropped 1 dataset" in f.message for f in r.findings)
    with pytest.raises(ValueError, match="duplicate"):
        BenchmarkEval().fit(pd.concat([long, long]))


def test_dict_and_array_input():
    r = BenchmarkEval().fit({"x": [0.1, 0.2, 0.3], "y": [0.2, 0.3, 0.4]})
    assert r.models.index[0] == "y"
    r2 = BenchmarkEval().fit(np.array([[0.1, 0.2], [0.3, 0.5], [0.2, 0.1]]))
    assert r2.n_models == 2


def _cv_long(n_ds=6, k=10, repeats=2, gap=0.004, seed=0):
    """Fold scores with a strong shared-fold component (overlapping training sets)."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_ds):
        lvl = rng.uniform(0.7, 0.9)
        for rep in range(repeats):
            shared = rng.normal(0, 0.02)  # same-repeat correlation the naive test ignores
            for f in range(k):
                fold_eff = rng.normal(0, 0.02)
                for m, eff in (("A", gap), ("B", 0.0)):
                    s = lvl + eff + fold_eff + 0.5 * shared * (m == "A") + rng.normal(0, 0.003)
                    rows.append((f"ds{d}", rep, f, m, s))
    return pd.DataFrame(rows, columns=["dataset", "repeat", "fold", "model", "score"])


def test_fold_level_corrected_tests():
    long = _cv_long()
    r = BenchmarkEval(rope=0.001).fit(long, fold=["repeat", "fold"])
    assert r.test_train_ratio == pytest.approx(1 / 9)
    assert len(r.folds) == 6 and (r.folds.n_folds == 20).all()
    assert (r.folds["p_corrected"] >= r.folds["p_naive"]).all()
    # cross-check one row against scipy's paired t-test and the corrected formula
    ds0 = long[long.dataset == "ds0"].pivot_table(
        index=["repeat", "fold"], columns="model", values="score"
    )
    d = (ds0["A"] - ds0["B"]).to_numpy()
    row = r.folds[r.folds.dataset == "ds0"].iloc[0]
    assert row.p_naive == pytest.approx(stats.ttest_rel(ds0["A"], ds0["B"]).pvalue)
    t_corr = d.mean() / np.sqrt((1 / d.size + 1 / 9) * d.var(ddof=1))
    assert row.t_corrected == pytest.approx(t_corr)
    assert row.p_a_better + row.p_rope + row.p_b_better == pytest.approx(1.0)
    # dataset-level scores are the fold means
    assert r.scores.loc["ds0", "A"] == pytest.approx(ds0["A"].mean())
    assert any("Nadeau-Bengio" in f.message for f in r.findings)


def test_fold_ratio_explicit_and_errors():
    long = _cv_long(n_ds=3, k=5, repeats=1)
    r = BenchmarkEval().fit(long, fold="fold", test_train_ratio=0.5)
    assert r.test_train_ratio == 0.5
    r2 = BenchmarkEval().fit(long, fold="fold")
    assert r2.test_train_ratio == pytest.approx(0.25)
    with pytest.raises(ValueError, match="fold column"):
        BenchmarkEval().fit(long, fold="nope")
    with pytest.raises(ValueError, match="long data"):
        BenchmarkEval().fit(_wide(), fold="fold")
    uneven = long[~((long.dataset == "ds0") & (long.fold == 4))]
    with pytest.raises(ValueError, match="different fold counts"):
        BenchmarkEval().fit(uneven, fold="fold")


def test_validation_errors():
    with pytest.raises(ValueError):
        BenchmarkEval(alpha=1.5)
    with pytest.raises(ValueError):
        BenchmarkEval(rope=-1)
    with pytest.raises(ValueError):
        BenchmarkEval(n_samples=10)
    with pytest.raises(ValueError, match="2 models"):
        BenchmarkEval().fit(pd.DataFrame({"A": [1.0, 2.0]}))
    with pytest.raises(ValueError, match="2 datasets"):
        BenchmarkEval().fit(pd.DataFrame({"A": [1.0], "B": [2.0]}))


def test_reproducible_and_exports():
    w = _wide()
    a = BenchmarkEval(seed=3).fit(w)
    b = BenchmarkEval(seed=3).fit(w)
    pd.testing.assert_frame_equal(a.pairs, b.pairs)
    d = a.to_dict()
    json.dumps(d)
    assert d["models"][0]["model"] == "A"
    md = a.to_markdown()
    assert "## Benchmark comparison" in md and "| A | B |" in md
    assert "Nemenyi CD" in a.summary()


def test_plot_cd():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    r = BenchmarkEval().fit(_wide(n=20, effects=(0.03, 0.02, 0.0, 0.0, -0.01)))
    ax = r.plot_cd()
    assert ax is not None
    import matplotlib.pyplot as plt

    plt.close("all")


def test_scales_to_many_models_and_datasets():
    import time

    rng = np.random.default_rng(0)
    w = pd.DataFrame(rng.normal(size=(150, 12)) + np.linspace(0, 1, 12))
    t0 = time.time()
    r = BenchmarkEval(n_samples=5000).fit(w)
    assert time.time() - t0 < 30
    assert len(r.pairs) == 66
