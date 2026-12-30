import json

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from ml_xray.verification import (
    VerificationEval,
    _ClusterSampler,
    _curve,
    _split,
    cllr,
    det_curve,
    equal_error_rate,
    fnmr_at_fmr,
    min_cllr,
)


def _gauss(n_gen=2000, n_imp=20000, d=2.0, seed=0):
    rng = np.random.default_rng(seed)
    s = np.r_[rng.normal(d, 1, n_gen), rng.normal(0, 1, n_imp)]
    y = np.r_[np.ones(n_gen, bool), np.zeros(n_imp, bool)]
    return s, y


def _subjects(n_subj=300, gen=10, imp=50, d=2.5, sd_subj=0.0, sd_imp=0.0, seed=0):
    rng = np.random.default_rng(seed)
    subj = np.repeat(np.arange(n_subj), gen + imp)
    y = np.tile(np.r_[np.ones(gen), np.zeros(imp)], n_subj).astype(bool)
    eff = rng.normal(0, sd_subj, n_subj)[subj]
    eff_imp = rng.normal(0, sd_imp, n_subj)[subj]
    s = np.where(y, d + eff, eff_imp) + rng.normal(size=y.size)
    return s, y, subj


def _ev(**kw):
    kw.setdefault("n_bootstrap", 60)
    kw.setdefault("random_state", 0)
    return VerificationEval(**kw)


def test_eer_and_fnmr_match_gaussian_theory():
    s, y = _gauss(n_gen=50000, n_imp=50000, d=2.0, seed=1)
    assert equal_error_rate(s, y) == pytest.approx(norm.cdf(-1.0), abs=0.004)
    fn, t = fnmr_at_fmr(s, y, 0.01)
    assert fn == pytest.approx(norm.cdf(norm.ppf(0.99) - 2.0), abs=0.01)
    assert t == pytest.approx(norm.ppf(0.99), abs=0.05)


def test_threshold_never_exceeds_target_fmr_with_ties():
    rng = np.random.default_rng(2)
    s = rng.integers(0, 20, 3000).astype(float)  # heavy ties
    y = rng.random(3000) < 0.3
    s[y] += 3
    for f in (0.001, 0.01, 0.05, 0.2):
        fn, t = fnmr_at_fmr(s, y, f)
        imp = s[~y]
        assert np.mean(imp >= t) <= f + 1e-12
        # one step lower would exceed the target (threshold is the lowest admissible)
        lower = imp[imp < t].max() if np.any(imp < t) else None
        if lower is not None:
            assert np.mean(imp >= lower) > f


def test_eer_small_exact_example():
    # gen 3,4 ; imp 1,2 -> perfectly separable
    assert equal_error_rate([3, 4, 1, 2], [1, 1, 0, 0]) == pytest.approx(0.0)
    # identical distributions -> EER 0.5
    assert equal_error_rate([1, 2, 1, 2], [1, 1, 0, 0]) == pytest.approx(0.5)


def test_auc_matches_sklearn_and_dcf_bruteforce():
    rng = np.random.default_rng(3)
    s = np.round(rng.normal(size=4000), 1)
    y = rng.random(4000) < 0.25
    s[y] += 1
    rep = _ev(n_bootstrap=10, operating_fmr=0.01).fit(s, y)
    assert rep.metric("auc") == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    gen, imp = _split(s, y)
    _, fmr, fnmr = _curve(gen, imp)
    best = np.inf
    for t in np.r_[np.unique(s), np.inf]:
        fm = np.mean(imp >= t)
        fn = np.mean(gen < t)
        best = min(best, 0.01 * fn + 0.99 * fm)
    assert rep.metric("min_dcf") == pytest.approx(best / 0.01, rel=1e-12)
    det = det_curve(s, y)
    assert det["fmr"].is_monotonic_decreasing and det["fnmr"].is_monotonic_increasing


def test_cllr_bounds_and_min_cllr():
    y = np.r_[np.ones(500, bool), np.zeros(500, bool)]
    assert cllr(np.zeros(1000), y) == pytest.approx(1.0)
    assert min_cllr(np.r_[np.ones(500), np.zeros(500)], y) == pytest.approx(0.0)
    rng = np.random.default_rng(4)
    assert 0.95 < min_cllr(rng.normal(size=1000), y) <= 1.0 + 1e-12
    # min_cllr is invariant to monotone transforms
    s, yy = _gauss(n_gen=3000, n_imp=3000, d=1.5, seed=5)
    assert min_cllr(s, yy) == pytest.approx(min_cllr(np.exp(s), yy), abs=1e-12)


def test_calibrated_llr_passes_and_scaled_llr_flagged():
    s, y = _gauss(n_gen=4000, n_imp=4000, d=2.0, seed=6)
    llr = 2.0 * s - 2.0  # exact LLR for N(2,1) vs N(0,1)
    rep = _ev(n_bootstrap=40).fit(llr, y, llr=True)
    loss = rep.metric("cllr_calibration_loss")
    assert 0 <= loss < 0.03
    assert "llr_miscalibrated" not in rep.codes()
    assert rep.metric("act_dcf") >= rep.metric("min_dcf") - 1e-12
    bad = _ev(n_bootstrap=40).fit(4.0 * llr + 3.0, y, llr=True)
    assert "llr_miscalibrated" in bad.codes()
    assert bad.metric("min_cllr") == pytest.approx(rep.metric("min_cllr"), abs=1e-12)


def test_llr_worse_than_prior():
    s, y = _gauss(n_gen=1000, n_imp=1000, d=1.0, seed=7)
    rep = _ev(n_bootstrap=20).fit(-10 * (2 * s - 1), y, llr=True)
    assert "llr_worse_than_prior" in rep.codes()


def test_inverted_and_no_skill():
    s, y = _gauss(n_gen=500, n_imp=2000, d=1.5, seed=8)
    assert "inverted_scores" in _ev().fit(-s, y).codes()
    rng = np.random.default_rng(9)
    rep = _ev().fit(rng.normal(size=y.size), y)
    assert "no_skill" in rep.codes() or "inverted_scores" in rep.codes()
    assert not rep.ok
    assert _ev().fit(s, y).ok


def test_rule_of_30():
    s, y = _gauss(n_gen=500, n_imp=5000, d=3, seed=10)
    rep = _ev(fmr_targets=(1e-2, 1e-3), operating_fmr=1e-2).fit(s, y)
    m = rep.metrics.set_index("metric")
    assert bool(m.loc["fnmr@fmr=0.01", "supported"])  # 50 expected
    assert not bool(m.loc["fnmr@fmr=0.001", "supported"])  # 5 expected
    assert "unsupported_operating_point" in rep.codes()
    assert "unsupported_threshold" not in rep.codes()
    rep2 = _ev(fmr_targets=(1e-2,), operating_fmr=1e-3).fit(s, y)
    assert "unsupported_threshold" in rep2.codes()
    assert "unsupported_operating_point" not in rep2.codes()


def test_cluster_sampler_keeps_clusters_whole():
    codes = np.array([2, 0, 0, 1, 2, 2, 1])
    smp = _ClusterSampler(codes)
    rng = np.random.default_rng(0)
    for _ in range(20):
        idx = smp.draw(rng)
        counts = pd.Series(codes[idx]).value_counts()
        full = pd.Series(codes).value_counts()
        for c, k in counts.items():
            assert k % full[c] == 0


def test_cluster_bootstrap_widens_ci_when_subjects_vary():
    s, y, subj = _subjects(n_subj=200, sd_subj=1.0, sd_imp=0.7, seed=11)
    rep = _ev(n_bootstrap=100, operating_fmr=1e-2).fit(s, y, clusters=subj)
    assert rep.dependence["n_clusters"] == 200
    assert rep.dependence["ci_width_ratio"] > 1.5
    assert "clustered_pairs" in rep.codes()
    plain = _ev(n_bootstrap=20).fit(s, y)
    assert plain.dependence == {} and len(plain.subjects) == 0


def test_group_fmr_gap_detected():
    s, y, subj = _subjects(n_subj=300, seed=12)
    grp = np.where(subj % 3 == 0, "A", np.where(subj % 3 == 1, "B", "C"))
    s = s + ((grp == "C") & ~y) * 0.6  # group C impostors look alike
    rep = _ev(n_bootstrap=20, operating_fmr=1e-2).fit(s, y, clusters=subj, groups=grp)
    g = rep.groups.set_index("group")
    assert g.loc["C", "flag"] == "high_fmr"
    assert g.loc["A", "flag"] == "" and g.loc["B", "flag"] == ""
    assert g.loc["C", "own_threshold"] > rep.operating_point["threshold"]
    assert "group_high_fmr" in rep.codes()
    assert "group_high_fnmr" not in rep.codes()
    # unclustered path (Fisher exact) finds it too
    rep2 = _ev(n_bootstrap=10, operating_fmr=1e-2).fit(s, y, groups=grp)
    assert "group_high_fmr" in rep2.codes()


def test_cluster_robust_group_test_null_rate():
    rej = 0
    reps = 60
    ev = _ev(n_bootstrap=2, operating_fmr=0.05)
    for k in range(reps):
        s, y, subj = _subjects(n_subj=120, gen=8, imp=20, d=1.5, sd_subj=1.0, seed=100 + k)
        grp = np.where(subj % 2 == 0, "A", "B")
        rep = ev.fit(s, y, clusters=subj, groups=grp)
        rej += int(rep.groups["fnmr_p_value"].iloc[0] < 0.05)
    assert rej / reps <= 0.13


def test_goat_subjects_detected():
    s, y, subj = _subjects(n_subj=200, gen=20, imp=20, d=3.0, seed=13)
    goats = np.isin(subj, [5, 17, 42])
    s = s - (goats & y) * 3.0
    rep = _ev(n_bootstrap=10, operating_fmr=1e-2).fit(s, y, clusters=subj)
    flagged = set(rep.subjects.loc[rep.subjects["flag"].str.contains("goat"), "subject"])
    assert {"5", "17", "42"} <= flagged
    assert len(flagged) <= 6
    assert "goat_subjects" in rep.codes()
    assert rep.subjects.iloc[0]["subject"] in {"5", "17", "42"}


def test_candidate_comparison():
    s, y, subj = _subjects(n_subj=200, d=2.0, seed=14)
    rng = np.random.default_rng(15)
    better = np.where(y, s + 0.8, s)
    worse = s + rng.normal(0, 1.0, s.size)
    rb = _ev(n_bootstrap=60, operating_fmr=1e-2).fit(s, y, clusters=subj, candidate=better)
    assert rb.comparison["eer"]["diff"] < 0
    assert "candidate_better" in rb.codes()
    rw = _ev(n_bootstrap=60, operating_fmr=1e-2).fit(s, y, clusters=subj, candidate=worse)
    assert "candidate_worse" in rw.codes() and not rw.ok
    same = _ev(n_bootstrap=60, operating_fmr=1e-2).fit(s, y, clusters=subj, candidate=s)
    assert same.comparison["eer"]["diff"] == 0
    assert not {"candidate_better", "candidate_worse"} & set(same.codes())


def test_ci_brackets_estimate_and_serialisation(tmp_path):
    s, y, subj = _subjects(n_subj=100, seed=16)
    grp = np.where(subj % 2 == 0, "x", "y")
    rep = _ev(n_bootstrap=50, operating_fmr=1e-2).fit(
        s, y, clusters=subj, groups=grp, candidate=s + 0.1
    )
    for _, r in rep.metrics.iterrows():
        assert r["ci_low"] - 1e-9 <= r["estimate"] <= r["ci_high"] + 1e-9, r["metric"]
    d = json.loads(rep.to_json())
    assert d["n_genuine"] == int(y.sum()) and "findings" in d
    assert "Verification scores" in rep.to_markdown()
    assert "VerificationEval" in rep.summary()
    rep.plot("det")
    rep.plot("groups")
    with pytest.raises(ValueError):
        rep.plot("nope")


def test_validation():
    ev = _ev()
    with pytest.raises(ValueError):
        ev.fit([1, 2, 3], [1, 0])
    with pytest.raises(ValueError):
        ev.fit([1, 2, 3, 4], [1, 2, 0, 0])
    with pytest.raises(ValueError):
        ev.fit([1, 2, 3, 4], [1, 0, 0, 0])
    with pytest.raises(ValueError):
        ev.fit([1, np.nan, 3, 4], [1, 1, 0, 0])
    with pytest.raises(ValueError):
        ev.fit([1, 2, 3, 4], [1, 1, 0, 0], clusters=[1, 2])
    with pytest.raises(ValueError):
        VerificationEval(operating_fmr=0)
    with pytest.raises(ValueError):
        VerificationEval(alpha=1.5)
