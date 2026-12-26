"""Tests for the recommender beyond-accuracy audit (ml_xray.recsys)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml_xray.lint.base import Severity
from ml_xray.recsys import (
    Estimate,
    RecsysAudit,
    _bh_adjust,
    _effective_n,
    _gini,
    _top_share,
)

N_ITEMS = 400


def _taste_world(n_users=1500, n_hist=20, k=10, seed=0):
    """Users with a latent popularity taste; history and a held-out "ideal"
    list are exchangeable draws from the same per-user distribution."""
    rng = np.random.default_rng(seed)
    base = np.arange(1, N_ITEMS + 1, dtype=float)
    rows, ideal = [], {}
    for u in range(n_users):
        a = rng.uniform(0.2, 1.6)
        p = base**-a
        p /= p.sum()
        d = rng.permutation(rng.choice(N_ITEMS, n_hist + k, replace=False, p=p))
        rows += [(u, int(i)) for i in d[:n_hist]]
        ideal[u] = [int(i) for i in d[n_hist:]]
    return pd.DataFrame(rows, columns=["user", "item"]), ideal


def _codes(report):
    return {f.code for f in report.findings}


@pytest.fixture(scope="module")
def world():
    return _taste_world()


# --------------------------------------------------------------------- helpers
def test_gini_effective_n_top_share_known_values():
    assert _gini(np.ones(10)) == pytest.approx(0.0)
    x = np.zeros(10)
    x[0] = 5
    assert _gini(x) == pytest.approx(0.9)  # (n-1)/n for a single holder
    assert _effective_n(np.ones(8)) == pytest.approx(8.0)
    assert _effective_n(x) == pytest.approx(1.0)
    assert _top_share(np.r_[np.ones(99), 101.0]) == pytest.approx(101 / 200)
    rows = np.vstack([np.ones(10), x])
    assert np.allclose(_gini(rows), [0.0, 0.9])


def test_bh_adjust_matches_reference():
    p = np.array([0.01, 0.04, 0.03, 0.2])
    # Reference: sorted p * n / rank, then cumulative min from the top.
    expected = np.array([0.04, 0.0533333, 0.0533333, 0.2])
    assert np.allclose(_bh_adjust(p), expected, atol=1e-6)
    assert _bh_adjust(np.array([])).size == 0


# ---------------------------------------------------------------- input forms
def test_dataframe_rank_score_and_mapping_agree(world):
    inter, ideal = world
    rows = [(u, it, r) for u, lst in ideal.items() for r, it in enumerate(lst)]
    df = pd.DataFrame(rows, columns=["user", "item", "rank"])
    shuffled = df.sample(frac=1.0, random_state=3)
    by_rank = RecsysAudit(n_boot=0).fit(shuffled, inter, rank_col="rank").report()
    by_score = (
        RecsysAudit(n_boot=0)
        .fit(shuffled.assign(score=-shuffled["rank"]), inter, score_col="score")
        .report()
    )
    by_map = RecsysAudit(n_boot=0).fit(ideal, inter).report()
    for rep in (by_rank, by_score):
        assert rep.popularity["arp"].value == pytest.approx(by_map.popularity["arp"].value)
        assert rep.novelty.value == pytest.approx(by_map.novelty.value)
    # Users keep first-appearance order of the input frame.
    assert list(by_rank.users.index[:5]) == list(dict.fromkeys(shuffled["user"]))[:5]


def test_bad_inputs():
    with pytest.raises(ValueError):
        RecsysAudit(k=0)
    with pytest.raises(ValueError):
        RecsysAudit(exposure="linear")
    with pytest.raises(ValueError):
        RecsysAudit(niche_quantile=0.9, blockbuster_quantile=0.5)
    with pytest.raises(TypeError):
        RecsysAudit().fit([[1, 2, 3]])
    with pytest.raises(ValueError):
        RecsysAudit().fit({})
    with pytest.raises(KeyError):
        RecsysAudit().fit(pd.DataFrame({"u": [1], "item": [2]}))
    with pytest.raises(ValueError):
        RecsysAudit().fit({1: [1, 2]}, item_categories={1: "a"})
    with pytest.raises(RuntimeError):
        RecsysAudit().report()


def test_truncation_duplicates_short_and_unknown_items():
    recs = {
        "a": [1, 2, 2, 3, 4, 5],  # one duplicate, truncated to k=3 -> 1,2,3
        "b": [9],  # short
        "c": [99, 1, 2],  # 99 outside catalogue
    }
    rep = RecsysAudit(k=3, n_boot=0).fit(recs, catalog=range(10)).report()
    assert rep.lists["duplicate_items_dropped"] == 1
    assert rep.lists["short_lists"] == 1
    assert rep.lists["unknown_item_slots"] == 1
    assert rep.n_catalog == 10
    # Recommended catalogue items: 1, 2, 3, 9 -> 4 of 10 (99 is not catalogue).
    assert rep.coverage["catalog"] == pytest.approx(0.4)
    assert {"unknown_items", "duplicate_items", "short_lists"} <= _codes(rep)
    assert list(rep.users["list_length"]) == [3, 1, 3]


# ------------------------------------------------------------ popularity bias
def test_most_popular_recommender_is_flagged(world):
    inter, _ = world
    top = inter["item"].value_counts().index[:10].tolist()
    recs = {u: top for u in inter["user"].unique()}
    rep = RecsysAudit(k=10, n_boot=100).fit(recs, inter).report()
    pp = rep.popularity["popularity_position"]
    assert pp.value == pytest.approx(1.0)
    assert rep.popularity["aplt"].value == pytest.approx(0.0)
    assert rep.personalization["personalization"] == pytest.approx(0.0)
    assert rep.personalization["modal_list_share"] == pytest.approx(1.0)
    assert rep.coverage["catalog"] == pytest.approx(10 / rep.n_catalog)
    codes = _codes(rep)
    assert {
        "popularity_bias",
        "identical_lists",
        "amplifies_concentration",
        "niche_users_mainstreamed",
        "recommends_consumed",
    } <= codes
    assert rep.findings[0].severity == Severity.WARN  # sorted most severe first


def test_random_recommender_position_near_zero(world):
    inter, _ = world
    rng = np.random.default_rng(5)
    recs = {u: list(rng.choice(N_ITEMS, 10, replace=False)) for u in inter["user"].unique()}
    rep = RecsysAudit(k=10, n_boot=200).fit(recs, inter, catalog=range(N_ITEMS)).report()
    pp = rep.popularity["popularity_position"]
    assert abs(pp.value) < 0.05
    assert pp.lo <= 0 <= pp.hi or abs(pp.value) < 0.02
    assert "popularity_bias" not in _codes(rep)
    assert rep.personalization["personalization"] > 0.9
    # Random lists spread exposure more evenly than skewed training popularity.
    assert rep.concentration["exposure_gini"].value < rep.concentration["history_gini"].value
    assert "amplifies_concentration" not in _codes(rep)


def test_taste_matched_recommender_has_no_popularity_findings(world):
    """Exchangeable with history -> split-half grouping gives ~0 lift per group
    (no regression-to-the-mean artefact for niche users)."""
    inter, ideal = world
    rep = RecsysAudit(k=10, n_boot=200).fit(ideal, inter).report()
    pg = rep.popularity_groups
    assert list(pg.index) == ["niche", "diverse", "blockbuster"]
    for g in pg.index:
        assert abs(pg.loc[g, "popularity_lift"]) < 0.12
    assert not {
        "niche_users_mainstreamed",
        "unequal_popularity_calibration",
        "popularity_bias",
        "recommends_consumed",
    } & _codes(rep)
    assert rep.seen_share.value == pytest.approx(0.0)
    est = pg.attrs["niche_minus_blockbuster"]
    assert est.lo < 0.25


def test_popularity_groups_sizes_follow_quantiles(world):
    inter, ideal = world
    rep = RecsysAudit(n_boot=0).fit(ideal, inter).report()
    n = rep.popularity_groups["n_users"]
    total = n.sum()
    assert n["niche"] == pytest.approx(0.2 * total, abs=2)
    assert n["blockbuster"] == pytest.approx(0.2 * total, abs=2)


def test_seen_items_and_novelty(world):
    inter, _ = world
    hist = inter.groupby("user")["item"].apply(list)
    recs = {u: items[:10] for u, items in hist.items()}
    rep = RecsysAudit(k=10, n_boot=50).fit(recs, inter).report()
    assert rep.seen_share.value == pytest.approx(1.0)
    assert "recommends_consumed" in _codes(rep)
    # Novelty equals mean smoothed self-information of recommended items.
    pop = inter.drop_duplicates()["item"].value_counts()
    n_users = inter["user"].nunique()
    info = {i: -np.log2((pop.get(i, 0) + 1) / (n_users + 1)) for i in range(N_ITEMS)}
    expected = np.mean([np.mean([info[i] for i in lst]) for lst in recs.values()])
    assert rep.novelty.value == pytest.approx(expected)


def test_cold_and_tail_coverage(world):
    inter, ideal = world
    catalog = list(range(N_ITEMS + 50))  # 50 items nobody interacted with
    recs = {u: lst[:9] + [N_ITEMS + (u % 50)] for u, lst in ideal.items()}
    rep = RecsysAudit(k=10, n_boot=0).fit(recs, inter, catalog=catalog).report()
    assert rep.coverage["n_cold_items"] >= 50
    assert rep.coverage["cold"] > 0.9
    assert rep.coverage["n_tail_items"] == rep.n_catalog - int(np.ceil(0.2 * rep.n_catalog))


# --------------------------------------------------------------- exposure / CI
def test_exposure_log_discount_and_ci_contains_point(world):
    inter, ideal = world
    uni = RecsysAudit(n_boot=200).fit(ideal, inter).report()
    log = RecsysAudit(n_boot=200, exposure="log").fit(ideal, inter).report()
    for rep in (uni, log):
        for est in rep.concentration.values():
            if not np.isnan(est.lo):
                assert est.lo <= est.value <= est.hi
    # Same items, different weights -> different (but close) concentration.
    assert uni.concentration["exposure_gini"].value != pytest.approx(
        log.concentration["exposure_gini"].value, abs=1e-9
    )


def test_deterministic(world):
    inter, ideal = world
    a = RecsysAudit(n_boot=100, seed=7).fit(ideal, inter).report()
    b = RecsysAudit(n_boot=100, seed=7).fit(ideal, inter).report()
    assert a.popularity["arp"] == b.popularity["arp"]
    assert a.concentration["exposure_gini"] == b.concentration["exposure_gini"]


# ------------------------------------------------------------- personalization
def test_personalization_exact_jaccard():
    recs = {"a": [1, 2, 3, 4], "b": [1, 2, 5, 6], "c": [7, 8, 9, 10]}
    rep = RecsysAudit(k=4, n_boot=0).fit(recs).report()
    # pairs: a-b 2/6, a-c 0, b-c 0
    assert rep.personalization["mean_jaccard"] == pytest.approx((2 / 6) / 3)
    assert rep.personalization["distinct_lists"] == 3


def test_personalization_sampling_cap():
    rng = np.random.default_rng(0)
    recs = {u: list(rng.choice(50, 5, replace=False)) for u in range(300)}
    rep = RecsysAudit(k=5, n_boot=0, max_pair_users=100).fit(recs).report()
    assert rep.personalization["pair_users"] == 100
    full = RecsysAudit(k=5, n_boot=0, max_pair_users=1000).fit(recs).report()
    assert rep.personalization["mean_jaccard"] == pytest.approx(
        full.personalization["mean_jaccard"], abs=0.02
    )


# ------------------------------------------------------------------ diversity
def test_intra_list_diversity_exact_and_random_baseline():
    vecs = pd.DataFrame(
        [[1, 0], [0, 1], [1, 1e-12], [-1, 0]], index=["x", "y", "x2", "z"], dtype=float
    )
    recs = {"u1": ["x", "y"], "u2": ["x", "x2"], "u3": ["x", "z"], "u4": ["x", "nope"]}
    rep = RecsysAudit(k=2, n_boot=0).fit(recs, item_vectors=vecs, catalog=list(vecs.index)).report()
    ild = rep.users["ild"]
    assert ild["u1"] == pytest.approx(1.0)
    assert ild["u2"] == pytest.approx(0.0, abs=1e-9)
    assert ild["u3"] == pytest.approx(2.0)
    assert np.isnan(ild["u4"])  # one vector only
    # Brute-force expected pairwise cosine distance over catalogue pairs.
    V = vecs.to_numpy() / np.linalg.norm(vecs.to_numpy(), axis=1, keepdims=True)
    S = V @ V.T
    iu = np.triu_indices(4, 1)
    assert rep.diversity["ild_random"] == pytest.approx(float(np.mean(1 - S[iu])))
    assert rep.diversity["vector_coverage"] == pytest.approx(7 / 8)


def test_homogeneous_lists_flagged():
    rng = np.random.default_rng(2)
    centers = rng.normal(size=(20, 16))
    items = [f"i{c}_{j}" for c in range(20) for j in range(10)]
    V = np.vstack([centers[c] + 0.01 * rng.normal(size=16) for c in range(20) for _ in range(10)])
    vecs = pd.DataFrame(V, index=items)
    recs = {u: [f"i{u % 20}_{j}" for j in range(10)] for u in range(200)}
    rep = RecsysAudit(k=10, n_boot=100).fit(recs, item_vectors=vecs, catalog=items).report()
    assert rep.diversity["ild"].value < 0.01
    assert "homogeneous_lists" in _codes(rep)
    with pytest.raises(TypeError):
        RecsysAudit().fit(recs, item_vectors=V)


# ---------------------------------------------------------------- calibration
def test_calibration_kl_and_crowded_out_genre(world):
    inter, ideal = world
    genre = {i: ("drama" if i % 4 == 0 else "comedy") for i in range(N_ITEMS)}
    calibrated = RecsysAudit(n_boot=100).fit(ideal, inter, item_categories=genre).report()
    assert "category_crowded_out" not in _codes(calibrated)
    comedy = [i for i in range(N_ITEMS) if i % 4]
    no_drama = {u: [i for i in lst if i % 4] or comedy[:1] for u, lst in ideal.items()}
    rep = RecsysAudit(n_boot=100).fit(no_drama, inter, item_categories=genre).report()
    g = rep.genres
    assert g.loc["drama", "rec_share"] == pytest.approx(0.0)
    assert g.loc["comedy", "ratio"] > 1
    assert "category_crowded_out" in _codes(rep)
    assert rep.calibration.value > calibrated.calibration.value


def test_calibration_matches_steck_formula():
    inter = pd.DataFrame({"user": ["u"] * 4, "item": [1, 2, 3, 4]})
    cats = {1: "a", 2: "a", 3: "a", 4: ["a", "b"], 5: "b"}
    recs = {"u": [5, 1]}
    rep = RecsysAudit(k=2, n_boot=0).fit(recs, inter, item_categories=cats).report()
    p = np.array([3.5, 0.5]) / 4
    q = np.array([0.5, 0.5])
    qt = 0.99 * q + 0.01 * p
    assert rep.calibration.value == pytest.approx(float((p * np.log(p / qt)).sum()))


# ---------------------------------------------------------------- user groups
def test_user_groups_detect_underserved_group(world):
    inter, ideal = world
    rng = np.random.default_rng(9)
    top = inter["item"].value_counts().index[:30].tolist()
    groups, recs = {}, {}
    for u, lst in ideal.items():
        g = ["a", "b", "c"][u % 3]
        groups[u] = g
        recs[u] = list(rng.choice(top, 10, replace=False)) if g == "c" else lst
    rep = RecsysAudit(n_boot=200).fit(recs, inter, user_groups=pd.Series(groups)).report()
    t = rep.groups
    assert t.loc[("c", "novelty"), "significant"]
    assert t.loc[("c", "novelty"), "diff"] < 0
    # "rest" for group a includes the popularity-fed group c, so a looks more novel.
    assert t.loc[("a", "novelty"), "diff"] > 0
    assert abs(t.loc[("a", "list_length"), "diff"]) == pytest.approx(0.0)
    assert (t["p_adjusted"] >= t["p_value"] - 1e-12).all()
    assert any(f.code == "group_gap" and "'c'" in f.message for f in rep.findings)


def test_two_groups_report_one_side_only(world):
    inter, ideal = world
    groups = {u: ("x" if u % 2 else "y") for u in ideal}
    rep = RecsysAudit(n_boot=50).fit(ideal, inter, user_groups=groups).report()
    assert set(rep.groups.index.get_level_values("group")) == {"y"}


def test_small_groups_skipped(world):
    inter, ideal = world
    groups = {u: "tiny" for u in list(ideal)[:5]}
    rep = RecsysAudit(n_boot=0).fit(ideal, inter, user_groups=groups).report()
    assert rep.groups is None


# --------------------------------------------------------------------- export
def test_markdown_and_json_export(world):
    inter, ideal = world
    genre = {i: i % 3 for i in range(N_ITEMS)}
    vecs = pd.DataFrame(np.random.default_rng(0).normal(size=(N_ITEMS, 4)))
    rep = (
        RecsysAudit(n_boot=50)
        .fit(ideal, inter, item_categories=genre, item_vectors=vecs, user_groups={0: "a"})
        .report()
    )
    md = rep.to_markdown()
    assert md.startswith("## Recommender audit (top-10")
    assert "intra-list diversity" in md and "calibration KL" in md
    blob = json.dumps(rep.to_dict(), default=float)
    back = json.loads(blob)
    assert back["k"] == 10
    assert set(back["concentration"]) >= {"exposure_gini", "history_gini"}
    assert isinstance(back["popularity_groups"], list)


def test_lists_only_no_interactions():
    recs = {u: [u % 7, (u + 1) % 7, (u + 2) % 7] for u in range(50)}
    rep = RecsysAudit(k=3, n_boot=50).fit(recs).report()
    assert rep.popularity == {}
    assert rep.novelty is None and rep.popularity_groups is None
    assert rep.coverage["catalog"] == pytest.approx(1.0)
    assert "No findings." in rep.to_markdown() or rep.findings


def test_estimate_helpers():
    e = Estimate(0.5, 0.2, 0.8)
    assert e.excludes(0.1) and not e.excludes(0.5)
    assert e.as_dict() == {"value": 0.5, "lo": 0.2, "hi": 0.8}
