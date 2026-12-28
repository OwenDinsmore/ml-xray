"""Tests for ml_xray.hierarchy."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml_xray.hierarchy import (
    Hierarchy,
    HierarchyEval,
    hierarchical_prf,
    tree_distance,
)

# 3 top-level branches x 3 mid nodes x 4 leaves = 36 leaves, depth 3
PARENTS: dict[str, str | None] = {}
for a in "ABC":
    PARENTS[a] = None
    for b in range(3):
        mid = f"{a}{b}"
        PARENTS[mid] = a
        for c in range(4):
            PARENTS[f"{mid}{c}"] = mid
H = Hierarchy(PARENTS)
LEAVES = H.leaves


def _codes(n, rng):
    return list(rng.choice(LEAVES, size=n))


def _sibling_noise(y, rate, rng):
    """Wrong predictions only to a sibling leaf."""
    out = []
    for v in y:
        if rng.random() < rate:
            sibs = [s for s in H.children[H.parent[v]] if s != v]
            out.append(str(rng.choice(sibs)))
        else:
            out.append(v)
    return out


def _random_noise(y, rate, rng):
    out = []
    for v in y:
        if rng.random() < rate:
            out.append(str(rng.choice([leaf for leaf in LEAVES if leaf != v])))
        else:
            out.append(v)
    return out


# ------------------------------------------------------------------ tree


def test_tree_structure_and_distance():
    assert len(LEAVES) == 36
    assert H.max_depth == 3
    assert H.ancestors("A12") == ("A", "A1", "A12")
    assert H.at_depth("A12", 1) == "A"
    assert tree_distance(H, "A12", "A12") == 0
    assert tree_distance(H, "A12", "A13") == 2
    assert tree_distance(H, "A12", "A23") == 4
    assert tree_distance(H, "A12", "B00") == 6
    assert tree_distance(H, "A12", "A1") == 1
    D = H.distance_matrix
    assert (D == D.T).all() and (np.diag(D) == 0).all()


def test_hierarchy_validation():
    with pytest.raises(ValueError, match="cycle"):
        Hierarchy({"a": "b", "b": "c", "c": "a"})
    with pytest.raises(ValueError, match="own parent"):
        Hierarchy({"a": "a"})
    # parents that never appear as children become top-level
    h = Hierarchy({"x": "p", "y": "p"})
    assert h.ancestors("x") == ("p", "x") and h.leaves == ["x", "y"]


def test_hierarchical_prf_hand_computed():
    # true A12 vs pred A13: ancestors {A,A1,A12} vs {A,A1,A13} -> 2/3
    r = hierarchical_prf(["A12"], ["A13"], H)
    assert r["hP"] == pytest.approx(2 / 3) and r["hR"] == pytest.approx(2 / 3)
    # coarse prediction A1 for A12: precision 1, recall 2/3
    r = hierarchical_prf(["A12"], ["A1"], PARENTS)
    assert r["hP"] == pytest.approx(1.0) and r["hR"] == pytest.approx(2 / 3)
    assert r["hF"] == pytest.approx(0.8)
    # micro pooling over rows
    r = hierarchical_prf(["A12", "B00"], ["A12", "C00"], H)
    assert r["hP"] == pytest.approx(3 / 6)


# ------------------------------------------------------------------ eval


def test_perfect_predictions():
    rng = np.random.default_rng(0)
    y = _codes(300, rng)
    rep = HierarchyEval(n_bootstrap=50, n_null=100).fit(y, y, PARENTS)
    m = rep.metrics.set_index("metric")["estimate"]
    assert m["accuracy"] == 1 and m["hF"] == 1 and m["mean_distance"] == 0
    assert rep.n_errors == 0 and rep.ok
    assert (rep.levels["accuracy"] == 1).all()
    assert rep.pairs.empty
    assert not rep.findings


def test_sibling_errors_are_hierarchy_aware():
    rng = np.random.default_rng(1)
    y = _codes(2000, rng)
    p = _sibling_noise(y, 0.3, rng)
    rep = HierarchyEval(n_bootstrap=100, n_null=500).fit(y, p, PARENTS)
    ed = rep.error_distance
    assert ed["observed"] == pytest.approx(2.0)
    assert ed["sibling_share"] == pytest.approx(1.0)
    # 3 siblings, 8 cousins, 24 far leaves -> chance distance ~ (3*2+8*4+24*6)/35
    assert ed["expected"] == pytest.approx((3 * 2 + 8 * 4 + 24 * 6) / 35, abs=0.1)
    assert ed["p_value"] < 0.01
    codes = {f.code for f in rep.findings}
    assert "errors_not_hierarchy_aware" not in codes
    lv = rep.levels.set_index("depth")
    assert lv.loc[1, "accuracy"] == 1 and lv.loc[2, "accuracy"] == 1
    assert lv.loc[3, "error_share"] == pytest.approx(1.0)
    acc = rep.metrics.set_index("metric").loc["accuracy"]
    assert acc["ci_low"] < acc["estimate"] < acc["ci_high"]


def test_random_errors_flagged():
    rng = np.random.default_rng(2)
    y = _codes(2000, rng)
    p = _random_noise(y, 0.3, rng)
    rep = HierarchyEval(n_bootstrap=50, n_null=500).fit(y, p, PARENTS)
    ed = rep.error_distance
    assert abs(ed["ratio"] - 1) < 0.05
    codes = {f.code for f in rep.findings}
    assert "errors_not_hierarchy_aware" in codes
    assert "top_level_errors" in codes  # ~24/35 of random errors cross the root


def test_error_distance_null_is_calibrated():
    """Random wrong labels: the 'closer than chance' p-value rejects ~alpha."""
    rejections = 0
    for seed in range(40):
        rng = np.random.default_rng(100 + seed)
        y = _codes(400, rng)
        p = _random_noise(y, 0.25, rng)
        rep = HierarchyEval(n_bootstrap=0, n_null=400, random_state=seed).fit(y, p, H)
        rejections += rep.error_distance["p_value"] < 0.05
    assert rejections <= 6  # expected 2 at the 5% level


def test_weak_branch_detected():
    rng = np.random.default_rng(3)
    y = _codes(3000, rng)
    p = _sibling_noise(y, 0.05, rng)
    # branch B1 leaks: 40% of its rows go to branch C
    p = [
        str(rng.choice(H.children["C0"])) if t.startswith("B1") and rng.random() < 0.4 else q
        for t, q in zip(y, p)
    ]
    rep = HierarchyEval(n_bootstrap=50, n_null=200).fit(y, p, PARENTS)
    weak = rep.weak_branches()
    assert "B1" in set(weak["node"]) and "B" in set(weak["node"])
    assert "A0" not in set(weak["node"])
    # C0 receives the leak -> its precision drops
    c0 = rep.nodes.set_index("node").loc["C0"]
    assert c0["precision"] < 0.8 and bool(c0["weak"])
    assert any(f.code == "weak_branch" for f in rep.findings)


def test_coarse_predictions():
    y = ["A12", "A13", "B00", "C21"] * 25
    p = ["A1", "A", "B01", "A2"] * 25  # A1/A correct-coarse, A2 wrong-coarse
    rep = HierarchyEval(n_bootstrap=20, n_null=50).fit(y, p, PARENTS)
    c = rep.coarse
    assert c["n_coarse"] == 75 and c["n_coarse_correct"] == 50 and c["n_coarse_wrong"] == 25
    assert c["mean_levels_short"] == pytest.approx(1.5)
    # coarse-correct rows are not errors
    assert rep.n_errors == 50
    assert any(f.code == "wrong_coarse" for f in rep.findings)
    m = rep.metrics.set_index("metric")["estimate"]
    assert m["hP"] > m["hR"]


def test_input_validation():
    ev = HierarchyEval()
    with pytest.raises(ValueError, match="not in hierarchy"):
        ev.fit(["A12", "zzz"], ["A12", "A12"], PARENTS)
    with pytest.raises(ValueError, match="rows"):
        ev.fit(["A12"], ["A12", "A13"], PARENTS)
    with pytest.raises(ValueError, match="alpha"):
        HierarchyEval(alpha=1.5)


def test_outputs_and_determinism():
    rng = np.random.default_rng(4)
    y = _codes(500, rng)
    p = _sibling_noise(y, 0.2, rng)
    p = _random_noise(p, 0.1, rng)
    a = HierarchyEval(n_bootstrap=50, n_null=200, random_state=7).fit(y, p, PARENTS)
    b = HierarchyEval(n_bootstrap=50, n_null=200, random_state=7).fit(pd.Series(y), np.array(p), H)
    pd.testing.assert_frame_equal(a.metrics, b.metrics)
    assert a.error_distance == b.error_distance
    d = json.loads(a.to_json())
    assert d["n"] == 500 and "levels" in d and isinstance(d["findings"], list)
    assert "accuracy by depth" in a.summary()
    md = a.to_markdown()
    assert md.startswith("## Hierarchical classification") and "| depth |" in md
    top = a.pairs.iloc[0]
    assert top["distance"] == tree_distance(H, top["y_true"], top["y_pred"])
    assert a.pairs["share_of_errors"].sum() <= 1 + 1e-9


def test_plots():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    rng = np.random.default_rng(5)
    y = _codes(300, rng)
    p = _random_noise(y, 0.2, rng)
    rep = HierarchyEval(n_bootstrap=20, n_null=50).fit(y, p, PARENTS)
    assert rep.plot("levels") is not None
    assert rep.plot("distance") is not None
    with pytest.raises(ValueError):
        rep.plot("nope")
