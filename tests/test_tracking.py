from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml_xray.tracking import TrackingEval, box_iou


def _gt(n_seq=1, n_obj=2, n_frames=10, size=10.0, sizes=None):
    rows = []
    for s in range(n_seq):
        for o in range(n_obj):
            w = size if sizes is None else sizes[o]
            for f in range(n_frames):
                rows.append(
                    {
                        "sequence": f"s{s}",
                        "frame": f,
                        "id": o,
                        "x": 100.0 * o + f,
                        "y": 0.0,
                        "w": w,
                        "h": w,
                    }
                )
    return pd.DataFrame(rows)


def test_box_iou_basic():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 10, 10], [20, 20, 5, 5]])
    np.testing.assert_allclose(box_iou(a, b)[0], [1.0, 50 / 150, 0.0])


def test_perfect_tracker_with_renamed_ids():
    gt = _gt()
    pr = gt.assign(id=gt["id"].map({0: "a", 1: "b"}))
    rep = TrackingEval(n_boot=200).fit(gt, pr)
    assert rep.scores["mota"] == pytest.approx(1.0)
    assert rep.scores["idf1"] == pytest.approx(1.0)
    assert rep.scores["motp"] == pytest.approx(1.0)
    assert rep.counts["idsw"] == 0 and rep.counts["frag"] == 0
    assert rep.track_split == {"MT": 2, "PT": 0, "ML": 0}
    assert rep.ok


def test_identity_swap_hand_computed():
    gt = _gt()
    pr = gt.copy()
    late = pr["frame"] >= 5
    pr.loc[late, "id"] = 1 - pr.loc[late, "id"]
    rep = TrackingEval(n_boot=200).fit(gt, pr)
    assert rep.counts["idsw"] == 2
    assert rep.scores["mota"] == pytest.approx(1 - 2 / 20)
    # each gt id can keep only one pred id for 5 of its 10 frames
    assert rep.counts["idtp"] == 10
    assert rep.scores["idf1"] == pytest.approx(0.5)
    assert rep.switch_kinds == {"reid_failure": 0, "mid_track_swap": 2}
    sw = rep.switches_frame()
    assert set(sw["frame"]) == {5}
    assert rep.tracks_frame()["switches"].tolist() == [1, 1]


def test_gap_fragmentation_and_reid_failure():
    gt = _gt(n_obj=1)
    pr = gt[~gt["frame"].isin([4, 5])].copy()
    rep = TrackingEval(n_boot=100).fit(gt, pr)
    assert rep.counts["fn"] == 2 and rep.counts["frag"] == 1 and rep.counts["idsw"] == 0
    assert rep.track_split["MT"] == 1  # 8/10 frames
    pr2 = pr.copy()
    pr2.loc[pr2["frame"] >= 6, "id"] = 7
    rep2 = TrackingEval(n_boot=100).fit(gt, pr2)
    assert rep2.counts["idsw"] == 1
    assert rep2.switch_kinds["reid_failure"] == 1
    assert rep2.scores["mota"] == pytest.approx(1 - 3 / 10)


def test_false_positive_and_low_overlap():
    gt = _gt(n_obj=1)
    pr = gt.copy()
    pr.loc[pr["frame"] == 3, "x"] += 8  # IoU 2/18 < 0.5 -> FN + FP
    extra = pd.DataFrame(
        [{"sequence": "s0", "frame": 0, "id": 9, "x": 500.0, "y": 0.0, "w": 5.0, "h": 5.0}]
    )
    rep = TrackingEval(n_boot=100).fit(gt, pd.concat([pr, extra]))
    assert rep.counts["fn"] == 1 and rep.counts["fp"] == 2
    assert rep.scores["mota"] == pytest.approx(1 - 3 / 10)
    assert rep.counts["frag"] == 1


def test_sticky_matching_avoids_spurious_switch():
    # two hypotheses overlap the gt; the one matched last frame is kept while valid
    gt = _gt(n_obj=1, n_frames=4)
    a = gt.assign(id="a")
    b = gt.assign(id="b", x=gt["x"] + 1.0)
    b = b[b["frame"] >= 1]
    a.loc[a["frame"] >= 1, "x"] += 2.0  # b is now closer, a still above threshold
    rep = TrackingEval(n_boot=50).fit(gt, pd.concat([a, b]))
    assert rep.counts["idsw"] == 0
    assert rep.counts["fp"] == 3


def test_points_geometry():
    gt = _gt(n_obj=2)[["sequence", "frame", "id", "x", "y"]]
    pr = gt.assign(x=gt["x"] + 3.0)
    ok = TrackingEval(geometry="point", max_distance=3.0, n_boot=50).fit(gt, pr)
    assert ok.scores["mota"] == pytest.approx(1.0)
    far = TrackingEval(geometry="point", max_distance=2.9, n_boot=50).fit(gt, pr)
    assert far.counts["tp"] == 0 and far.counts["fn"] == 20


def test_sequence_units_and_candidate_comparison():
    gt = _gt(n_seq=8, n_obj=3, n_frames=30)
    base = gt.copy()
    rng = np.random.default_rng(1)
    cand = gt.copy()
    # candidate switches ids at a random frame in every track
    for (_s, o), g in cand.groupby(["sequence", "id"]):
        cut = rng.integers(5, 25)
        cand.loc[g.index[g["frame"] >= cut], "id"] = 100 + o
    rep = TrackingEval(n_boot=500).fit(gt, base, compare=cand)
    assert rep.unit_kind == "sequences" and rep.n_units == 8
    c = rep.comparison
    assert c["idf1"]["diff"] < 0 and c["idf1"]["ci"][1] < 0
    assert c["idf1"]["q"] < 0.05
    assert any(f["check"] == "comparison" and f["severity"] == "warning" for f in rep.findings)
    assert not rep.ok
    assert len(rep.sequences_frame()) == 8


def test_block_units_for_single_sequence():
    gt = _gt(n_seq=1, n_obj=2, n_frames=200)
    rep = TrackingEval(n_boot=100, block_frames=50).fit(gt, gt)
    assert rep.unit_kind == "blocks" and rep.n_units == 4


def test_association_finding():
    gt = _gt(n_seq=6, n_obj=3, n_frames=40)
    pr = gt.copy()
    # new id every 5 frames: detection perfect, identities constantly lost
    pr["id"] = pr["id"].astype(str) + "_" + (pr["frame"] // 5).astype(str)
    rep = TrackingEval(n_boot=300).fit(gt, pr)
    assert rep.scores["recall"] == pytest.approx(1.0)
    assert any(f["check"] == "association" for f in rep.findings)
    assert not rep.ok
    clean = TrackingEval(n_boot=300).fit(gt, gt)
    assert clean.findings == []


def test_small_objects_finding_and_false_alarm():
    sizes = [4.0, 6.0, 8.0, 30.0, 40.0, 50.0]
    gt = _gt(n_seq=6, n_obj=6, n_frames=20, sizes=sizes)
    rng = np.random.default_rng(0)
    small = gt["w"] <= 6
    drop = small & (rng.random(len(gt)) < 0.5)
    rep = TrackingEval(n_boot=200).fit(gt, gt[~drop])
    assert rep.size["miss_rate_small"] > rep.size["miss_rate_large"]
    assert any(f["check"] == "small_objects" for f in rep.findings)
    flagged = 0
    for seed in range(15):
        r = np.random.default_rng(seed)
        keep = r.random(len(gt)) >= 0.2
        rr = TrackingEval(n_boot=100).fit(gt, gt[keep])
        flagged += any(f["check"] == "small_objects" for f in rr.findings)
    assert flagged <= 3


def test_outputs_and_validation():
    gt = _gt()
    rep = TrackingEval(n_boot=50).fit(gt, gt)
    d = json.loads(rep.to_json())
    assert d["scores"]["mota"] == 1.0 and d["ok"] is True
    assert "MOTA" in rep.summary()
    with pytest.raises(ValueError):
        TrackingEval().fit(gt.drop(columns="w"), gt)
    with pytest.raises(ValueError):
        TrackingEval().fit(pd.concat([gt, gt.iloc[:1]]), gt)
    with pytest.raises(ValueError):
        TrackingEval(geometry="point")
    with pytest.raises(ValueError):
        TrackingEval(geometry="mask")
    with pytest.raises(TypeError):
        TrackingEval().fit(gt.to_numpy(), gt)
