import json

import numpy as np
import pandas as pd
import pytest

from ml_xray.keypoints import (
    COCO_KEYPOINTS,
    COCO_SIGMAS,
    KeypointEval,
    object_keypoint_similarity,
)

K = len(COCO_KEYPOINTS)
# a rough standing-person template in a unit box (x right, y down)
_TEMPLATE = np.array(
    [
        [0.50, 0.08],
        [0.46, 0.06],
        [0.54, 0.06],
        [0.42, 0.08],
        [0.58, 0.08],
        [0.35, 0.22],
        [0.65, 0.22],
        [0.28, 0.38],
        [0.72, 0.38],
        [0.25, 0.52],
        [0.75, 0.52],
        [0.40, 0.55],
        [0.60, 0.55],
        [0.40, 0.75],
        [0.60, 0.75],
        [0.40, 0.95],
        [0.60, 0.95],
    ]
)
SIG = np.array([COCO_SIGMAS[n] for n in COCO_KEYPOINTS])


def _scene(n_images=60, per_image=2, seed=0, size=(60, 160)):
    rng = np.random.default_rng(seed)
    people = []
    for im in range(n_images):
        for o in range(per_image):
            w = rng.uniform(*size)
            h = 2.0 * w
            x0, y0 = 400.0 * o + rng.uniform(0, 50), rng.uniform(0, 50)
            xy = _TEMPLATE * [w, h] + [x0, y0]
            vis = np.where(rng.random(K) < 0.2, 1, 2)
            people.append(dict(image=f"im{im}", obj=o, xy=xy, vis=vis, area=w * h * 0.6))
    return people


def _gt_frame(people, group=None):
    rows = []
    for i, p in enumerate(people):
        for k, name in enumerate(COCO_KEYPOINTS):
            r = dict(
                image_id=p["image"],
                object_id=p["obj"],
                keypoint=name,
                x=p["xy"][k, 0],
                y=p["xy"][k, 1],
                v=int(p["vis"][k]),
                area=p["area"],
            )
            if group is not None:
                r["grp"] = group(i, p)
            rows.append(r)
    return pd.DataFrame(rows)


def _pred_frame(people, noise=0.02, seed=1, mutate=None, scores=None):
    rng = np.random.default_rng(seed)
    rows = []
    for i, p in enumerate(people):
        s = np.sqrt(p["area"])
        xy = p["xy"] + rng.normal(0, noise * s, size=p["xy"].shape)
        if mutate is not None:
            xy = mutate(i, p, xy)
        score = rng.uniform(0.5, 1.0) if scores is None else scores[i]
        for k, name in enumerate(COCO_KEYPOINTS):
            rows.append(
                dict(
                    image_id=p["image"],
                    object_id=f"p{p['obj']}",
                    keypoint=name,
                    x=xy[k, 0],
                    y=xy[k, 1],
                    score=score,
                )
            )
    return pd.DataFrame(rows)


def _flip(xy):
    out = xy.copy()
    for a, b in ((9, 10), (7, 8)):  # wrists and elbows
        out[[a, b]] = out[[b, a]]
    return out


def test_oks_matches_formula():
    g = np.array([[[0.0, 0.0], [10.0, 0.0]]])
    p = np.array([[[3.0, 4.0], [10.0, 0.0]]])
    sig = np.array([0.05, 0.1])
    area = np.array([400.0])
    oks = object_keypoint_similarity(p, g, np.array([[2, 2]]), area, sig)
    e = 25.0 / (2 * 0.05) ** 2 / 400.0 / 2
    assert oks[0, 0] == pytest.approx((np.exp(-e) + 1.0) / 2)
    # an unlabelled keypoint is ignored, a missing prediction counts as 0
    oks = object_keypoint_similarity(p, g, np.array([[0, 2]]), area, sig)
    assert oks[0, 0] == pytest.approx(1.0)
    p2 = np.array([[[np.nan, np.nan], [10.0, 0.0]]])
    assert object_keypoint_similarity(p2, g, np.array([[2, 2]]), area, sig)[0, 0] == 0.5


def test_perfect_predictions_score_one():
    people = _scene(20)
    rep = KeypointEval(n_boot=20).fit(_gt_frame(people), _pred_frame(people, noise=0.0))
    assert rep.ap == pytest.approx(1.0)
    assert rep.metrics["ap75"] == pytest.approx(1.0)
    assert rep.metrics["ar"] == pytest.approx(1.0)
    assert rep.metrics["pck"] == 1.0
    assert rep.metrics["recall50"] == 1.0
    assert (rep.per_keypoint["good"] == 1.0).all()
    assert rep.errors.loc["jitter", "count"] == 0
    assert np.allclose(rep.errors["dap"], 0.0)


def test_noise_lowers_ap_and_bootstrap_brackets():
    people = _scene(60)
    rep = KeypointEval(n_boot=100).fit(_gt_frame(people), _pred_frame(people, noise=0.05))
    m = rep.metrics
    assert m["ap50"] > m["ap75"] > 0 and m["ap"] < m["ap50"]
    assert m["ap_lo"] <= m["ap"] <= m["ap_hi"]
    assert m["pck_lo"] <= m["pck"] <= m["pck_hi"]
    # jitter dominates and fixing it is the largest gain
    assert rep.errors.loc["jitter", "share"] > 0.1
    assert rep.errors.loc["jitter", "dap"] > 0 and rep.errors.loc["miss", "dap"] > 0
    assert rep.errors.loc["inversion", "share"] < 0.1 * rep.errors.loc["jitter", "share"]
    # small-sigma keypoints (eyes) are hurt more than hips by the same pixel noise
    pk = rep.per_keypoint
    assert pk.loc["left_eye", "mean_ks"] < pk.loc["left_hip", "mean_ks"]
    assert set(rep.metrics) >= {"ap_medium", "ap_large"}


def test_inversions_detected_and_fixed_by_oracle():
    people = _scene(60)
    flipped = set(range(0, len(people), 3))

    def mutate(i, p, xy):
        return _flip(xy) if i in flipped else xy

    rep = KeypointEval(n_boot=50).fit(
        _gt_frame(people), _pred_frame(people, noise=0.01, mutate=mutate)
    )
    pk = rep.per_keypoint
    assert pk.loc["left_wrist", "inversion"] == pytest.approx(len(flipped) / len(people))
    assert pk.loc["nose", "inversion"] == 0
    fp = rep.flip_pairs.set_index("left")
    assert fp.loc["left_wrist", "flip_rate"] == pytest.approx(len(flipped) / len(people))
    assert fp.loc["left_hip", "flip_rate"] == 0
    assert rep.errors.loc[["jitter", "inversion", "swap", "miss"], "dap"].idxmax() == "inversion"
    assert rep.errors.loc["inversion", "dap"] > 0.05
    assert any("mirrored" in f for f in rep.findings)


def test_swap_with_other_person():
    people = _scene(40, per_image=2)

    def mutate(i, p, xy):
        if p["obj"] == 0:  # person 0's right ankle lands on person 1's right ankle
            other = people[i + 1]
            xy = xy.copy()
            xy[16] = other["xy"][16]
        return xy

    rep = KeypointEval(n_boot=0).fit(_gt_frame(people), _pred_frame(people, 0.0, mutate=mutate))
    assert rep.per_keypoint.loc["right_ankle", "swap"] == pytest.approx(0.5)
    assert rep.per_keypoint.loc["left_ankle", "swap"] == 0
    assert rep.errors.loc["swap", "count"] == 40


def test_background_and_missed_objects():
    people = _scene(40)
    gt = _gt_frame(people)
    pred = _pred_frame(people, 0.01)
    # drop every 4th person's prediction (missed) and add far-away junk predictions
    pred = pred[~pred.index.isin(pred.index[(pred.index // K) % 4 == 0])]
    junk = pred[pred["object_id"] == "p1"].copy()
    junk["x"] += 5000
    junk["object_id"] = "junk"
    junk["score"] = 0.99
    rep = KeypointEval(n_boot=0).fit(gt, pd.concat([pred, junk]))
    assert rep.metrics["recall50"] == pytest.approx(0.75)
    assert rep.errors.loc["fn", "count"] == len(people) // 4
    assert rep.errors.loc["bkg", "count"] == 40
    assert rep.errors.loc["bkg", "dap"] > 0
    assert rep.errors.loc["fn", "dap"] > 0
    assert rep.errors.loc["score", "dap"] >= rep.errors.loc["bkg", "dap"] - 1e-9
    assert not rep.worst_objects["matched"].iloc[0]


def test_score_oracle_rewards_good_ranking():
    people = _scene(40)
    rng = np.random.default_rng(3)
    noise = rng.uniform(0.0, 0.12, size=len(people))

    def mutate(i, p, xy):
        return p["xy"] + rng.normal(0, noise[i] * np.sqrt(p["area"]), size=xy.shape)

    gt = _gt_frame(people)
    bad = _pred_frame(people, 0.0, mutate=mutate, scores=noise)  # worst poses rank first
    rep = KeypointEval(n_boot=0).fit(gt, bad)
    assert rep.errors.loc["score", "dap"] > 0.02


def test_group_gap_flagged_and_null_not():
    people = _scene(80)

    def mutate(i, p, xy):
        if i % 2 == 0:
            return p["xy"] + np.random.default_rng(i).normal(0, 0.08 * np.sqrt(p["area"]), xy.shape)
        return xy

    gt = _gt_frame(people, group=lambda i, p: "crowd" if i % 2 == 0 else "solo")
    rep = KeypointEval(group_col="grp", n_boot=0, n_perm=500).fit(
        gt, _pred_frame(people, 0.01, mutate=mutate)
    )
    g = rep.groups
    assert bool(g.loc["crowd", "worse"]) and not bool(g.loc["solo", "worse"])
    assert g.loc["crowd", "q_value"] < 0.01
    gt2 = _gt_frame(people, group=lambda i, p: "a" if (i // 2) % 2 else "b")
    rep2 = KeypointEval(group_col="grp", n_boot=0, n_perm=500).fit(gt2, _pred_frame(people, 0.03))
    assert not rep2.groups["worse"].any()


def test_candidate_comparison():
    people = _scene(60)
    gt = _gt_frame(people)
    base = _pred_frame(people, 0.06, seed=1)
    better = _pred_frame(people, 0.02, seed=2)
    rep = KeypointEval(n_boot=100).fit(gt, base, candidate=better)
    c = rep.comparison
    assert c["verdict"] == "candidate_better"
    assert c["ap_diff"] > 0 and c["ap_diff_lo"] > 0 and c["ap_p"] < 0.05
    assert (c["per_keypoint"]["diff"] >= -0.05).all()
    rep2 = KeypointEval(n_boot=100).fit(gt, better, candidate=base)
    assert rep2.comparison["verdict"] == "candidate_worse"
    assert any(f.startswith("ERROR: candidate") for f in rep2.findings)
    same = _pred_frame(people, 0.03, seed=5)
    same2 = _pred_frame(people, 0.03, seed=6)
    rep3 = KeypointEval(n_boot=100).fit(gt, same, candidate=same2)
    assert rep3.comparison["verdict"] == "inconclusive"


def test_occluded_keypoints_and_pck_norm():
    people = _scene(40)

    def mutate(i, p, xy):
        xy = xy.copy()
        occ = p["vis"] == 1
        xy[occ] += 0.3 * np.sqrt(p["area"])
        return xy

    gt = _gt_frame(people)
    gt["head"] = 1e6  # huge normaliser: every keypoint is "correct" for PCK
    rep = KeypointEval(n_boot=0, norm_col="head").fit(gt, _pred_frame(people, 0.0, mutate=mutate))
    assert rep.metrics["pck"] == 1.0
    rep = KeypointEval(n_boot=0).fit(gt, _pred_frame(people, 0.0, mutate=mutate))
    pk = rep.per_keypoint
    assert (pk["pck_visible"] == 1.0).all()
    assert (pk["pck_occluded"].dropna() == 0.0).all()
    assert any("occluded keypoints are much harder" in f for f in rep.findings)


def test_custom_skeleton_requires_sigmas_and_auto_flips():
    rows, prow = [], []
    SKEL = {"head": (0, 0), "neck": (0, 5), "back": (0, 10), "tail": (0, 25)}
    SKEL.update({"l_paw": (-10, 20), "r_paw": (10, 20)})
    for im in range(10):
        for name, (x, y) in SKEL.items():
            rows.append(dict(image_id=im, object_id=0, keypoint=name, x=x, y=y))
            px = -x if name.endswith("paw") else x  # mirrored paws
            prow.append(dict(image_id=im, object_id=0, keypoint=name, x=px, y=y, score=0.9))
    gt, pred = pd.DataFrame(rows), pd.DataFrame(prow)
    with pytest.raises(ValueError, match="sigma"):
        KeypointEval().fit(gt, pred)
    rep = KeypointEval(default_sigma=0.05, n_boot=0).fit(gt, pred)
    assert rep.diagnostics["area_source"] == "keypoint_box"
    assert rep.diagnostics["sigma_defaulted"] == list(SKEL)
    assert rep.flip_pairs[["left", "right"]].values.tolist() == [["l_paw", "r_paw"]]
    assert rep.flip_pairs["flip_rate"].iloc[0] == 1.0
    rep = KeypointEval(sigmas=dict.fromkeys(SKEL, 0.05), flip_pairs=[], n_boot=0)
    rep = rep.fit(gt, pred)
    assert len(rep.flip_pairs) == 0
    assert rep.per_keypoint.loc["l_paw", "miss"] == 1.0


def test_max_dets_ignored_objects_and_validation():
    people = _scene(5)
    gt = _gt_frame(people)
    pred = _pred_frame(people, 0.01)
    extra = pred.copy()
    extra["object_id"] = extra["object_id"] + "x"
    extra["score"] = 0.01
    rep = KeypointEval(max_dets=2, n_boot=0).fit(gt, pd.concat([pred, extra]))
    assert rep.diagnostics["n_pred_dropped_max_dets"] == 10
    # an object with no labelled keypoints is dropped
    blank = gt[gt["object_id"] == 0].copy()
    blank["object_id"] = 9
    blank["v"] = 0
    rep = KeypointEval(n_boot=0).fit(pd.concat([gt, blank]), pred)
    assert rep.diagnostics["n_gt_unlabelled_dropped"] == 5
    assert rep.diagnostics["n_gt"] == 10
    with pytest.raises(ValueError, match="missing columns"):
        KeypointEval().fit(gt.drop(columns="x"), pred)
    with pytest.raises(ValueError, match="duplicate"):
        KeypointEval().fit(pd.concat([gt, gt.head(1)]), pred)
    bad = pred.copy()
    bad.loc[0, "keypoint"] = "tail"
    with pytest.raises(ValueError, match="not in gt"):
        KeypointEval().fit(gt, bad)
    with pytest.raises(ValueError):
        KeypointEval(oks_thresholds=[1.5])
    with pytest.raises(ValueError, match="flip pair"):
        KeypointEval(flip_pairs=[("left_eye", "tail")]).fit(gt, pred)


def test_report_serialises_and_summarises():
    people = _scene(30)
    gt = _gt_frame(people, group=lambda i, p: i % 3)
    rep = KeypointEval(group_col="grp", n_boot=30, n_perm=100).fit(
        gt, _pred_frame(people, 0.04), candidate=_pred_frame(people, 0.03, seed=9)
    )
    s = rep.summary()
    assert "AP=" in s and "PCK@0.1" in s and "candidate - base" in s
    d = json.loads(rep.to_json())
    assert d["metrics"]["ap"] == pytest.approx(rep.ap)
    assert len(d["per_keypoint"]) == K
    assert "KeypointReport(" in repr(rep)


def test_coco_matching_greedy_by_score():
    # two predictions for one person: the higher-scoring worse pose takes the match
    people = _scene(1, per_image=1)
    gt = _gt_frame(people)
    good = _pred_frame(people, 0.0, scores=[0.5])
    worse = _pred_frame(people, 0.03, scores=[0.9])
    worse["object_id"] = "w"
    rep = KeypointEval(n_boot=0).fit(gt, pd.concat([good, worse]))
    # precision 1/2 at the point where recall reaches 1 when the worse pose matches
    assert rep.metrics["ap50"] == pytest.approx(1.0)
    assert rep.per_keypoint["mean_ks"].mean() < 1.0


def test_matches_pycocotools_when_installed():
    pytest.importorskip("pycocotools")
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    rng = np.random.default_rng(7)
    people = _scene(80, per_image=3, size=(20, 200), seed=5)
    flipped = set(rng.choice(len(people), 40, replace=False))
    gt = _gt_frame(people)
    pr = _pred_frame(people, 0.04, mutate=lambda i, p, xy: _flip(xy) if i in flipped else xy)
    dup = _pred_frame(people, 0.08, seed=11)
    dup["object_id"] += "d"
    dup["score"] *= 0.7
    pr = pd.concat([pr, dup[dup["image_id"].isin([f"im{i}" for i in range(0, 80, 2)])]])
    gt.loc[rng.random(len(gt)) < 0.1, "v"] = 0
    iid = {im: i + 1 for i, im in enumerate(sorted(gt.image_id.unique()))}
    anns, dets = [], []
    for n, ((im, _), g) in enumerate(gt.groupby(["image_id", "object_id"])):
        g = g.set_index("keypoint").loc[list(COCO_KEYPOINTS)]
        kp = np.c_[g.x.where(g.v > 0, 0), g.y.where(g.v > 0, 0), g.v].ravel().tolist()
        x, y = g.x.values, g.y.values
        box = [x.min(), y.min(), x.max() - x.min(), y.max() - y.min()]
        anns.append(
            dict(
                id=n + 1,
                image_id=iid[im],
                category_id=1,
                keypoints=kp,
                num_keypoints=int((g.v > 0).sum()),
                area=float(g.area.iloc[0]),
                bbox=box,
                iscrowd=0,
            )
        )
    for (im, _), g in pr.groupby(["image_id", "object_id"]):
        g = g.set_index("keypoint").loc[list(COCO_KEYPOINTS)]
        kp = np.c_[g.x.values, g.y.values, np.ones(K)].ravel().tolist()
        dets.append(
            dict(image_id=iid[im], category_id=1, keypoints=kp, score=float(g.score.iloc[0]))
        )
    with contextlib.redirect_stdout(io.StringIO()):
        c = COCO()
        c.dataset = dict(
            images=[dict(id=i) for i in iid.values()],
            annotations=anns,
            categories=[dict(id=1, name="person")],
        )
        c.createIndex()
        ev = COCOeval(c, c.loadRes(dets), "keypoints")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    m = KeypointEval(n_boot=0).fit(gt, pr).metrics
    mine = [m["ap"], m["ap50"], m["ap75"], m["ap_medium"], m["ap_large"]]
    assert np.allclose(mine, ev.stats[:5], atol=1e-3)
