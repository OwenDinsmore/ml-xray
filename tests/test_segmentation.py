import numpy as np
import pytest

from ml_xray.segmentation import SegmentationEval, boundary_mask


def _square(h, w, top, left, size, cls, base=0):
    m = np.full((h, w), base, dtype=np.int64)
    m[top : top + size, left : left + size] = cls
    return m


def test_perfect_prediction_scores_one():
    gts = [_square(40, 40, 5, 5, 20, 1), _square(40, 40, 10, 10, 15, 2)]
    rep = SegmentationEval(n_boot=50).fit(gts, [g.copy() for g in gts]).report()
    assert rep.summary["miou"] == pytest.approx(1.0)
    assert rep.summary["pixel_acc"] == pytest.approx(1.0)
    assert np.allclose(rep.by_class["iou"], 1.0)
    assert np.allclose(rep.by_class["boundary_f1"], 1.0)
    assert rep.confused_pairs.empty
    assert rep.summary["miou_ci"] == pytest.approx((1.0, 1.0))


def test_iou_dice_match_hand_computation():
    gt = np.zeros((10, 10), int)
    gt[:, :5] = 1
    pred = np.zeros((10, 10), int)
    pred[:, :4] = 1
    rep = SegmentationEval(n_boot=0, num_classes=2).fit([gt], [pred]).report()
    # class 1: tp=40, gt=50, pred=40 -> IoU 40/50, Dice 80/90
    assert rep.by_class.loc["1", "iou"] == pytest.approx(0.8)
    assert rep.by_class.loc["1", "dice"] == pytest.approx(80 / 90)
    # class 0: tp=50, gt=50, pred=60 -> IoU 50/60
    assert rep.by_class.loc["0", "iou"] == pytest.approx(50 / 60)
    assert rep.summary["miou"] == pytest.approx((0.8 + 50 / 60) / 2)
    assert rep.summary["pixel_acc"] == pytest.approx(0.9)
    assert rep.summary["fwiou"] == pytest.approx(0.5 * 0.8 + 0.5 * 50 / 60)
    assert rep.confusion.loc["1", "0"] == pytest.approx(0.2)
    assert rep.confused_pairs.iloc[0][["true", "pred"]].tolist() == ["1", "0"]


def test_matches_sklearn_confusion_based_iou():
    from sklearn.metrics import jaccard_score

    rng = np.random.default_rng(0)
    gts = [rng.integers(0, 4, (16, 16)) for _ in range(5)]
    preds = [np.where(rng.random((16, 16)) < 0.7, g, rng.integers(0, 4, (16, 16))) for g in gts]
    rep = SegmentationEval(n_boot=0).fit(gts, preds).report()
    ref = jaccard_score(
        np.concatenate([g.ravel() for g in gts]),
        np.concatenate([p.ravel() for p in preds]),
        average=None,
    )
    assert np.allclose(rep.by_class["iou"].to_numpy(), ref)


def test_ignore_index_excluded():
    gt = _square(20, 20, 0, 0, 10, 1)
    gt[15:, :] = 255
    pred = gt.copy()
    pred[15:, :] = 1  # predictions on ignored pixels must not count
    pred[pred == 255] = 0
    rep = SegmentationEval(n_boot=0).fit([gt], [pred]).report()
    assert rep.summary["n_ignored"] == 100
    assert rep.summary["n_pixels"] == 300
    assert rep.summary["miou"] == pytest.approx(1.0)


def test_boundary_f1_detects_shifted_edges_but_tolerance_forgives():
    gt = _square(60, 60, 10, 10, 30, 1)
    pred = _square(60, 60, 13, 13, 30, 1)  # shifted 3px
    tight = SegmentationEval(n_boot=0, boundary_tolerance=1).fit([gt], [pred]).report()
    loose = SegmentationEval(n_boot=0, boundary_tolerance=5).fit([gt], [pred]).report()
    assert tight.by_class.loc["1", "boundary_f1"] < 0.5
    assert loose.by_class.loc["1", "boundary_f1"] == pytest.approx(1.0)
    assert tight.by_class.loc["1", "iou"] == loose.by_class.loc["1", "iou"]


def test_boundary_mask_ring():
    m = np.zeros((7, 7), bool)
    m[1:6, 1:6] = True
    b = boundary_mask(m)
    assert b.sum() == 16 and not b[3, 3]
    assert not boundary_mask(np.zeros((3, 3), bool)).any()


def test_missed_and_hallucinated_images():
    gts, preds = [], []
    for i in range(10):
        g = _square(30, 30, 5, 5, 8, 1)
        p = g.copy() if i >= 3 else np.zeros_like(g)  # class 1 missed in 3/10
        gts.append(g)
        preds.append(p)
    for _ in range(5):
        g = np.zeros((30, 30), int)
        p = _square(30, 30, 0, 0, 3, 2)  # class 2 hallucinated
        gts.append(g)
        preds.append(p)
    rep = SegmentationEval(n_boot=0, num_classes=3).fit(gts, preds).report()
    assert rep.by_class.loc["1", "missed_image_rate"] == pytest.approx(0.3)
    assert rep.by_class.loc["2", "hallucinated_image_rate"] == pytest.approx(5 / 15)
    kinds = {(f["kind"], f["class"]) for f in rep.findings}
    assert ("missed_images", "1") in kinds
    assert ("hallucinated_images", "2") in kinds
    assert rep.per_image.loc[0, "n_missed_classes"] == 1


def test_small_component_recall_gap():
    gts, preds = [], []
    for _ in range(6):
        g = np.zeros((200, 200), int)
        g[10:110, 10:110] = 1  # large (10000 px)
        g[150:154, 150:154] = 1  # small (16 px)
        g[150:154, 170:174] = 1  # small
        p = np.zeros_like(g)
        p[10:110, 10:110] = 1  # only the big blob
        gts.append(g)
        preds.append(p)
    rep = SegmentationEval(n_boot=0).fit(gts, preds).report()
    assert rep.by_class.loc["1", "small_recall"] == 0.0
    assert rep.by_class.loc["1", "large_recall"] == 1.0
    comp = rep.components.set_index(["class", "size"])
    assert comp.loc[("1", "small"), "n_components"] == 12
    assert any(f["kind"] == "small_object_miss" for f in rep.findings)


def test_bootstrap_ci_and_weak_class():
    rng = np.random.default_rng(1)
    gts, preds = [], []
    for _ in range(20):
        g = np.zeros((40, 40), int)
        g[:20] = 1
        g[20:, :20] = 2
        p = g.copy()
        noise = rng.random(g.shape) < 0.6
        p[(g == 2) & noise] = 0  # class 2 is bad
        gts.append(g)
        preds.append(p)
    rep = SegmentationEval(n_boot=200, seed=0).fit(gts, preds).report()
    lo, hi = rep.summary["miou_ci"]
    assert lo <= rep.summary["miou"] <= hi
    r = rep.by_class.loc["2"]
    assert r["iou_lo"] <= r["iou"] <= r["iou_hi"]
    assert ("weak_class", "2") in {(f["kind"], f["class"]) for f in rep.findings}
    again = SegmentationEval(n_boot=200, seed=0).fit(gts, preds).report()
    assert again.summary["miou_ci"] == rep.summary["miou_ci"]


def test_worst_images_and_ids():
    gts = [_square(20, 20, 2, 2, 10, 1) for _ in range(3)]
    preds = [gts[0].copy(), np.zeros((20, 20), int), gts[2].copy()]
    rep = SegmentationEval(n_boot=0, worst_k=1).fit(gts, preds, image_ids=["a", "b", "c"]).report()
    assert rep.worst_images.index.tolist() == ["b"]


def test_markdown_and_dict_serialise():
    import json

    gts = [_square(20, 20, 2, 2, 10, 1)]
    rep = (
        SegmentationEval(n_boot=10, class_names=["bg", "car"])
        .fit(gts, [np.zeros((20, 20), int)])
        .report()
    )
    md = rep.to_markdown()
    assert "| car |" in md and "mIoU" in md
    json.dumps(rep.to_dict())


def test_3d_array_input_and_float_ids():
    gts = np.stack([_square(10, 10, 0, 0, 5, 1)] * 2).astype(float)
    rep = SegmentationEval(n_boot=0).fit(gts, gts.copy()).report()
    assert rep.summary["n_images"] == 2


@pytest.mark.parametrize(
    "gt,pred,msg",
    [
        ([np.zeros((3, 3), int)], [np.zeros((3, 4), int)], "shape"),
        ([np.zeros((3, 3), int)], [], "predictions"),
        ([np.full((3, 3), 0.5)], [np.zeros((3, 3), int)], "integer"),
        ([np.full((3, 3), -1)], [np.zeros((3, 3), int)], "negative"),
        ([np.zeros(3, int)], [np.zeros(3, int)], "2-D"),
    ],
)
def test_input_validation(gt, pred, msg):
    with pytest.raises(ValueError, match=msg):
        SegmentationEval(n_boot=0).fit(gt, pred)


def test_num_classes_too_small_and_names_mismatch():
    g = [np.full((3, 3), 2)]
    with pytest.raises(ValueError, match="num_classes"):
        SegmentationEval(num_classes=2).fit(g, g)
    with pytest.raises(ValueError, match="class_names"):
        SegmentationEval(class_names=["a"]).fit(g, g)
    with pytest.raises(RuntimeError):
        SegmentationEval().report()
