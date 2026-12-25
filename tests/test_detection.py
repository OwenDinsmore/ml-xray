"""Tests for ml_xray.detection."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml_xray.detection import DetectionEval, average_precision, box_iou

GT_COLS = ["image_id", "label", "x1", "y1", "x2", "y2"]
PRED_COLS = ["image_id", "label", "score", "x1", "y1", "x2", "y2"]


def _gt(rows):
    return pd.DataFrame(rows, columns=GT_COLS)


def _pred(rows):
    return pd.DataFrame(rows, columns=PRED_COLS)


def _scene(n_images=200, seed=0, jitter=0.05, bad_class_jitter=None, miss=0.15, n_bkg=2):
    rng = np.random.default_rng(seed)
    gts, preds = [], []
    for im in range(n_images):
        for _ in range(rng.integers(1, 5)):
            lab = rng.choice(["car", "person", "dog"])
            w = rng.uniform(20, 150)
            x, y = rng.uniform(0, 400, 2)
            gts.append((im, lab, x, y, x + w, y + w))
            if rng.random() > miss:
                j = bad_class_jitter if (bad_class_jitter and lab == "dog") else jitter
                dx, dy = rng.normal(0, j * w, 2)
                preds.append((im, lab, rng.beta(5, 2), x + dx, y + dy, x + w + dx, y + w + dy))
        for _ in range(rng.integers(0, n_bkg + 1)):
            x, y = rng.uniform(600, 900, 2)
            preds.append(
                (im, rng.choice(["car", "person", "dog"]), rng.beta(2, 5), x, y, x + 30, y + 30)
            )
    return _gt(gts), _pred(preds)


def test_box_iou_known_values():
    a = [[0, 0, 10, 10]]
    b = [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30], [0, 0, 0, 0]]
    np.testing.assert_allclose(box_iou(a, b), [[1.0, 50 / 150, 0.0, 0.0]])
    assert box_iou(np.zeros((0, 4)), b).shape == (0, 4)


def test_average_precision_hand_computed():
    # 2 objects; ranked TP, FP, TP -> precision 1, .5, .667 at recall .5, .5, 1
    scores, tp = [0.9, 0.8, 0.7], [1, 0, 1]
    assert average_precision(scores, tp, 2, method="voc") == pytest.approx(0.5 + 0.5 * 2 / 3)
    assert average_precision(scores, tp, 2, method="coco") == pytest.approx(
        (51 * 1.0 + 50 * 2 / 3) / 101
    )
    # input order must not matter (sorted by score internally)
    assert average_precision([0.7, 0.9, 0.8], [1, 1, 0], 2, method="voc") == pytest.approx(
        0.5 + 0.5 * 2 / 3
    )
    assert np.isnan(average_precision([0.5], [0], 0))
    assert average_precision([], [], 3) == 0.0
    # weights equal duplication
    assert average_precision(scores, tp, 4, weights=[2, 2, 2]) == pytest.approx(
        average_precision([0.9, 0.9, 0.8, 0.8, 0.7, 0.7], [1, 1, 0, 0, 1, 1], 4)
    )


def test_perfect_detector_scores_one_with_no_errors():
    g, _ = _scene(n_images=40, seed=1)
    p = g.assign(score=np.linspace(1, 0.5, len(g)))[PRED_COLS]
    r = DetectionEval(n_boot=20).fit(g, p)
    assert r.map == pytest.approx(1.0)
    assert r.map50 == pytest.approx(1.0)
    assert r.errors["n_fp"] == 0 and r.errors["n_fn"] == 0
    assert all(v == 0 for v in r.errors["counts"].values())
    assert r.findings == []
    assert (r.worst_images["errors"] == 0).all()


def test_greedy_matching_dupes_and_higher_score_wins():
    g = _gt([(0, "a", 0, 0, 10, 10)])
    p = _pred(
        [
            (0, "a", 0.6, 0, 0, 10, 10),  # exact box but lower score -> dupe
            (0, "a", 0.9, 1, 0, 11, 10),  # IoU 0.82, higher score -> TP
        ]
    )
    r = DetectionEval(n_boot=0, area_ranges={}).fit(g, p)
    assert r.errors["n_tp"] == 1
    assert r.errors["counts"]["dupe"] == 1
    assert r.per_class.loc["a", "ap50"] == pytest.approx(1.0)
    assert r.errors["dap"]["dupe"] == pytest.approx(0.0)  # dupe ranked after the TP


def test_each_error_type_is_classified():
    g = _gt(
        [
            (0, "a", 0, 0, 10, 10),
            (0, "b", 100, 100, 110, 110),
            (0, "a", 200, 200, 210, 210),
            (0, "b", 300, 300, 310, 310),
            (0, "a", 400, 400, 410, 410),  # never detected -> missed
        ]
    )
    p = _pred(
        [
            (0, "a", 0.95, 0, 0, 10, 10),  # TP
            (0, "a", 0.9, 0, 0, 10, 10),  # dupe
            (0, "a", 0.85, 100, 100, 110, 110),  # cls: right box, b object
            (0, "a", 0.8, 205, 200, 215, 210),  # loc: IoU 1/3
            (0, "a", 0.75, 305, 300, 315, 310),  # both: other class, IoU 1/3
            (0, "a", 0.7, 600, 600, 610, 610),  # bkg
        ]
    )
    r = DetectionEval(n_boot=0, area_ranges={}).fit(g, p)
    c = r.errors["counts"]
    # 'both' does not explain its object (TIDE), so b@300 is missed as well as a@400
    assert c == {"cls": 1, "loc": 1, "both": 1, "dupe": 1, "bkg": 1, "missed": 2}
    assert r.error_counts.loc["a", "missed"] == 1
    assert r.error_counts.loc["b", "missed"] == 1
    assert list(r.confusions.iloc[0][["predicted", "actual", "count"]]) == ["a", "b", 1]
    # every oracle fix helps (or is neutral); fixing loc snaps the box -> TP
    assert all(v >= -1e-12 for v in r.errors["dap"].values())
    assert r.errors["dap"]["loc"] > 0
    assert r.errors["dap"]["cls"] > 0  # class b gets its TP
    # FPs all rank below the only class-a TP, so removing them cannot help
    assert r.errors["dap_fp"] == pytest.approx(0.0) and r.errors["dap_fn"] > 0
    assert r.diagnostics["ap50_check"] == pytest.approx(r.map50)


def test_missed_oracle_matches_reduced_ground_truth():
    g = _gt([(0, "a", 0, 0, 10, 10), (1, "a", 0, 0, 10, 10)])
    p = _pred([(0, "a", 0.9, 0, 0, 10, 10)])
    r = DetectionEval(n_boot=0, area_ranges={}).fit(g, p)
    assert r.map50 == pytest.approx(51 / 101)  # recall stops at 0.5
    assert r.errors["counts"]["missed"] == 1
    assert r.map50 + r.errors["dap"]["missed"] == pytest.approx(1.0)


def test_ignore_regions_absorb_detections():
    g = pd.DataFrame(
        [(0, "a", 0, 0, 10, 10, False), (0, "a", 50, 50, 150, 150, True)],
        columns=GT_COLS + ["crowd"],
    )
    p = _pred(
        [
            (0, "a", 0.9, 60, 60, 140, 140),
            (0, "a", 0.8, 55, 55, 145, 145),
            (0, "a", 0.7, 0, 0, 10, 10),
        ]
    )
    r = DetectionEval(n_boot=0, area_ranges={}, ignore_col="crowd").fit(g, p)
    assert r.map50 == pytest.approx(1.0)  # crowd hits are neither TP nor FP
    assert r.errors["n_fp"] == 0
    assert r.diagnostics["n_gt"] == 1 and r.diagnostics["n_ignore_regions"] == 1
    without = DetectionEval(n_boot=0, area_ranges={}).fit(g.drop(columns="crowd"), p)
    assert without.errors["n_tp"] == 2 and without.errors["n_fp"] == 1


def test_size_breakdown_ignores_out_of_range_objects():
    g = _gt([(0, "a", 0, 0, 10, 10), (0, "a", 100, 100, 300, 300)])
    p = _pred([(0, "a", 0.9, 100, 100, 300, 300)])  # finds only the large object
    r = DetectionEval(n_boot=0).fit(g, p)
    assert r.by_size.loc["large", "ap"] == pytest.approx(1.0)
    assert r.by_size.loc["small", "ap"] == pytest.approx(0.0)
    assert np.isnan(r.by_size.loc["medium", "ap"])
    assert r.by_size.loc["small", "n_gt"] == 1


def test_xywh_and_sequence_boxes_match_xyxy():
    g, p = _scene(n_images=30, seed=3)
    base = DetectionEval(n_boot=0).fit(g, p)

    def to_xywh(df):
        df = df.copy()
        df["x2"] -= df["x1"]
        df["y2"] -= df["y1"]
        return df

    r = DetectionEval(n_boot=0, box_format="xywh").fit(to_xywh(g), to_xywh(p))
    assert r.map == pytest.approx(base.map)

    def to_seq(df):
        df = df.copy()
        df["bbox"] = df[["x1", "y1", "x2", "y2"]].values.tolist()
        return df.drop(columns=["x1", "y1", "x2", "y2"])

    r2 = DetectionEval(n_boot=0, box_cols="bbox").fit(to_seq(g), to_seq(p).to_dict("records"))
    assert r2.map == pytest.approx(base.map)


def test_max_dets_truncates_lowest_scores():
    g = _gt([(0, "a", 0, 0, 10, 10)])
    p = _pred([(0, "a", 0.1, 0, 0, 10, 10)] + [(0, "a", 0.5, 500, 500, 510, 510)] * 3)
    r = DetectionEval(n_boot=0, max_dets=3, area_ranges={}).fit(g, p)
    assert r.diagnostics["n_pred_dropped_max_dets"] == 1
    assert r.map50 == 0.0
    assert any("dropped" in f for f in r.findings)
    assert DetectionEval(n_boot=0, max_dets=None, area_ranges={}).fit(g, p).map50 > 0


def test_poor_localisation_class_is_flagged_with_ci():
    g, p = _scene(n_images=250, seed=4, bad_class_jitter=0.3)
    r = DetectionEval(n_boot=100, random_state=0).fit(g, p)
    pc = r.per_class
    assert pc["ap50"].idxmin() == "dog"
    assert (pc["ap50_lo"] <= pc["ap50"]).all() and (pc["ap50"] <= pc["ap50_hi"]).all()
    assert r.metrics["map_lo"] <= r.map <= r.metrics["map_hi"]
    assert any("class dog is significantly below" in f for f in r.findings)
    assert r.errors["largest"] == "loc"
    assert r.error_counts["loc"].idxmax() == "dog"
    again = DetectionEval(n_boot=100, random_state=0).fit(g, p)
    assert again.metrics == r.metrics  # deterministic


def test_bootstrap_interval_coverage_on_simulated_population():
    truth = DetectionEval(n_boot=0, area_ranges={}).fit(*_scene(n_images=6000, seed=99)).map50
    hits = 0
    for s in range(12):
        m = DetectionEval(n_boot=100, area_ranges={}, random_state=s).fit(
            *_scene(n_images=120, seed=s)
        )
        hits += m.metrics["map50_lo"] <= truth <= m.metrics["map50_hi"]
    assert hits >= 9


def test_label_mismatch_and_constant_scores_warn():
    g = _gt([(0, "cat", 0, 0, 10, 10)])
    p = _pred([(0, "Cat", 0.5, 0, 0, 10, 10), (0, "cat", 0.5, 0, 0, 10, 10)])
    r = DetectionEval(n_boot=0, area_ranges={}).fit(g, p)
    assert "Cat" in r.labels and np.isnan(r.per_class.loc["Cat", "ap50"])
    assert r.map50 == pytest.approx(1.0)  # classes without ground truth are excluded
    assert any("no ground truth" in f for f in r.findings)
    assert any("same score" in f for f in r.findings)


def test_images_without_objects_and_worst_images():
    g = _gt([(0, "a", 0, 0, 10, 10)])
    p = _pred([(0, "a", 0.9, 0, 0, 10, 10), (7, "a", 0.95, 0, 0, 10, 10)])
    r = DetectionEval(n_boot=0, area_ranges={}).fit(g, p)
    assert r.diagnostics["n_images"] == 2
    assert r.errors["counts"]["bkg"] == 1
    top = r.worst_images.iloc[0]
    assert top["image_id"] == 7 and top["fp"] == 1


def test_pr_curve_and_serialisation():
    g, p = _scene(n_images=50, seed=5)
    r = DetectionEval(n_boot=10).fit(g, p)
    curve = r.pr_curve("car")
    assert list(curve.columns) == ["score", "precision", "recall", "tp"]
    assert curve["score"].is_monotonic_decreasing
    assert curve["recall"].is_monotonic_increasing
    with pytest.raises(KeyError):
        r.pr_curve("zebra")
    payload = json.loads(r.to_json())
    assert payload["metrics"]["map"] == pytest.approx(r.map)
    assert {row["label"] for row in payload["per_class"]} == {"car", "dog", "person"}
    text = r.summary()
    assert "AP50=" in text and "by size" in text
    assert "DetectionReport(" in repr(r)


def test_input_validation():
    g = _gt([(0, "a", 0, 0, 10, 10)])
    with pytest.raises(ValueError, match="missing columns"):
        DetectionEval().fit(g, g)  # no score column
    with pytest.raises(ValueError, match="negative width"):
        DetectionEval().fit(_gt([(0, "a", 10, 0, 0, 10)]), _pred([]))
    with pytest.raises(ValueError, match="non-finite"):
        DetectionEval().fit(g, _pred([(0, "a", np.nan, 0, 0, 10, 10)]))
    with pytest.raises(ValueError, match="no boxes"):
        DetectionEval().fit(_gt([]), _pred([]))
    with pytest.raises(ValueError):
        DetectionEval(method="pascal")
    with pytest.raises(ValueError):
        DetectionEval(iou_thresholds=[1.5])
    with pytest.raises(ValueError):
        DetectionEval(box_format="cxcywh")
    # no detections at all: AP 0, everything missed
    r = DetectionEval(n_boot=5, area_ranges={}).fit(g, _pred([]))
    assert r.map50 == 0.0 and r.errors["counts"]["missed"] == 1
