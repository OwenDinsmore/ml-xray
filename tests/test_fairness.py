"""Tests for ml_xray.fairness (group fairness audit)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ml_xray.fairness import FairnessAudit, FairnessReport, audit, fairness_section


def _block(tp, fn, fp, tn):
    """y_true / y_pred arrays with the given confusion counts."""
    y = [1] * tp + [1] * fn + [0] * fp + [0] * tn
    p = [1] * tp + [0] * fn + [1] * fp + [0] * tn
    return y, p


def _two_groups(a=(80, 20, 10, 90), b=(40, 60, 10, 90), names=("A", "B")):
    ya, pa = _block(*a)
    yb, pb = _block(*b)
    y = np.array(ya + yb)
    p = np.array(pa + pb)
    g = pd.Series([names[0]] * len(ya) + [names[1]] * len(yb), name="sex")
    return y, p, g


def test_group_rates_are_exact():
    y, p, g = _two_groups()
    rep = FairnessAudit().fit(y, p, g)
    a, b = rep.groups
    assert (a.group, b.group) == ("A", "B")
    assert a.selection_rate == pytest.approx(0.45)
    assert a.tpr == pytest.approx(0.8)
    assert a.fpr == pytest.approx(0.1)
    assert a.ppv == pytest.approx(80 / 90)
    assert a.accuracy == pytest.approx(0.85)
    assert b.selection_rate == pytest.approx(0.25)
    assert b.tpr == pytest.approx(0.4)
    assert a.base_rate == b.base_rate == pytest.approx(0.5)
    lo, hi = a.ci["tpr"]
    assert lo < 0.8 < hi and hi - lo < 0.2


def test_summary_metrics_and_flags():
    y, p, g = _two_groups()
    rep = FairnessAudit().fit(y, p, g)
    m = rep.summary_metrics["sex"]
    assert m["demographic_parity_difference"] == pytest.approx(0.2)
    assert m["demographic_parity_ratio"] == pytest.approx(0.25 / 0.45)
    assert m["equal_opportunity_difference"] == pytest.approx(0.4)
    assert m["equalized_odds_difference"] == pytest.approx(0.4)  # FPR equal
    flagged = {(d.attribute, d.rate) for d in rep.flagged}
    assert ("sex", "selection_rate") in flagged
    assert ("sex", "tpr") in flagged
    assert ("sex", "fpr") not in flagged
    assert not rep  # falsy when anything is flagged
    sel = next(d for d in rep.disparities if d.rate == "selection_rate")
    expected_p = stats.fisher_exact([[90, 110], [50, 150]])[1]
    assert sel.p_value == pytest.approx(expected_p)
    assert sel.min_group == "B" and sel.max_group == "A"
    msgs = [f["message"] for f in rep.findings if f["severity"] == "WARN"]
    assert any("tpr" in msg and "'B'" in msg for msg in msgs)


def test_fair_model_has_no_flags():
    y, p, g = _two_groups(b=(80, 20, 10, 90))
    rep = FairnessAudit().fit(y, p, g)
    assert rep.flagged == []
    assert bool(rep)
    assert rep.summary_metrics["sex"]["demographic_parity_ratio"] == pytest.approx(1.0)
    assert all(f["severity"] != "WARN" for f in rep.findings)
    assert "No group disparities" in rep.summary() or rep.findings


def test_random_noise_with_equal_rates_rarely_flags():
    rng = np.random.default_rng(0)
    flagged = 0
    for _ in range(20):
        n = 1200
        y = rng.random(n) < 0.3
        p = np.where(y, rng.random(n) < 0.7, rng.random(n) < 0.15)
        g = rng.choice(["a", "b", "c", "d"], size=n)
        rep = FairnessAudit().fit(y.astype(int), p.astype(int), g)
        flagged += len(rep.flagged)
    assert flagged <= 1


def test_large_but_insignificant_gap_is_not_flagged():
    # 6/30 vs 12/30 selected: ratio 0.5 but tiny groups -> not significant
    ya, pa = _block(6, 9, 0, 15)
    yb, pb = _block(12, 3, 0, 15)
    rep = FairnessAudit().fit(ya + yb, pa + pb, ["x"] * 30 + ["y"] * 30)
    sel = next(d for d in rep.disparities if d.rate == "selection_rate")
    assert sel.ratio == pytest.approx(0.5)
    assert not sel.significant and not sel.flagged


def test_small_groups_listed_but_not_tested():
    y, p, g = _two_groups()
    y = np.r_[y, [1, 0, 1, 0, 1]]
    p = np.r_[p, [0, 0, 0, 0, 0]]
    g = pd.concat([g, pd.Series(["C"] * 5, name="sex")], ignore_index=True)
    rep = FairnessAudit(min_support=30).fit(y, p, g)
    c = next(x for x in rep.groups if x.group == "C")
    assert not c.tested
    assert all(d.min_group != "C" for d in rep.disparities)
    assert any("min_support" in f["message"] and "'C'" in f["message"] for f in rep.findings)
    frame = rep.to_frame()
    assert frame.loc[frame.group == "C", "tested"].item() is False


def test_unequal_base_rates_note():
    y, p, g = _two_groups(a=(150, 30, 5, 15), b=(20, 5, 10, 165))
    rep = FairnessAudit().fit(y, p, g)
    assert rep.base_rate_p["sex"] < 1e-6
    info = [f for f in rep.findings if f["rate"] == "base_rate"]
    assert len(info) == 1 and "cannot" in info[0]["message"]


def test_reference_choices():
    y, p, g = _two_groups(a=(40, 60, 10, 90), b=(160, 40, 20, 180))  # B larger, selects more
    assert FairnessAudit().fit(y, p, g).reference["sex"] == "B"
    assert FairnessAudit(reference="best").fit(y, p, g).reference["sex"] == "B"
    rep = FairnessAudit(reference={"sex": "A"}).fit(y, p, g)
    assert rep.reference["sex"] == "A"
    frame = rep.to_frame().set_index("group")
    assert frame.loc["A", "selection_rate_diff"] == pytest.approx(0.0)
    assert frame.loc["B", "selection_rate_diff"] == pytest.approx(0.45 - 0.25)
    assert frame.loc["B", "selection_rate_ratio"] == pytest.approx(0.45 / 0.25)
    with pytest.raises(ValueError, match="not found"):
        FairnessAudit(reference={"sex": "Z"}).fit(y, p, g)


def test_multiple_attributes_and_intersections():
    rng = np.random.default_rng(1)
    n = 2000
    sex = rng.choice(["F", "M"], n)
    age = rng.choice(["young", "old"], n)
    y = (rng.random(n) < 0.4).astype(int)
    # the model misses positives only among old women
    miss = (sex == "F") & (age == "old") & (rng.random(n) < 0.6)
    p = np.where(miss, 0, y)
    df = pd.DataFrame({"sex": sex, "age": age})
    rep = FairnessAudit(intersectional=True).fit(y, p, df)
    assert set(rep.summary_metrics) == {"sex", "age", "sex & age"}
    inter = next(d for d in rep.flagged if d.attribute == "sex & age" and d.rate == "tpr")
    assert inter.min_group == "F & old"
    plain = FairnessAudit().fit(y, p, df)
    assert "sex & age" not in plain.summary_metrics


def test_string_labels_and_pos_label():
    y, p, g = _two_groups()
    ys = np.where(y == 1, "yes", "no")
    ps = np.where(p == 1, "yes", "no")
    rep = FairnessAudit().fit(ys, ps, g)
    assert rep.pos_label == "yes"
    assert rep.groups[0].tpr == pytest.approx(0.8)
    flipped = FairnessAudit(pos_label="no").fit(ys, ps, g)
    assert flipped.groups[0].selection_rate == pytest.approx(0.55)
    with pytest.raises(ValueError, match="pos_label"):
        FairnessAudit(pos_label="maybe").fit(ys, ps, g)


def test_missing_sensitive_values_become_a_group():
    y, p, g = _two_groups()
    g = g.astype(object)
    g.iloc[:40] = None
    rep = FairnessAudit().fit(y, p, g)
    assert "<missing>" in {x.group for x in rep.groups}


def test_probabilities_add_calibration_and_auc():
    rng = np.random.default_rng(3)
    n = 1500
    g = rng.choice(["A", "B"], n)
    y = (rng.random(n) < 0.3).astype(int)
    score = np.clip(0.3 + 0.4 * (y - 0.3) + rng.normal(0, 0.1, n), 0, 1)
    score = np.where(g == "B", np.clip(score + 0.25, 0, 1), score)  # B over-scored
    p = (score >= 0.5).astype(int)
    rep = FairnessAudit().fit(y, p, g, y_proba=np.c_[1 - score, score])
    b = next(x for x in rep.groups if x.group == "B")
    a = next(x for x in rep.groups if x.group == "A")
    assert b.mean_proba > b.base_rate + 0.2
    assert 0.9 < a.auc <= 1.0
    calib = [f for f in rep.findings if f["rate"] == "calibration"]
    assert [f["attribute"] for f in calib] == ["group"] and "'B'" in calib[0]["message"]
    assert {"mean_proba", "auc"} <= set(rep.to_frame().columns)


def test_input_validation():
    y, p, g = _two_groups()
    with pytest.raises(ValueError, match="binary"):
        FairnessAudit().fit([0, 1, 2], [0, 1, 1], ["a", "b", "c"])
    with pytest.raises(ValueError, match="rows"):
        FairnessAudit().fit(y, p[:-1], g)
    with pytest.raises(ValueError, match="rows"):
        FairnessAudit().fit(y, p, g[:-1])
    with pytest.raises(ValueError, match="missing"):
        FairnessAudit().fit([1, None], [1, 0], ["a", "b"])
    with pytest.raises(ValueError, match="probabilities"):
        FairnessAudit().fit(y, p, g, y_proba=np.full(len(y), 1.5))
    with pytest.raises(ValueError, match="empty"):
        FairnessAudit().fit([], [], [])
    with pytest.raises(ValueError, match="reference"):
        FairnessAudit(reference="smallest")
    with pytest.raises(ValueError, match="ratio_threshold"):
        FairnessAudit(ratio_threshold=1.5)


def test_single_group_has_no_disparities():
    y, p, _ = _two_groups()
    rep = FairnessAudit().fit(y, p, ["all"] * len(y))
    assert rep.disparities == []
    assert np.isnan(rep.summary_metrics["group"]["demographic_parity_ratio"])
    assert bool(rep)


def test_serialisation_and_html():
    y, p, g = _two_groups(names=("<script>x</script>", "B"))
    rep = audit(y, p, g)
    assert isinstance(rep, FairnessReport)
    d = rep.to_dict()
    json.dumps(d)  # JSON-safe (NaN -> None, numpy -> python)
    assert d["summary_metrics"]["sex"]["demographic_parity_difference"] == pytest.approx(0.2)
    html = rep.to_html()
    assert "Fairness audit" in html and "<script>x</script>" not in html
    assert "&lt;script&gt;" in html
    assert 'class="neg"' in html  # worst group highlighted
    section = fairness_section(rep)
    assert section.startswith("<h2>Fairness audit</h2>")
    disp = rep.disparity_frame()
    assert {"attribute", "rate", "difference", "ratio", "p_value", "flagged"} <= set(disp.columns)


def test_to_html_writes_file(tmp_path):
    y, p, g = _two_groups()
    out = tmp_path / "fair.html"
    FairnessAudit().fit(y, p, g).to_html(str(out))
    assert out.read_text(encoding="utf-8").lstrip().lower().startswith("<!doctype html")
