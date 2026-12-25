"""Tests for ``ml_xray.spans`` (entity-level NER evaluation)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml_xray.spans import (
    ERROR_CATEGORIES,
    MATCH_MODES,
    Span,
    SpanEvaluation,
    tags_to_spans,
    validate_tags,
)


def _spans(tags, **kw):
    return [(s.start, s.end, s.type) for s in tags_to_spans(tags, **kw)]


# --------------------------------------------------------------------------- #
# decoding
# --------------------------------------------------------------------------- #


def test_bio_decoding_basic():
    tags = ["B-PER", "I-PER", "O", "B-LOC", "B-LOC", "I-LOC", "O"]
    assert _spans(tags) == [(0, 2, "PER"), (3, 4, "LOC"), (4, 6, "LOC")]


def test_lenient_matches_conlleval_repairs():
    # orphan I- starts a chunk; type change splits a chunk (conlleval behaviour)
    tags = ["I-PER", "I-PER", "I-LOC", "O", "I-ORG"]
    assert _spans(tags) == [(0, 2, "PER"), (2, 3, "LOC"), (4, 5, "ORG")]
    # B-X I-Y -> two chunks
    assert _spans(["B-PER", "I-LOC"]) == [(0, 1, "PER"), (1, 2, "LOC")]


def test_strict_bio_drops_orphans():
    tags = ["I-PER", "I-PER", "O", "B-LOC", "I-LOC", "I-ORG"]
    assert _spans(tags, decode="strict") == [(3, 5, "LOC")]


def test_bioes_decoding_and_strict():
    tags = ["S-PER", "B-LOC", "I-LOC", "E-LOC", "O", "B-ORG", "I-ORG", "O", "E-MISC"]
    assert _spans(tags, scheme="BIOES") == [
        (0, 1, "PER"),
        (1, 4, "LOC"),
        (5, 7, "ORG"),
        (8, 9, "MISC"),
    ]
    # strict: unclosed B-ORG I-ORG and orphan E-MISC dropped
    assert _spans(tags, scheme="BIOES", decode="strict") == [(0, 1, "PER"), (1, 4, "LOC")]


def test_bilou_and_iobes_aliases():
    tags = ["U-PER", "B-LOC", "L-LOC"]
    assert _spans(tags, scheme="BILOU") == [(0, 1, "PER"), (1, 3, "LOC")]
    assert _spans(["S-PER"], scheme="IOBES") == [(0, 1, "PER")]


def test_iob1_decoding():
    # IOB1: I- starts entities, B- only separates adjacent same-type entities
    tags = ["I-PER", "I-PER", "B-PER", "O", "I-LOC"]
    assert _spans(tags, scheme="IOB1") == [(0, 2, "PER"), (2, 3, "PER"), (4, 5, "LOC")]
    assert sum(validate_tags(tags, "IOB1").values()) == 0
    assert validate_tags(["B-PER", "O"], "IOB1")["bad_begin"] == 1


def test_validate_tags_counts():
    c = validate_tags(["I-PER", "O", "B-LOC", "I-ORG", "E-LOC"], "BIO")
    assert c["orphan_inside"] == 2  # I-PER after O, I-ORG after B-LOC
    assert c["wrong_prefix"] == 1  # E- not in BIO
    c = validate_tags(["B-PER", "O", "S-LOC", "I-LOC", "E-LOC"], "BIOES")
    assert c["unclosed"] == 1  # B-PER not continued
    assert c["orphan_inside"] == 1  # I-LOC after S-LOC; E-LOC then continues it
    assert sum(validate_tags(["B-PER", "I-PER", "O"], "BIO").values()) == 0


def test_bad_tags_and_scheme():
    with pytest.raises(ValueError, match="cannot parse tag"):
        tags_to_spans(["PER"])
    with pytest.raises(ValueError, match="scheme"):
        tags_to_spans(["O"], scheme="XYZ")
    with pytest.raises(ValueError, match="decode"):
        tags_to_spans(["O"], decode="fuzzy")
    # None / empty / NaN tags read as O
    assert _spans([None, "", np.nan, "B-PER"]) == [(3, 4, "PER")]


# --------------------------------------------------------------------------- #
# seqeval-equivalent scores
# --------------------------------------------------------------------------- #


def test_seqeval_readme_example():
    # seqeval README: f1_score == 0.5; MISC p=r=f=0, PER p=r=f=1
    y_true = [["O", "O", "O", "B-MISC", "I-MISC", "I-MISC", "O"], ["B-PER", "I-PER", "O"]]
    y_pred = [["O", "O", "B-MISC", "I-MISC", "I-MISC", "I-MISC", "O"], ["B-PER", "I-PER", "O"]]
    r = SpanEvaluation(n_boot=0).fit(y_true, y_pred).report()
    assert r.summary["f1"] == pytest.approx(0.5)
    assert r.summary["precision"] == pytest.approx(0.5)
    assert r.summary["recall"] == pytest.approx(0.5)
    assert r.summary["macro_f1"] == pytest.approx(0.5)
    assert r.by_type.loc["MISC", ["precision", "recall", "f1"]].tolist() == [0, 0, 0]
    assert r.by_type.loc["PER", ["precision", "recall", "f1", "support"]].tolist() == [1, 1, 1, 1]
    # the MISC miss is a boundary error, not a miss + spurious
    assert r.errors.loc["boundary", "events"] == 1
    assert r.errors.loc["missed", "events"] == 0
    # overlap-tolerant same-type matching forgives it
    assert r.modes.loc["type", "f1"] == pytest.approx(1.0)
    assert r.modes.loc["partial", "f1"] == pytest.approx(0.75)


def test_hand_checked_micro_macro():
    # gold: PER(0,2) LOC(3,4) ORG(5,7) | LOC(0,1)
    # pred: PER(0,2) ORG(3,4) ORG(5,6) | LOC(0,1) PER(2,3)
    y_true = [["B-PER", "I-PER", "O", "B-LOC", "O", "B-ORG", "I-ORG"], ["B-LOC", "O", "O"]]
    y_pred = [["B-PER", "I-PER", "O", "B-ORG", "O", "B-ORG", "O"], ["B-LOC", "O", "B-PER"]]
    r = SpanEvaluation(n_boot=0).fit(y_true, y_pred).report()
    s = r.summary
    assert (s["n_gold"], s["n_pred"], s["n_correct"]) == (4, 5, 2)
    assert s["precision"] == pytest.approx(2 / 5)
    assert s["recall"] == pytest.approx(2 / 4)
    assert s["f1"] == pytest.approx(2 * 0.4 * 0.5 / 0.9)
    # per type: PER p=1/2 r=1 f=2/3 ; LOC p=1 r=1/2 f=2/3 ; ORG p=0 r=0 f=0
    bt = r.by_type
    assert bt.loc["PER", "f1"] == pytest.approx(2 / 3)
    assert bt.loc["LOC", "f1"] == pytest.approx(2 / 3)
    assert bt.loc["ORG", "f1"] == 0
    assert s["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 0) / 3)
    e = r.errors["events"]
    assert e["type"] == 1  # LOC(3,4) -> ORG(3,4)
    assert e["boundary"] == 1  # ORG(5,7) -> ORG(5,6)
    assert e["spurious"] == 1  # PER(2,3)
    assert e.sum() == 3
    # exact mode: type error forgiven -> 3 matches
    assert r.modes.loc["exact", "matched"] == 3
    assert r.modes.loc["type", "matched"] == 3
    # partial: 3 exact (incl. type-mismatch) + 0.5 for the ORG boundary
    assert r.modes.loc["partial", "matched"] == pytest.approx(3.5)
    c = r.confusion
    assert c.loc["LOC", "ORG"] == 1 and c.loc["LOC", "LOC"] == 1
    assert c.loc["(none)", "PER"] == 1
    assert c.values.sum() == 5  # 4 matched pairs + 1 spurious


def test_merged_split_complex_and_missed():
    gold = [
        ("a", 0, 2, "LOC"),
        ("a", 3, 5, "LOC"),  # merged by one pred
        ("b", 0, 6, "ORG"),  # split into two preds
        ("c", 0, 2, "PER"),  # missed
        ("d", 0, 2, "X"),
        ("d", 2, 4, "X"),
    ]
    pred = [
        ("a", 0, 5, "LOC"),
        ("b", 0, 3, "ORG"),
        ("b", 3, 6, "ORG"),
        ("d", 1, 3, "X"),
        ("d", 3, 5, "X"),
        ("e", 0, 1, "PER"),  # spurious, doc only in pred
    ]
    r = SpanEvaluation(n_boot=0).fit(gold, pred).report()
    e = r.errors
    assert e.loc["merged", "events"] == 1 and e.loc["merged", "gold_spans"] == 2
    assert e.loc["split", "events"] == 1 and e.loc["split", "pred_spans"] == 2
    assert e.loc["complex", "events"] == 1
    assert e.loc["missed", "events"] == 1
    assert e.loc["spurious", "events"] == 1
    assert r.summary["n_docs"] == 5
    assert r.summary["f1"] == 0
    ex = r.error_examples
    assert set(ex["category"]) == {"merged", "split", "complex", "missed", "spurious"}
    assert ex.loc[ex.category == "merged", "gold"].iloc[0] == "LOC[0:2]; LOC[3:5]"


def test_span_dataframe_input_and_docs_without_spans():
    g = pd.DataFrame({"doc": [1, 1], "start": [0, 4], "end": [2, 6], "type": ["A", "B"]})
    p = pd.DataFrame({"doc": [1], "start": [0], "end": [2], "type": ["A"]})
    r = SpanEvaluation(n_boot=0).fit(g, p, docs=[1, 2, 3]).report()
    assert r.summary["n_docs"] == 3
    assert r.summary["precision"] == 1 and r.summary["recall"] == 0.5
    with pytest.raises(ValueError, match="not in docs"):
        SpanEvaluation(n_boot=0).fit(g, p, docs=[2])
    with pytest.raises(ValueError, match="missing columns"):
        SpanEvaluation().fit(g.drop(columns="type"), p)


def test_span_objects_input():
    g = [Span(0, 0, 2, "A")]
    r = SpanEvaluation(n_boot=0).fit(g, [Span(0, 0, 2, "A")]).report()
    assert r.summary["f1"] == 1


def test_input_validation():
    ev = SpanEvaluation(n_boot=0)
    with pytest.raises(ValueError, match="documents"):
        ev.fit([["O"]], [["O"], ["O"]])
    with pytest.raises(ValueError, match="gold tags"):
        ev.fit([["O", "O"]], [["O"]])
    with pytest.raises(ValueError, match="flat list"):
        ev.fit(["B-PER", "O"], ["B-PER", "O"])
    with pytest.raises(ValueError, match="both"):
        ev.fit([["B-A"]], [(0, 0, 1, "A")])
    with pytest.raises(ValueError, match="bounds"):
        ev.fit([(0, 2, 2, "A")], [(0, 0, 1, "A")])
    with pytest.raises(ValueError, match="duplicate"):
        ev.fit([(0, 0, 1, "A"), (0, 0, 1, "A")], [(0, 0, 1, "A")])
    with pytest.raises(ValueError, match="unique"):
        ev.fit([["O"], ["O"]], [["O"], ["O"]], docs=["x", "x"])
    with pytest.raises(RuntimeError):
        SpanEvaluation().report()
    with pytest.raises(ValueError):
        SpanEvaluation(ci=1.5)
    with pytest.raises(ValueError):
        SpanEvaluation(n_boot=-1)


def test_empty_predictions_and_no_entities():
    r = SpanEvaluation(n_boot=50).fit([["B-A", "O"], ["O"]], [["O", "O"], ["O"]]).report()
    assert r.summary["f1"] == 0 and r.summary["n_pred"] == 0
    assert r.errors.loc["missed", "events"] == 1
    r = SpanEvaluation(n_boot=50).fit([["O"], ["O"]], [["O"], ["O"]]).report()
    assert r.summary["n_types"] == 0 and r.by_type.empty
    assert r.summary["f1"] == 0


def test_tag_issue_table_and_strict_decode_changes_score():
    y_true = [["B-PER", "I-PER", "O"]]
    y_pred = [["I-PER", "I-PER", "O"]]
    lenient = SpanEvaluation(n_boot=0).fit(y_true, y_pred).report()
    strict = SpanEvaluation(n_boot=0, decode="strict").fit(y_true, y_pred).report()
    assert lenient.summary["f1"] == 1
    assert strict.summary["f1"] == 0
    ti = lenient.tag_issues
    assert ti.loc["pred", "orphan_inside"] == 1 and ti.loc["gold", "total"] == 0
    assert any("repaired" in f for f in lenient.findings)
    assert any("dropped" in f for f in strict.findings)


# --------------------------------------------------------------------------- #
# bootstrap and weak types
# --------------------------------------------------------------------------- #


def _synthetic(n_docs=300, seed=1):
    """PER always right; LOC right; ORG boundary-wrong 70% of the time."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = [], []
    for _ in range(n_docs):
        t = ["O"] * 12
        p = ["O"] * 12
        t[0:2] = p[0:2] = ["B-PER", "I-PER"]
        t[3] = p[3] = "B-LOC"
        t[6:9] = ["B-ORG", "I-ORG", "I-ORG"]
        if rng.random() < 0.7:
            p[6:8] = ["B-ORG", "I-ORG"]
        else:
            p[6:9] = ["B-ORG", "I-ORG", "I-ORG"]
        if rng.random() < 0.05:
            p[10] = "B-PER"
        y_true.append(t)
        y_pred.append(p)
    return y_true, y_pred


def test_bootstrap_cis_and_weak_type():
    y_true, y_pred = _synthetic()
    r = SpanEvaluation(n_boot=400, random_state=3).fit(y_true, y_pred).report()
    s = r.summary
    lo, hi = s["f1_ci"]
    assert lo <= s["f1"] <= hi and hi - lo < 0.1
    mlo, mhi = s["macro_f1_ci"]
    assert mlo <= s["macro_f1"] <= mhi
    assert r.weak_types == ["ORG"]
    assert r.by_type.loc["ORG", "top_error"] == "boundary"
    assert r.by_type.loc["ORG", "f1_hi"] < s["f1"]
    assert r.errors["events"].idxmax() == "boundary"
    assert any("Boundary errors cost" in f for f in r.findings)
    assert any("Weak type ORG" in f for f in r.findings)
    # mode CIs bracket point estimates
    for m in MATCH_MODES:
        row = r.modes.loc[m]
        assert row["f1_lo"] <= row["f1"] + 1e-12 and row["f1"] <= row["f1_hi"] + 1e-12
    # deterministic given seed
    r2 = SpanEvaluation(n_boot=400, random_state=3).fit(y_true, y_pred).report()
    assert r2.summary["f1_ci"] == s["f1_ci"]


def test_single_document_has_no_ci():
    r = SpanEvaluation(n_boot=100).fit([["B-A", "O"]], [["B-A", "O"]]).report()
    assert np.isnan(r.summary["f1_ci"][0])
    assert r.summary["n_boot"] == 0
    assert r.weak_types == []


def test_low_support_type_not_flagged_weak():
    y_true, y_pred = _synthetic(n_docs=200)
    y_true[0][11] = "B-RARE"  # one gold, always missed
    r = SpanEvaluation(n_boot=200, min_support=5).fit(y_true, y_pred).report()
    assert "RARE" not in r.weak_types
    assert r.by_type.loc["RARE", "support"] == 1


# --------------------------------------------------------------------------- #
# exports
# --------------------------------------------------------------------------- #


def test_to_dict_is_json_safe_and_markdown():
    y_true, y_pred = _synthetic(n_docs=40)
    r = SpanEvaluation(n_boot=100).fit(y_true, y_pred).report()
    d = r.to_dict()
    json.dumps(d)
    assert {x["category"] for x in d["errors"]} == set(ERROR_CATEGORIES)
    assert d["by_type"][0]["type"] == "LOC"
    md = r.to_markdown()
    assert md.startswith("## Span evaluation")
    assert "| ORG |" in md and "| strict |" in md
    assert "nan" not in md  # types without errors show an empty top-error cell
    # single-doc report (NaN CIs) still serialises
    r1 = SpanEvaluation(n_boot=10).fit([["B-A"]], [["O"]]).report()
    json.dumps(r1.to_dict())
    r1.to_markdown()
