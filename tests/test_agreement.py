import json
import math

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score

from ml_xray.agreement import (
    AnnotatorAgreement,
    cohen_kappa,
    fleiss_kappa,
    krippendorff_alpha,
)

N = np.nan
# Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability", 4 coders x 12 units
KRIPP = np.array(
    [
        [1, 2, 3, 3, 2, 1, 4, 1, 2, N, N, N],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, N, 3],
        [N, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, N],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, N],
    ]
).T

CLASSES = ["ham", "spam", "promo", "phish"]


def _panel(n_items=600, n_ann=6, acc=0.85, seed=0, spammer=None, biased=None, per_item=4):
    """Long ratings: each item gets `per_item` random annotators of the panel."""
    rng = np.random.default_rng(seed)
    truth = rng.choice(len(CLASSES), size=n_items, p=[0.4, 0.3, 0.2, 0.1])
    rows = []
    for i in range(n_items):
        for a in rng.choice(n_ann, size=per_item, replace=False):
            name = f"a{a}"
            if name == spammer:
                lab = rng.integers(len(CLASSES))
            elif rng.random() < acc:
                lab = truth[i]
            else:
                lab = rng.integers(len(CLASSES))
            if name == biased and rng.random() < 0.3:
                lab = 2  # over-uses "promo"
            rows.append((f"item{i}", name, CLASSES[lab]))
    return pd.DataFrame(rows, columns=["item", "annotator", "label"]), truth


def _fit(df, **kw):
    kw.setdefault("n_boot", 200)
    return AnnotatorAgreement(**kw).fit(df, item="item", annotator="annotator", label="label")


@pytest.mark.parametrize(
    "level,expected",
    [("nominal", 0.743), ("ordinal", 0.815), ("interval", 0.849), ("ratio", 0.797)],
)
def test_krippendorff_published_example(level, expected):
    assert krippendorff_alpha(KRIPP, level) == pytest.approx(expected, abs=5e-4)
    r = AnnotatorAgreement(level, n_boot=0).fit(KRIPP)
    assert r.alpha == pytest.approx(expected, abs=5e-4)
    assert r.n_items == 12 and r.n_annotators == 4 and r.n_ratings == 41
    assert r.n_single_rated == 1
    assert math.isnan(r.alpha_ci[0])


def test_fleiss_published_example():
    counts = [
        [0, 0, 0, 0, 14],
        [0, 2, 6, 4, 2],
        [0, 0, 3, 5, 6],
        [0, 3, 9, 2, 0],
        [2, 2, 8, 1, 1],
        [7, 7, 0, 0, 0],
        [3, 2, 6, 3, 0],
        [2, 5, 3, 2, 2],
        [6, 5, 2, 1, 0],
        [0, 2, 2, 3, 7],
    ]
    assert fleiss_kappa(counts) == pytest.approx(0.210, abs=1e-3)
    with pytest.raises(ValueError):
        fleiss_kappa([1, 2, 3])
    assert math.isnan(fleiss_kappa([[1, 0], [0, 1]]))  # nobody has 2 raters


def test_cohen_kappa_matches_sklearn():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 3, 300)
    b = np.where(rng.random(300) < 0.7, a, rng.integers(0, 3, 300))
    assert cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))
    with pytest.raises(ValueError):
        cohen_kappa([1, 2], [1])


def test_perfect_agreement_is_clean():
    df, _ = _panel(acc=1.0)
    r = _fit(df)
    assert r.alpha == pytest.approx(1.0)
    assert r.fleiss_kappa == pytest.approx(1.0)
    assert r.percent_agreement == pytest.approx(1.0)
    assert r.no_majority_rate == 0
    assert r.reliability == "reliable"
    assert r.ok and bool(r)
    assert all(c.alpha == pytest.approx(1.0) for c in r.classes)
    assert r.consensus().notna().all()


def test_random_labels_flag_chance():
    rng = np.random.default_rng(3)
    wide = pd.DataFrame(rng.choice(CLASSES, size=(300, 4)))
    r = AnnotatorAgreement(n_boot=300).fit(wide)
    lo, hi = r.alpha_ci
    assert lo < 0 < hi
    assert abs(r.alpha) < 0.05
    assert r.reliability == "unreliable"
    assert any("no better than chance" in f for f in r.findings)
    assert any("no strict-majority" in f for f in r.findings)


def test_good_panel_alpha_and_ci():
    df, _ = _panel(acc=0.85)
    r = _fit(df)
    assert 0.7 < r.alpha < 0.9
    assert r.alpha_ci[0] < r.alpha < r.alpha_ci[1]
    assert not any(a.low_agreement or a.biased for a in r.annotators)
    # a balanced, accurate panel raises nothing about annotators
    assert not any("annotator" in f for f in r.findings)


def test_spammer_is_flagged():
    df, _ = _panel(spammer="a3")
    r = _fit(df)
    flagged = [a.annotator for a in r.annotators if a.low_agreement]
    assert flagged == ["a3"]
    assert r.flagged_annotators()[0].annotator == "a3"
    a3 = next(a for a in r.annotators if a.annotator == "a3")
    assert a3.agreement < a3.others_agreement
    assert a3.agreement_ci_low <= a3.agreement <= a3.agreement_ci_high
    assert any("a3" in f and "plurality" in f for f in r.findings)
    assert r.pairwise_kappa.loc["a3", "a0"] < r.pairwise_kappa.loc["a1", "a0"]


def test_label_use_bias_is_flagged_with_class():
    df, _ = _panel(biased="a1", seed=5)
    r = _fit(df)
    biased = [a for a in r.annotators if a.biased]
    assert [a.annotator for a in biased] == ["a1"]
    assert biased[0].bias_class == "promo" and biased[0].bias > 0
    assert any("uses 'promo'" in f for f in r.findings)


def test_item_mix_is_not_bias():
    """An honest annotator who only sees 'phish' items uses 'phish' a lot but is not biased."""
    rng = np.random.default_rng(7)
    truth = rng.choice(4, size=800, p=[0.4, 0.3, 0.2, 0.1])
    rows = []
    for i, t in enumerate(truth):
        raters = ["b0", "b1", "b2"] + (["special"] if t == 3 else [])
        for a in raters:
            lab = t if rng.random() < 0.9 else rng.integers(4)
            rows.append((i, a, CLASSES[lab]))
    df = pd.DataFrame(rows, columns=["item", "annotator", "label"])
    r = _fit(df)
    sp = next(a for a in r.annotators if a.annotator == "special")
    assert not sp.biased
    assert not sp.low_agreement


def test_ordinal_severity():
    rng = np.random.default_rng(11)
    truth = rng.integers(0, 5, 500)
    wide = {}
    for a in range(5):
        noise = rng.choice([-1, 0, 0, 0, 1], size=500)
        v = truth + noise + (1 if a == 4 else 0)
        wide[f"r{a}"] = np.clip(v, 0, 5)
    r = AnnotatorAgreement("ordinal", n_boot=100).fit(pd.DataFrame(wide))
    severe = [a for a in r.annotators if a.severe]
    assert [a.annotator for a in severe] == ["r4"]
    assert severe[0].severity > 0.5
    assert any("systematically higher/lower" in f for f in r.findings)
    # interval alpha on integers >= nominal alpha (near misses count as close)
    ri = AnnotatorAgreement("interval", n_boot=0).fit(pd.DataFrame(wide))
    rn = AnnotatorAgreement("nominal", n_boot=0).fit(pd.DataFrame(wide))
    assert ri.alpha > rn.alpha
    assert all(math.isnan(a.severity) for a in rn.annotators)


def test_ordinal_respects_given_class_order():
    order = ["low", "mid", "high"]
    wide = pd.DataFrame(
        {
            "x": ["low", "mid", "high", "low", "high", "mid"] * 10,
            "y": ["low", "mid", "high", "mid", "high", "high"] * 10,
        }
    )
    a_given = AnnotatorAgreement("ordinal", classes=order, n_boot=0).fit(wide).alpha
    # alphabetical order (high < low < mid) puts the near misses far apart
    a_alpha = AnnotatorAgreement("ordinal", n_boot=0).fit(wide).alpha
    assert a_given > a_alpha
    with pytest.raises(ValueError, match="not in classes"):
        AnnotatorAgreement(classes=["low", "mid"]).fit(wide)


def test_long_and_wide_agree_and_missing_dropped():
    df, _ = _panel(n_items=200)
    wide = df.pivot(index="item", columns="annotator", values="label")
    r_long = _fit(df, n_boot=0)
    r_wide = AnnotatorAgreement(n_boot=0).fit(wide)
    assert r_long.alpha == pytest.approx(r_wide.alpha)
    assert r_long.n_ratings == r_wide.n_ratings == len(df)
    df2 = pd.concat([df, pd.DataFrame([("item0", "a9", None)], columns=df.columns)])
    assert _fit(df2, n_boot=0).n_ratings == len(df)


def test_duplicates_kept_last_and_reported():
    df = pd.DataFrame(
        [("i1", "a", "x"), ("i1", "b", "x"), ("i1", "a", "y"), ("i2", "a", "y"), ("i2", "b", "y")],
        columns=["item", "annotator", "label"],
    )
    r = _fit(df, n_boot=0, min_overlap=1)
    assert r.n_duplicates == 1 and r.n_ratings == 4
    assert r.items.loc["i1", "tie"]  # kept a='y', b='x'
    assert r.items.loc["i1", "consensus"] is None
    assert any("duplicate" in f for f in r.findings)


def test_hard_items_and_single_rated():
    df = pd.DataFrame(
        [
            ("easy", "a", "x"),
            ("easy", "b", "x"),
            ("easy", "c", "x"),
            ("hard", "a", "x"),
            ("hard", "b", "y"),
            ("hard", "c", "z"),
            ("solo", "a", "y"),
        ],
        columns=["item", "annotator", "label"],
    )
    r = _fit(df, n_boot=0, min_overlap=1)
    hard = r.hard_items()
    assert list(hard.index) == ["hard", "easy"]  # solo excluded
    assert hard.loc["hard", "entropy"] == pytest.approx(math.log2(3))
    assert r.items.loc["solo", "n_ratings"] == 1
    assert r.n_single_rated == 1
    assert r.no_majority_rate == pytest.approx(0.5)
    assert any("single rating" in f for f in r.findings)


def test_confused_pairs_and_class_alpha():
    # "promo" and "spam" are mixed up; "ham" is clean
    rng = np.random.default_rng(2)
    rows = []
    for i in range(400):
        t = rng.choice(["ham", "spam", "promo"])
        for a in ["a", "b", "c"]:
            lab = t
            if t in ("spam", "promo") and rng.random() < 0.4:
                lab = "promo" if t == "spam" else "spam"
            rows.append((i, a, lab))
    r = _fit(pd.DataFrame(rows, columns=["item", "annotator", "label"]))
    top = r.confused_pairs[0]
    assert {top["a"], top["b"]} == {"spam", "promo"}
    by = {c.label: c for c in r.classes}
    assert by["ham"].alpha == pytest.approx(1.0)
    assert by["spam"].alpha < 0.667 and by["promo"].alpha < 0.667
    assert sum(c.share for c in r.classes) == pytest.approx(1.0)
    assert any("not reliably recognised" in f for f in r.findings)


def test_pairwise_kappa_matrix():
    df, _ = _panel(n_items=100, per_item=2)
    r = _fit(df, n_boot=0, min_overlap=1000)
    pk = r.pairwise_kappa
    assert pk.shape == (6, 6)
    assert np.allclose(np.diag(pk), 1.0)
    assert pk.isna().sum().sum() == 30  # all off-diagonal below min_overlap
    r2 = _fit(df, n_boot=0, min_overlap=1)
    assert np.allclose(r2.pairwise_kappa.values, r2.pairwise_kappa.values.T, equal_nan=True)


def test_exports(tmp_path):
    df, _ = _panel(n_items=150, spammer="a2")
    r = _fit(df, n_boot=50)
    d = json.loads(r.to_json(str(tmp_path / "a.json")))
    assert d["reliability"] == r.reliability
    assert len(d["annotators"]) == 6 and d["hard_items"]
    assert (tmp_path / "a.json").exists()
    html = r.to_html(str(tmp_path / "a.html"))
    assert "Annotator agreement" in html and "a2" in html
    text = r.summary()
    assert "Krippendorff alpha" in text and "a2" in text
    assert list(r.to_frame()["annotator"]) == [a.annotator for a in r.annotators]
    assert len(r.classes_frame()) == 4


def test_input_validation():
    with pytest.raises(ValueError):
        AnnotatorAgreement(level="cardinal")
    with pytest.raises(ValueError):
        AnnotatorAgreement(fdr=0)
    with pytest.raises(ValueError):
        AnnotatorAgreement(classes=["a", "a"])
    df, _ = _panel(n_items=20)
    with pytest.raises(ValueError, match="all of"):
        AnnotatorAgreement().fit(df, item="item")
    with pytest.raises(ValueError, match="not found"):
        AnnotatorAgreement().fit(df, item="item", annotator="who", label="label")
    with pytest.raises(ValueError, match="numeric"):
        AnnotatorAgreement("interval").fit(df, item="item", annotator="annotator", label="label")
    with pytest.raises(ValueError, match="two distinct"):
        AnnotatorAgreement().fit(pd.DataFrame({"a": ["x", "x"], "b": ["x", "x"]}))
    with pytest.raises(ValueError, match="no non-missing"):
        AnnotatorAgreement().fit(pd.DataFrame({"a": [None, None]}))
    with pytest.raises(ValueError, match="non-negative"):
        AnnotatorAgreement("ratio").fit(pd.DataFrame({"a": [-1, 2], "b": [1, 2]}))
