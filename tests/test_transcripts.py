"""Tests for ml_xray.transcripts: alignment correctness against a brute-force
DP, corpus metrics and their CIs, planted substitution / group / loop /
dropout failures, candidate comparison and null calibration of the group test."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml_xray.transcripts import (
    TranscriptEval,
    align,
    edit_distance,
    normalize_text,
    word_error_rate,
)

VOCAB = [f"w{i}" for i in range(60)] + ["the", "a", "of"]


def _brute(a, b):
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(
                d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1])
            )
    return d[-1][-1]


def _corpus(n, rng, p_sub=0.05, p_del=0.03, p_ins=0.02, length=(4, 25)):
    refs, hyps = [], []
    for _ in range(n):
        words = list(rng.choice(VOCAB, size=rng.integers(*length)))
        hyp = []
        for w in words:
            u = rng.random()
            if u < p_del:
                continue
            hyp.append(str(rng.choice(VOCAB)) if u < p_del + p_sub else w)
            if rng.random() < p_ins:
                hyp.append(str(rng.choice(VOCAB)))
        refs.append(" ".join(words))
        hyps.append(" ".join(hyp))
    return refs, hyps


def _fast(**kw):
    kw.setdefault("n_bootstrap", 300)
    kw.setdefault("n_permutations", 500)
    return TranscriptEval(**kw)


# --------------------------------------------------------------------------- #
# Primitives
# --------------------------------------------------------------------------- #


def test_normalize_text_keeps_inner_apostrophes():
    assert normalize_text("Don't STOP,  now!") == "don't stop now"
    assert normalize_text("'quoted' - text...") == "quoted text"
    assert normalize_text(None) == ""
    assert normalize_text(float("nan")) == ""


def test_classic_example():
    ref = "the cat sat on the mat".split()
    hyp = "the cat sit on mat".split()
    ops = align(ref, hyp)
    kinds = [o[0] for o in ops]
    assert kinds.count("sub") == 1 and kinds.count("del") == 1 and kinds.count("ins") == 0
    assert ("sub", "sat", "sit") in ops
    assert word_error_rate([" ".join(ref)], [" ".join(hyp)]) == pytest.approx(2 / 6)


def test_edit_distance_matches_bruteforce_and_alignment_is_consistent():
    rng = np.random.default_rng(1)
    for _ in range(200):
        a = list(rng.integers(0, 4, size=rng.integers(0, 12)))
        b = list(rng.integers(0, 4, size=rng.integers(0, 12)))
        d = edit_distance(a, b)
        assert d == _brute(a, b)
        ops = align(a, b)
        assert sum(o[0] != "hit" for o in ops) == d
        assert [o[1] for o in ops if o[1] is not None] == a
        assert [o[2] for o in ops if o[2] is not None] == b
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance([], []) == 0


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def test_corpus_metrics_and_cis():
    rng = np.random.default_rng(0)
    refs, hyps = _corpus(300, rng)
    rep = _fast().fit(refs, hyps)
    m = rep.metrics.set_index("metric")
    assert rep.metric("wer") == pytest.approx(word_error_rate(refs, hyps))
    parts = m.loc[["sub_rate", "del_rate", "ins_rate"], "estimate"].sum()
    assert parts == pytest.approx(rep.metric("wer"))
    for name, r in m.iterrows():
        assert r["ci_low"] <= r["estimate"] <= r["ci_high"], name
    assert 0.05 < rep.metric("wer") < 0.2
    assert 0 < rep.metric("cer") < 1
    assert 0 < rep.metric("ser") <= 1
    u = rep.utterances
    assert (u["hits"] + u["substitutions"] + u["deletions"] == u["ref_words"]).all()
    assert (u["hits"] + u["substitutions"] + u["insertions"] == u["hyp_words"]).all()
    assert rep.ok


def test_planted_substitution_and_word_recall():
    rng = np.random.default_rng(2)
    refs, hyps = _corpus(200, rng, p_sub=0.01, p_del=0.01, p_ins=0.0)
    refs = [r + " their house" for r in refs]
    hyps = [h + (" there house" if i % 2 else " their house") for i, h in enumerate(hyps)]
    rep = _fast(min_word_count=20).fit(refs, hyps)
    top = rep.substitutions.iloc[0]
    assert (top["ref"], top["hyp"]) == ("their", "there")
    assert top["count"] == 100
    worst = rep.words.iloc[0]
    assert worst["word"] == "their"
    assert worst["recall"] == pytest.approx(0.5, abs=0.02)
    assert worst["top_replacement"] == "there"
    assert worst["ci_low"] < 0.5 < worst["ci_high"]


def test_loops_empty_outputs_and_hallucinations():
    refs = ["hello there my friend"] * 30 + ["thank you"] * 3 + ["one two three four"] * 2
    hyps = ["hello there my friend"] * 30 + ["thank you you you you you"] * 3 + [""] * 2
    refs.append("ok")
    hyps.append("ok and then some more words appear here")
    rep = _fast().fit(refs, hyps)
    u = rep.utterances
    assert u["loop"].sum() == 3
    assert set(u.loc[u["loop"], "loop_ngram"]) == {"you"}
    assert u["empty_output"].sum() == 2
    assert u["hallucination"].iloc[-1]
    codes = {f.code for f in rep.findings}
    assert {"repetition_loops", "empty_outputs", "hallucinations"} <= codes
    assert len(rep.flagged()) == 3 + 2 + 1
    # Repetition that is in the reference is not a loop.
    rep2 = _fast().fit(["no no no no no"], ["no no no no no"])
    assert not rep2.utterances["loop"].any()


def test_deletion_heavy_and_concentration():
    rng = np.random.default_rng(3)
    refs, _ = _corpus(100, rng)
    hyps = [
        " ".join(r.split()[: max(1, len(r.split()) // 2)]) if i < 10 else r
        for i, r in enumerate(refs)
    ]
    rep = _fast().fit(refs, hyps)
    codes = {f.code for f in rep.findings}
    assert "deletion_heavy" in codes
    assert "errors_concentrated" in codes
    assert rep.worst(10).index.max() < 10


def test_normalisation_sensitivity():
    refs = ["Hello, World! How are you?"] * 20
    hyps = ["hello world how are you"] * 20
    rep = _fast().fit(refs, hyps)
    assert rep.metric("wer") == 0
    assert rep.metric("raw_wer") > 0.3
    assert "normalisation_sensitive" in {f.code for f in rep.findings}
    raw = _fast(normalize=None).fit(refs, hyps)
    assert raw.metric("wer") == pytest.approx(raw.metric("raw_wer"))
    custom = _fast(normalize=lambda t: t.upper()).fit(["a b"], ["A B"])
    assert custom.metric("wer") == 0


# --------------------------------------------------------------------------- #
# Groups
# --------------------------------------------------------------------------- #


def test_planted_group_gap_is_flagged():
    rng = np.random.default_rng(4)
    refs, hyps, groups = [], [], []
    for g, p in (("a", 0.04), ("b", 0.04), ("c", 0.04), ("accented", 0.15)):
        r, h = _corpus(80, rng, p_sub=p)
        refs += r
        hyps += h
        groups += [g] * 80
    rep = _fast().fit(refs, hyps, groups=groups)
    gd = rep.groups.set_index("group")
    assert gd.loc["accented", "gap_flag"]
    assert (gd["gap_flag"] & (gd["gap_vs_rest"] > 0)).sum() == 1
    assert gd.loc["accented", "ci_low"] > rep.metric("wer")
    assert "group_gap" in {f.code for f in rep.findings}
    assert rep.groups.iloc[0]["group"] == "accented"


def test_group_test_null_calibration():
    flags = tests = 0
    for seed in range(12):
        rng = np.random.default_rng(100 + seed)
        refs, hyps = _corpus(160, rng)
        groups = rng.choice(list("abcd"), size=160)
        rep = _fast(n_bootstrap=50, n_permutations=400, random_state=seed).fit(
            refs, hyps, groups=groups
        )
        tests += len(rep.groups)
        flags += int((rep.groups["p_value"] < 0.05).sum())
    assert flags / tests < 0.12


def test_small_groups_not_tested():
    rng = np.random.default_rng(5)
    refs, hyps = _corpus(50, rng)
    groups = ["big"] * 45 + ["tiny"] * 5
    rep = _fast().fit(refs, hyps, groups=groups)
    tiny = rep.groups.set_index("group").loc["tiny"]
    assert np.isnan(tiny["p_value"]) and not tiny["gap_flag"]


# --------------------------------------------------------------------------- #
# Candidate comparison
# --------------------------------------------------------------------------- #


def test_candidate_comparison():
    rng = np.random.default_rng(6)
    refs, worse = _corpus(250, rng, p_sub=0.12)
    rng2 = np.random.default_rng(7)
    better = []
    for r in refs:
        ws = r.split()
        better.append(" ".join(w if rng2.random() > 0.03 else "xx" for w in ws))
    rep = _fast().fit(refs, worse, candidate=better)
    c = rep.comparison
    assert c["diff"] < 0 and c["ci_high"] < 0 and c["p_value"] < 0.01
    assert c["wins"] > c["losses"]
    assert "candidate_better" in {f.code for f in rep.findings}
    assert rep.ok

    rep2 = _fast().fit(refs, better, candidate=worse)
    assert "candidate_worse" in {f.code for f in rep2.findings}
    assert not rep2.ok

    same = _fast().fit(refs, worse, candidate=worse)
    assert same.comparison["diff"] == 0 and same.comparison["p_value"] == 1
    assert "candidate_no_difference" in {f.code for f in same.findings}


# --------------------------------------------------------------------------- #
# Output + validation
# --------------------------------------------------------------------------- #


def test_outputs_and_alignment_access():
    rng = np.random.default_rng(8)
    refs, hyps = _corpus(60, rng)
    groups = ["x", "y"] * 30
    rep = _fast().fit(refs, hyps, groups=groups, candidate=refs)
    d = rep.to_dict()
    json.loads(rep.to_json())
    assert d["n"] == 60 and "groups" in d and d["comparison"]["wer_candidate"] == 0
    md = rep.to_markdown()
    assert md.startswith("## Transcript errors") and "| group |" in md
    s = rep.summary()
    assert "TranscriptEval: 60 utterances" in s and "candidate WER" in s
    ops = rep.alignment(0)
    assert [o[1] for o in ops if o[1] is not None] == refs[0].split()
    assert set(rep.lengths["bin"]) <= {"1-4", "5-9", "10-19", "20-39", "40+"}
    assert rep.lengths["n_utterances"].sum() == 60
    assert isinstance(rep.utterances, pd.DataFrame)


def test_plots():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    rng = np.random.default_rng(9)
    refs, hyps = _corpus(40, rng)
    rep = _fast().fit(refs, hyps, groups=["a", "b"] * 20)
    for kind in ("errors", "groups", "lengths"):
        assert rep.plot(kind) is not None
    with pytest.raises(ValueError):
        rep.plot("nope")
    with pytest.raises(ValueError):
        _fast().fit(refs, hyps).plot("groups")


def test_validation():
    with pytest.raises(ValueError):
        TranscriptEval().fit(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        TranscriptEval().fit([], [])
    with pytest.raises(ValueError):
        TranscriptEval().fit([""], ["a"])
    with pytest.raises(ValueError):
        TranscriptEval().fit(["a"], ["a"], groups=["x", "y"])
    with pytest.raises(ValueError):
        TranscriptEval(normalize="fancy")
    with pytest.raises(ValueError):
        TranscriptEval(alpha=2)
    with pytest.raises(ValueError):
        TranscriptEval(loop_repeats=1)


def test_empty_reference_rows_count_insertions():
    rep = _fast().fit(["a b c d", ""], ["a b c d", "noise words here"])
    u = rep.utterances
    assert np.isnan(u["wer"].iloc[1]) and u["insertions"].iloc[1] == 3
    assert rep.metric("wer") == pytest.approx(3 / 4)
    assert u["hallucination"].iloc[1]
