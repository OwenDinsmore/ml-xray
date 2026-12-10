"""Tests for the duplicates check: planted exact duplicates must be identified
once (not again as near-duplicate clusters), near-duplicates must be clustered
deterministically across processes, and identical rows with different labels
must be reported as label conflicts."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd

import synthetic
from ml_xray.lint import Severity
from ml_xray.lint.base import LintContext
from ml_xray.lint.checks.duplicates import DuplicatesCheck, _column_seed


def test_exact_duplicates_identified():
    planted = synthetic.with_duplicates(n=400, dup=30)
    ctx = LintContext(df=planted.df, target=planted.target, seed=0)
    findings = DuplicatesCheck().run(ctx)

    exact = [f for f in findings if f.detail.get("kind") == "exact"]
    assert exact, "expected exact duplicates to be flagged"
    finding = exact[0]
    assert finding.severity is Severity.WARN
    # Each appended duplicate row must be caught.
    assert set(planted.rows).issubset(set(finding.rows))
    assert finding.detail["n_exact_duplicates"] >= 30


def test_no_duplicates_on_clean_data():
    planted = synthetic.clean_classification(n=400)
    ctx = LintContext(df=planted.df, target=planted.target, seed=0)
    findings = DuplicatesCheck().run(ctx)
    exact = [f for f in findings if f.detail.get("kind") == "exact"]
    assert exact == []


def _kinds(findings):
    return {f.detail.get("kind"): f for f in findings}


def _wide_with_near_dups(n=300, near=100, seed=0):
    """Integer table where ``near`` rows are copies of earlier rows with one of
    ten columns changed (true Jaccard of token sets = 9/11 ~ 0.82)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.integers(0, 1000, size=(n, 10)), columns=[f"c{i}" for i in range(10)])
    copies = df.iloc[:near].copy()
    copies["c0"] = copies["c0"] + 5000
    return pd.concat([df, copies], ignore_index=True)


def test_exact_duplicates_not_reported_again_as_near_clusters():
    planted = synthetic.with_duplicates(n=400, dup=30)
    findings = DuplicatesCheck().run(LintContext(df=planted.df, target=planted.target, seed=0))
    kinds = _kinds(findings)
    assert "exact" in kinds
    # The pairs (original, copy) are identical rows; they belong to the exact finding only.
    assert "near" not in kinds


def test_near_duplicates_found_on_wide_table():
    df = _wide_with_near_dups()
    near = _kinds(DuplicatesCheck().run(LintContext(df=df, seed=0))).get("near")
    assert near is not None and near.severity is Severity.INFO
    planted_pairs = {(i, 300 + i) for i in range(100)}
    found = {tuple(c) for c in near.detail["clusters"] if len(c) == 2}
    # LSH is probabilistic; most planted pairs must be recovered and nothing spurious.
    assert len(found & planted_pairs) >= 40
    assert found <= planted_pairs


def test_column_seed_is_stable():
    # Fixed value: must not depend on PYTHONHASHSEED or the interpreter run.
    assert _column_seed("c0") == _column_seed("c0")
    assert _column_seed("c0") != _column_seed("c1")
    assert 0 <= _column_seed("c0") < 2**32


def test_near_duplicates_deterministic_across_processes():
    script = textwrap.dedent("""
        import numpy as np, pandas as pd
        from ml_xray.lint.base import LintContext
        from ml_xray.lint.checks.duplicates import DuplicatesCheck
        rng = np.random.default_rng(0)
        df = pd.DataFrame(rng.integers(0, 1000, size=(300, 10)),
                          columns=[f"c{i}" for i in range(10)])
        copies = df.iloc[:100].copy(); copies["c0"] += 5000
        df = pd.concat([df, copies], ignore_index=True)
        out = DuplicatesCheck().run(LintContext(df=df, seed=0))
        print(repr([(f.detail.get("kind"), f.rows) for f in out]))
        """)
    outputs = set()
    for hash_seed in ("1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        res = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True
        )
        outputs.add(res.stdout)
    assert len(outputs) == 1, "near-duplicate findings changed with PYTHONHASHSEED"


def test_conflicting_labels_flagged():
    df = pd.DataFrame(
        {
            "a": [1, 1, 2, 2, 3, 3, 3, 4],
            "b": ["x", "x", "y", "y", "z", "z", "z", "w"],
            "y": [0, 1, 1, 1, 0, 0, 1, 0],
        }
    )
    conflict = _kinds(DuplicatesCheck().run(LintContext(df=df, target="y"))).get(
        "conflicting_labels"
    )
    assert conflict is not None
    assert conflict.severity is Severity.WARN
    # Rows 0/1 disagree, rows 4/5/6 disagree; rows 2/3 agree and row 7 is unique.
    assert conflict.rows == [0, 1, 4, 5, 6]
    assert conflict.detail["n_groups"] == 2
    assert conflict.detail["groups"] == [[4, 5, 6], [0, 1]]


def test_conflicting_labels_ignores_agreeing_duplicates_and_missing_labels():
    df = pd.DataFrame({"a": [1, 1, 2, 2], "y": [0, 0, 1, None]})
    kinds = _kinds(DuplicatesCheck().run(LintContext(df=df, target="y")))
    assert "exact" in kinds
    assert "conflicting_labels" not in kinds


def test_conflicting_labels_handles_nan_features():
    df = pd.DataFrame({"a": [np.nan, np.nan, 1.0], "b": [1, 1, 2], "y": ["u", "v", "u"]})
    conflict = _kinds(DuplicatesCheck().run(LintContext(df=df, target="y")))["conflicting_labels"]
    assert conflict.rows == [0, 1]


def test_no_conflict_finding_without_target():
    df = pd.DataFrame({"a": [1, 1], "y": [0, 1]})
    kinds = _kinds(DuplicatesCheck().run(LintContext(df=df)))
    assert "conflicting_labels" not in kinds
