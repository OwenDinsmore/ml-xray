"""Tests for Linter input handling: duplicate column names, unhashable cells
(lists/dicts/arrays, e.g. tags, token lists, embeddings, parquet list columns),
and numpy values leaking into findings so ``to_dict()`` stays JSON-serializable."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml_xray import Linter
from ml_xray.lint import Severity
from ml_xray.lint._inputs import canonical_value, hashable_frame, to_builtin
from ml_xray.lint.base import Finding, LintContext, get_registry
from ml_xray.lint.checks.duplicates import DuplicatesCheck


def _frame(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.choice(list("xyz"), n),
            "y": rng.integers(0, 2, n),
        }
    )


def _split(n: int) -> pd.Series:
    return pd.Series(np.where(np.arange(n) < int(0.75 * n), "train", "test"))


# --------------------------------------------------------------------------
# Duplicate column names
# --------------------------------------------------------------------------


def test_duplicate_column_names_raise_clear_error():
    df = _frame()
    dup = pd.concat([df, df[["a", "b"]]], axis=1)
    with pytest.raises(ValueError, match=r"duplicate column names: 'a', 'b'"):
        Linter(target="y").run(dup)
    # Same clear error regardless of which check would have tripped first.
    for cls in get_registry().values():
        with pytest.raises(ValueError, match="duplicate column names"):
            Linter([cls()], target="y").run(dup, split=_split(len(dup)))


def test_duplicate_target_name_raises():
    df = _frame()
    dup = pd.concat([df, df[["y"]]], axis=1)
    with pytest.raises(ValueError, match="duplicate column names: 'y'"):
        Linter(target="y").run(dup)


# --------------------------------------------------------------------------
# Unhashable cells
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cells",
    [
        lambda i: ["t", str(i % 3)],  # list (tags / tokens)
        lambda i: {"k": i % 3, "z": 1},  # dict (parsed JSON)
        lambda i: np.array([i % 3, 1.5]),  # ndarray (embeddings, parquet list columns)
        lambda i: {i % 3, 7},  # set
    ],
    ids=["list", "dict", "ndarray", "set"],
)
def test_every_check_runs_on_unhashable_cells(cells):
    df = _frame()
    df["c"] = [cells(i) for i in range(len(df))]
    for split in (None, _split(len(df))):
        for name, cls in sorted(get_registry().items()):
            report = Linter([cls()], target="y").run(df, split=split)
            assert report.meta["unhashable_columns"] == ["c"], name
            # Strict JSON: no default=str fallback needed.
            json.dumps(report.to_dict(), allow_nan=True)


def test_full_report_on_unhashable_cells_renders(tmp_path):
    df = _frame()
    df["tags"] = [["x", "y"] if i % 2 else [] for i in range(len(df))]
    report = Linter(target="y").run(df, split=_split(len(df)))
    path = tmp_path / "r.html"
    report.to_html(str(path))
    assert path.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    assert report.meta["unhashable_columns"] == ["tags"]


def test_input_frame_is_not_modified():
    df = _frame(50)
    cells = [[i, i + 1] for i in range(50)]
    df["c"] = cells
    before = df.copy()
    Linter(target="y").run(df)
    assert list(df.columns) == list(before.columns)
    assert all(a is b for a, b in zip(df["c"], cells))  # same list objects, untouched
    pd.testing.assert_frame_equal(df.drop(columns="c"), before.drop(columns="c"))


def test_clean_frame_passes_through_without_copy():
    df = _frame(30)
    df["s"] = ["p", "q", None] * 10  # object column, all hashable
    out, converted = hashable_frame(df)
    assert out is df
    assert converted == []
    assert "unhashable_columns" not in Linter(target="y").run(df).meta


def test_mixed_hashable_and_unhashable_cells_only_convert_containers():
    s = pd.DataFrame({"c": ["plain", [1, 2], None, 3]})
    out, converted = hashable_frame(s)
    assert converted == ["c"]
    assert out["c"].tolist() == ["plain", "[1, 2]", None, 3]


def test_canonical_value_is_order_insensitive_where_container_is():
    assert canonical_value({"b": 1, "a": 2}) == canonical_value({"a": 2, "b": 1})
    assert canonical_value({3, 1, 2}) == canonical_value({2, 3, 1})
    assert canonical_value([1, 2]) != canonical_value([2, 1])  # lists are ordered
    assert canonical_value(np.array([1, 2])) == canonical_value([1, 2])
    assert canonical_value(np.array([[1.5], [2.0]])) == "[[1.5], [2.0]]"
    assert canonical_value((1, 2)) == (1, 2)  # hashable values are returned as-is
    assert canonical_value("x") == "x"


def test_exact_duplicates_respect_list_column_contents():
    base = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "tags": [["x"], ["y"], ["z"], ["w"]]})
    # Row 4 duplicates row 0 including its tags; row 5 matches row 1 except tags.
    extra = pd.DataFrame({"a": [1.0, 2.0], "tags": [["x"], ["DIFFERENT"]]})
    df = pd.concat([base, extra], ignore_index=True)
    report = Linter([DuplicatesCheck()]).run(df)
    exact = [f for f in report if f.detail.get("kind") == "exact"]
    assert len(exact) == 1
    assert exact[0].rows == [4]


def test_cross_split_overlap_detected_with_array_cells():
    rng = np.random.default_rng(3)
    n = 120
    df = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "emb": [rng.normal(size=4) for _ in range(n)],
            "y": rng.integers(0, 2, n),
        }
    )
    split = _split(n)
    # Copy 5 train rows into the test split (fresh but equal arrays).
    test_pos = np.flatnonzero(split.to_numpy() == "test")[:5]
    for src, dst in zip(range(5), test_pos):
        df.at[dst, "x"] = df.at[src, "x"]
        df.at[dst, "emb"] = df.at[src, "emb"].copy()
        df.at[dst, "y"] = df.at[src, "y"]
    report = Linter([get_registry()["leakage"]()], target="y").run(df, split=split)
    overlap = [f for f in report if f.detail.get("kind") == "cross_split_overlap"]
    assert len(overlap) == 1 and overlap[0].severity is Severity.ERROR
    assert set(overlap[0].rows) == set(range(5)) | set(test_pos.tolist())


# --------------------------------------------------------------------------
# JSON-safe findings
# --------------------------------------------------------------------------


def test_integer_column_labels_serialize_to_json():
    df = _frame().set_axis([0, 1, 2], axis=1)
    report = Linter(target=2).run(df, split=_split(len(df)))
    assert len(report) > 0
    payload = json.loads(json.dumps(report.to_dict()))  # no default=str
    cols = {f["column"] for f in payload["findings"]} - {None}
    assert cols and all(isinstance(c, int) for c in cols)


def test_finding_normalises_numpy_values():
    f = Finding(
        check="demo",
        severity=Severity.WARN,
        message="m",
        column=np.int64(3),
        detail={
            "count": np.int64(5),
            "share": np.float32(0.5),
            "flag": np.bool_(True),
            "levels": np.array(["a", "b"]),
            "nested": {np.int64(1): [np.int64(2), (np.float64(1.5), "x")]},
        },
        rows=np.array([4, 2], dtype=np.int64),
    )
    assert type(f.column) is int
    assert type(f.detail["count"]) is int
    assert type(f.detail["share"]) is float
    assert type(f.detail["flag"]) is bool
    assert f.detail["levels"] == ["a", "b"]
    assert f.detail["nested"] == {1: [2, (1.5, "x")]}
    assert all(type(r) is int for r in f.rows)
    json.dumps(f.to_dict())


def test_finding_detail_dict_is_copied_not_mutated():
    detail = {"n": np.int64(1)}
    f = Finding(check="demo", severity=Severity.INFO, message="m", detail=detail)
    assert type(detail["n"]) is np.int64  # caller's dict untouched
    assert type(f.detail["n"]) is int


def test_to_builtin_passthrough():
    assert to_builtin(None) is None
    assert to_builtin("s") == "s"
    assert to_builtin(np.datetime64("2020-01-01", "D")).isoformat() == "2020-01-01"


def test_checks_still_work_via_lintcontext_directly():
    # Checks called without the Linter keep their existing behaviour on clean input.
    df = _frame(100)
    findings = DuplicatesCheck().run(LintContext(df=df, target="y"))
    assert findings == []
