"""Tests for the group (entity) leakage check: patients/users shared across a
random split are flagged, group-disjoint splits and unrelated id-like columns
are not, and target association is chance-corrected."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_xray.cli import main
from ml_xray.lint import GroupLeakageCheck, Linter, Severity
from ml_xray.lint.base import LintContext
from ml_xray.lint.checks.group_leakage import _looks_like_entity, target_association


def _patients(n_patients=100, visits=5, seed=0, label_per_patient=True):
    """Several visits per patient; the label is a per-patient trait."""
    rng = np.random.default_rng(seed)
    pid = np.repeat(np.arange(n_patients), visits)
    if label_per_patient:
        y = rng.integers(0, 2, n_patients)[pid]
    else:
        y = rng.integers(0, 2, len(pid))
    df = pd.DataFrame({"patient_id": pid, "x": rng.normal(size=len(pid)), "y": y})
    random_split = pd.Series(np.where(rng.random(len(df)) < 0.8, "train", "test"))
    group_split = pd.Series(np.where(pid < int(0.8 * n_patients), "train", "test"))
    return df, random_split, group_split


def _run(df, split=None, target="y", task=None, **kwargs):
    ctx = LintContext(df=df, target=target, split=split, task=task)
    return GroupLeakageCheck(**kwargs).run(ctx)


def test_linter_flags_patients_shared_across_random_split():
    # Fails on main: no built-in check looks at entities, and the leakage
    # check's row-level overlap misses this because the rows themselves differ.
    df, random_split, _ = _patients()
    report = Linter(target="y").run(df, split=random_split)
    found = [f for f in report if f.check == "group_leakage"]
    assert len(found) == 1
    f = found[0]
    assert f.column == "patient_id"
    assert f.severity is Severity.ERROR  # label memorisable from the patient
    assert f.detail["kind"] == "group_overlap"
    assert f.detail["reference_split"] == "train"
    assert f.detail["target_association"] == pytest.approx(1.0)
    shared = set(df["patient_id"].iloc[f.rows])
    # Every reported row belongs to a patient present in both splits.
    for p in shared:
        assert random_split[df["patient_id"] == p].nunique() == 2
    test_rows = random_split == "test"
    assert f.detail["n_eval_rows"] == int(test_rows.sum())
    assert f.detail["per_split"]["test"]["n_rows_shared"] == f.detail["n_eval_rows_shared"]


def test_group_disjoint_split_is_clean():
    df, _, group_split = _patients()
    assert _run(df, group_split) == []


def test_auto_detected_overlap_without_target_signal_is_warn():
    df, random_split, _ = _patients(label_per_patient=False)
    (f,) = _run(df, random_split)
    assert f.severity is Severity.WARN
    assert f.detail["target_association"] < 0.2
    assert f.detail["explicit"] is False


def test_explicit_groups_overlap_is_error_even_without_target_signal():
    df, random_split, _ = _patients(label_per_patient=False)
    df = df.rename(columns={"patient_id": "mrn"})  # name not auto-detectable
    assert _run(df, random_split) == []
    (f,) = _run(df, random_split, groups="mrn")
    assert f.severity is Severity.ERROR
    assert f.detail["explicit"] is True


def test_explicit_group_validation():
    df, random_split, _ = _patients()
    with pytest.raises(ValueError, match="not in the DataFrame"):
        _run(df, random_split, groups=["nope"])
    with pytest.raises(ValueError, match="target"):
        _run(df, random_split, groups="y")


def test_low_cardinality_and_unique_id_columns_not_treated_as_groups():
    rng = np.random.default_rng(1)
    n = 400
    df = pd.DataFrame(
        {
            "device_type": rng.choice(["phone", "tablet", "desktop"], n),  # 3 levels
            "row_id": np.arange(n),  # unique: cannot leak across splits
            "user_score": rng.normal(size=n),  # float, not an identifier
            "y": rng.integers(0, 2, n),
        }
    )
    split = pd.Series(np.where(rng.random(n) < 0.7, "train", "test"))
    assert _run(df, split) == []


def test_no_split_reports_grouped_rows_only_when_target_tracks_group():
    df, _, _ = _patients()
    (f,) = _run(df)
    assert f.detail["kind"] == "grouped_rows"
    assert f.severity is Severity.WARN
    assert f.detail["n_repeated_groups"] == 100
    assert f.detail["max_group_size"] == 5
    noisy, _, _ = _patients(label_per_patient=False)
    assert _run(noisy) == []
    (info,) = _run(noisy, groups="patient_id")
    assert info.severity is Severity.INFO


def test_reference_split_falls_back_to_largest_and_handles_three_splits():
    df, _, _ = _patients()
    rng = np.random.default_rng(3)
    split = pd.Series(rng.choice(["a", "b", "c"], len(df), p=[0.6, 0.2, 0.2]))
    (f,) = _run(df, split)
    assert f.detail["reference_split"] == "a"
    assert set(f.detail["per_split"]) == {"b", "c"}
    assert f.detail["n_eval_rows"] == int((split != "a").sum())


def test_target_association_is_chance_corrected():
    rng = np.random.default_rng(0)
    # 300 pairs: tiny groups have high raw purity (>= 0.5) by chance alone.
    g = pd.Series(np.repeat(np.arange(300), 2))
    noise = pd.Series(rng.integers(0, 2, 600))
    assert target_association(g, noise, task="classification") < 0.15
    perfect = pd.Series(np.repeat(rng.integers(0, 2, 300), 2))
    assert target_association(g, perfect, task="classification") == pytest.approx(1.0)
    # Regression: eta^2 of group means, also corrected.
    means = rng.normal(size=300)[g]
    y = pd.Series(means + 0.1 * rng.normal(size=600))
    assert target_association(g, y, task="regression") > 0.9
    assert target_association(g, pd.Series(rng.normal(size=600)), task="regression") < 0.15
    # Singletons only -> undefined.
    assert target_association(pd.Series(np.arange(10)), pd.Series(np.arange(10) % 2)) is None


def test_name_detection():
    for name in ["patient_id", "userId", "UserID", "customer", "session-key", "id"]:
        assert _looks_like_entity(name), name
    for name in ["width", "valid", "idx_score", "price", "identity_score"]:
        assert not _looks_like_entity(name), name


def test_nulls_in_groups_and_split_are_ignored():
    df, random_split, _ = _patients()
    df = df.astype({"patient_id": "float"})
    df.loc[:20, "patient_id"] = np.nan
    random_split = random_split.astype(object)
    random_split.iloc[21:40] = None
    (f,) = _run(df, random_split)
    rows = set(f.rows)
    assert rows.isdisjoint(range(0, 40))


def test_cli_groups_flag(tmp_path, capsys):
    df, random_split, _ = _patients(label_per_patient=False)
    df = df.rename(columns={"patient_id": "mrn"})
    df["split"] = random_split.to_numpy()
    csv = tmp_path / "visits.csv"
    df.to_csv(csv, index=False)
    args = ["lint", str(csv), "--target", "y", "--split", "split"]
    assert main(args) == 0
    assert "group_leakage" not in capsys.readouterr().out  # 'mrn' is not auto-detected
    assert main([*args, "--groups", "mrn"]) == 0
    assert "ERROR group_leakage [mrn]" in capsys.readouterr().out
    assert main([*args, "--groups", "missing"]) == 2
    assert "not found" in capsys.readouterr().err
