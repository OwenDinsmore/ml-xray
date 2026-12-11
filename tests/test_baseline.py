"""Tests for check selection and lint baselines (accepting known findings so a
CI gate only fails on new or worsened ones)."""

from __future__ import annotations

import json

import pytest

import synthetic
from ml_xray.cli import main
from ml_xray.lint import Finding, Linter, LintReport, Severity, select_checks


def _f(check="drift", sev=Severity.WARN, column="x", kind="numeric"):
    return Finding(check=check, severity=sev, message="m", column=column, detail={"kind": kind})


def test_fingerprint_ignores_numbers_and_message():
    a = Finding("drift", Severity.WARN, "psi 0.3", "x", {"kind": "numeric", "psi": 0.3})
    b = Finding("drift", Severity.ERROR, "psi 0.9", "x", {"kind": "numeric", "psi": 0.9})
    assert a.fingerprint == b.fingerprint == "drift/numeric/x"
    assert Finding("duplicates", Severity.INFO, "m").fingerprint == "duplicates/-/-"
    assert Finding("imbalance", Severity.INFO, "m", column=3).fingerprint == "imbalance/-/3"
    assert a.to_dict()["fingerprint"] == "drift/numeric/x"


def test_select_checks_include_exclude_and_unknown():
    assert [c.name for c in select_checks(["leakage", "drift"])] == ["drift", "leakage"]
    names = [c.name for c in select_checks(exclude=["label_noise"])]
    assert "label_noise" not in names and "leakage" in names
    with pytest.raises(ValueError, match="unknown check"):
        select_checks(["leakge"])
    with pytest.raises(ValueError, match="no checks"):
        select_checks(["drift"], ["drift"])


def test_baseline_suppresses_known_and_keeps_new_and_escalated():
    old = LintReport([_f(column="x"), _f(column="y", sev=Severity.WARN)])
    baseline = json.loads(json.dumps(old.to_baseline()))  # survives a JSON round-trip
    assert baseline["findings"] == {"drift/numeric/x": "WARN", "drift/numeric/y": "WARN"}

    new = LintReport(
        [
            _f(column="x", sev=Severity.INFO),  # known, milder -> suppressed
            _f(column="y", sev=Severity.ERROR),  # known but escalated -> kept
            _f(column="z"),  # new -> kept
        ],
        meta={"n_rows": 5},
    )
    applied = new.apply_baseline(baseline)
    assert [f.column for f in applied.findings] == ["y", "z"]
    assert [f.column for f in applied.suppressed] == ["x"]
    assert applied.meta["n_suppressed"] == 1 and "n_suppressed" not in new.meta
    assert not bool(applied)  # escalated ERROR still fails the gate
    assert len(new) == 3  # original untouched
    assert len(applied.to_dict()["suppressed"]) == 1


def test_baseline_keeps_worst_severity_per_fingerprint():
    rep = LintReport([_f(sev=Severity.INFO), _f(sev=Severity.ERROR), _f(sev=Severity.WARN)])
    assert rep.to_baseline()["findings"] == {"drift/numeric/x": "ERROR"}


@pytest.mark.parametrize(
    "bad",
    [[], {"nope": 1}, {"findings": {"a/b/c": "fatal"}}, {"version": 99, "findings": {}}],
)
def test_bad_baseline_rejected(bad):
    with pytest.raises(ValueError):
        LintReport([_f()]).apply_baseline(bad)


def test_linter_baseline_end_to_end():
    planted = synthetic.with_leaked_column()
    report = Linter(target="y").run(planted.df)
    assert not bool(report)
    again = Linter(target="y").run(planted.df).apply_baseline(report.to_baseline())
    assert len(again) == 0 and bool(again)
    assert len(again.suppressed) == len(report)


def _csv(planted, path):
    planted.df.to_csv(path, index=False)
    return str(path)


def test_cli_baseline_workflow(tmp_path, capsys):
    csv = _csv(synthetic.with_leaked_column(), tmp_path / "d.csv")
    base = tmp_path / "baseline.json"
    gate = ["--target", "y", "--fail-on", "error", "--baseline", str(base)]

    # Missing baseline file is a usage error, not a silent pass.
    assert main(["lint", csv, *gate]) == 2
    assert "not found" in capsys.readouterr().err

    assert main(["lint", csv, *gate, "--update-baseline"]) == 0
    data = json.loads(base.read_text())
    assert any(k.startswith("leakage/") for k in data["findings"])

    capsys.readouterr()
    assert main(["lint", csv, *gate]) == 0  # all findings known -> gate passes
    assert "suppressed by baseline" in capsys.readouterr().out

    # A baseline taken on clean data does not hide a newly introduced leak.
    clean = _csv(synthetic.clean_classification(), tmp_path / "clean.csv")
    assert main(["lint", clean, *gate, "--update-baseline"]) == 0
    assert main(["lint", csv, *gate]) == 1


def test_cli_baseline_errors(tmp_path, capsys):
    csv = _csv(synthetic.clean_classification(), tmp_path / "d.csv")
    assert main(["lint", csv, "--update-baseline"]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert main(["lint", csv, "--baseline", str(bad)]) == 2
    wrong = tmp_path / "wrong.json"
    wrong.write_text("[1, 2]")
    assert main(["lint", csv, "--baseline", str(wrong)]) == 2
    assert "not an ml-xray lint baseline" in capsys.readouterr().err


def test_cli_check_selection(tmp_path, capsys):
    csv = _csv(synthetic.with_leaked_column(), tmp_path / "d.csv")
    # Leak is an ERROR, but skipping leakage (and label_noise, which the near-copy
    # column can trip) leaves nothing at ERROR.
    assert main(["lint", csv, "--target", "y", "--fail-on", "error"]) == 1
    code = main(
        ["lint", csv, "--target", "y", "--fail-on", "error", "--checks", "imbalance,duplicates"]
    )
    assert code == 0
    assert main(["lint", csv, "--target", "y", "--skip", "nonsense"]) == 2
    assert "unknown check(s): nonsense" in capsys.readouterr().err


def test_cli_missing_target_is_usage_error(tmp_path, capsys):
    csv = _csv(synthetic.clean_classification(), tmp_path / "d.csv")
    assert main(["lint", csv, "--target", "label"]) == 2
    assert "target column 'label' not found" in capsys.readouterr().err
    html = tmp_path / "r.html"
    assert main(["report", "--lint", csv, "--target", "label", "--html", str(html)]) == 2
    assert not html.exists()


def test_html_shows_suppressed_count():
    from ml_xray.report import lint_report_html

    rep = LintReport([_f()], meta={"n_rows": 1, "n_columns": 1})
    applied = rep.apply_baseline(rep.to_baseline())
    assert "1 suppressed by baseline" in lint_report_html(applied)
    assert "suppressed by baseline" not in lint_report_html(rep)
