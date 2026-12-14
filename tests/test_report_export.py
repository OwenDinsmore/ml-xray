"""Tests for LintReport.to_frame / to_markdown and the ``lint --markdown`` flag."""

from __future__ import annotations

import pandas as pd
import pytest

import synthetic
from ml_xray import Severity
from ml_xray.cli import main
from ml_xray.lint.base import Finding
from ml_xray.lint.linter import LintReport


def _report() -> LintReport:
    findings = [
        Finding("outliers", Severity.INFO, "a few extreme values", column="x", rows=[1, 2]),
        Finding("leakage", Severity.ERROR, "column `leak` predicts y | perfectly", column="leak"),
        Finding("drift", Severity.WARN, "shifted\nbetween <splits>", column="a|b", rows=[0, 1, 2]),
        Finding("drift", Severity.WARN, "shifted again", column="c"),
    ]
    meta = {
        "n_rows": 100,
        "n_columns": 4,
        "target": "y",
        "task": "classification",
        "has_split": True,
    }
    return LintReport(findings, meta)


def test_to_frame_columns_and_order():
    frame = _report().to_frame()
    assert list(frame.columns) == [
        "check",
        "severity",
        "severity_level",
        "column",
        "message",
        "n_rows",
        "detail",
    ]
    assert frame["severity"].tolist() == ["ERROR", "WARN", "WARN", "INFO"]
    # within WARN, the finding pointing at more rows comes first
    assert frame["n_rows"].tolist() == [0, 3, 0, 2]
    assert frame["severity_level"].is_monotonic_decreasing


def test_to_frame_empty_report_keeps_columns():
    frame = LintReport([]).to_frame()
    assert frame.empty
    assert "severity" in frame.columns and "n_rows" in frame.columns
    assert frame["n_rows"].dtype == "int64"


def test_to_frame_detail_is_copied():
    report = LintReport([Finding("x", Severity.INFO, "m", detail={"k": 1})])
    frame = report.to_frame()
    frame.loc[0, "detail"]["k"] = 2
    assert report.findings[0].detail == {"k": 1}


def test_markdown_summary_and_tables():
    md = _report().to_markdown()
    assert md.startswith("## ml-xray lint\n")
    assert md.endswith("\n")
    assert "**FAIL**" in md
    assert "100 rows × 4 columns" in md and "target `y`" in md and "with split" in md
    assert "| ERROR | 1 |" in md and "| WARN | 2 |" in md and "| INFO | 1 |" in md
    rows = [ln for ln in md.splitlines() if ln.startswith("| ERROR |") and "leakage" in ln]
    assert len(rows) == 1


def test_markdown_escapes_cells():
    md = _report().to_markdown()
    table = [ln for ln in md.splitlines() if ln.startswith("| ") and "|---" not in ln]
    finding_rows = table[5:]  # after the severity table (header + 3 rows) and findings header
    assert len(finding_rows) == 4
    for ln in finding_rows:
        # every row has exactly 5 cells: 6 unescaped pipes
        unescaped = ln.replace("\\|", "")
        assert unescaped.count("|") == 6, ln
    assert "shifted between &lt;splits&gt;" in md  # newline collapsed, HTML neutralised
    assert "`a\\|b`" in md


def test_markdown_pass_and_no_findings():
    md = LintReport([], {"n_rows": 3, "n_columns": 1, "has_split": False}).to_markdown()
    assert "**PASS**" in md and "No findings." in md and "no split" in md


def test_markdown_truncation_note():
    md = _report().to_markdown(max_findings=1)
    assert "leakage" in md
    assert "outliers" not in md
    assert "_3 more findings not shown (2 WARN, 1 INFO)._" in md
    assert "not shown" not in _report().to_markdown(max_findings=None)
    zero = _report().to_markdown(max_findings=0)
    assert "| Severity | Check |" not in zero and "4 more findings" in zero


def test_markdown_rejects_negative_limit():
    with pytest.raises(ValueError):
        _report().to_markdown(max_findings=-1)


def test_markdown_on_real_report():
    from ml_xray import Linter

    planted = synthetic.with_leaked_column()
    report = Linter(target="y").run(planted.df)
    md = report.to_markdown(title="CI lint")
    assert md.startswith("## CI lint")
    assert "**FAIL**" in md
    frame = report.to_frame()
    assert len(frame) == len(report)
    assert isinstance(frame, pd.DataFrame)


def _csv(tmp_path):
    planted = synthetic.with_leaked_column()
    path = tmp_path / "data.csv"
    planted.df.to_csv(path, index=False)
    return path


def test_cli_markdown_to_file(tmp_path):
    out = tmp_path / "lint.md"
    assert main(["lint", str(_csv(tmp_path)), "--target", "y", "--markdown", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert text.startswith("## ml-xray lint") and "| ERROR |" in text
    # a plain path is overwritten, not appended
    main(["lint", str(_csv(tmp_path)), "--target", "y", "--markdown", str(out)])
    assert out.read_text(encoding="utf-8").count("## ml-xray lint") == 1


def test_cli_markdown_stdout(tmp_path, capsys):
    main(["lint", str(_csv(tmp_path)), "--target", "y", "--markdown", "-"])
    assert "## ml-xray lint" in capsys.readouterr().out


def test_cli_markdown_appends_to_github_step_summary(tmp_path, monkeypatch):
    summary = tmp_path / "summary.md"
    summary.write_text("# earlier step\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    main(["lint", str(_csv(tmp_path)), "--target", "y", "--markdown", str(summary)])
    text = summary.read_text(encoding="utf-8")
    assert text.startswith("# earlier step\n") and "## ml-xray lint" in text
