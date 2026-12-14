"""The :class:`Linter` orchestrator and its :class:`LintReport` result object."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ._util import infer_task
from .base import Check, Finding, LintContext, Severity, default_checks

__all__ = ["Linter", "LintReport"]


class Linter:
    """Run a suite of dataset checks and collect their findings.

    Parameters
    ----------
    checks : list of Check, optional
        Checks to run. When ``None`` (default), every registered check is used.
    target : str, optional
        Name of the target/label column. Enables leakage, label-noise, and
        imbalance checks that need a target.

    Examples
    --------
    >>> linter = Linter(target="y")
    >>> report = linter.run(df, split=df["split"])
    >>> bool(report)  # False if any ERROR finding exists
    False
    """

    def __init__(self, checks: list[Check] | None = None, *, target: str | None = None) -> None:
        self.checks: list[Check] = list(checks) if checks is not None else default_checks()
        self.target = target

    def run(
        self,
        df: pd.DataFrame,
        *,
        split: pd.Series | None = None,
        task: str | None = None,
        seed: int = 0,
    ) -> LintReport:
        """Run all configured checks over ``df`` and return a report.

        Parameters
        ----------
        df : pandas.DataFrame
            The dataset to lint (features plus the optional target column).
        split : pandas.Series, optional
            Per-row train/test/holdout labels for drift and cross-split leakage.
            Must be alignable to ``df`` (same length); its index is ignored.
        task : {"classification", "regression"}, optional
            The learning task. Inferred from the target when omitted.
        seed : int
            Seed for stochastic checks, so reports are reproducible.

        Returns
        -------
        LintReport
            The collected findings.

        Raises
        ------
        ValueError
            If ``target`` was set but is not a column of ``df``, or if ``split``
            length does not match ``df``.
        """
        if self.target is not None and self.target not in df.columns:
            raise ValueError(f"target column {self.target!r} is not in the DataFrame")

        split_series = self._prepare_split(df, split)
        resolved_task = task
        if resolved_task is None and self.target is not None:
            resolved_task = infer_task(df[self.target])

        ctx = LintContext(
            df=df,
            target=self.target,
            split=split_series,
            task=resolved_task,
            seed=seed,
        )

        findings: list[Finding] = []
        for check in self.checks:
            findings.extend(check.run(ctx))

        meta = {
            "n_rows": int(len(df)),
            "n_columns": int(df.shape[1]),
            "target": self.target,
            "task": resolved_task,
            "has_split": split_series is not None,
            "checks": [c.name for c in self.checks],
        }
        return LintReport(findings=findings, meta=meta)

    @staticmethod
    def _prepare_split(df: pd.DataFrame, split: pd.Series | None) -> pd.Series | None:
        if split is None:
            return None
        if len(split) != len(df):
            raise ValueError(f"split length {len(split)} does not match DataFrame length {len(df)}")
        # Realign positionally so checks can reset_index safely.
        return pd.Series(split.to_numpy(), index=df.index, name=getattr(split, "name", "split"))


class LintReport:
    """The structured result of a :meth:`Linter.run`.

    Parameters
    ----------
    findings : list of Finding
        All findings produced by the checks.
    meta : dict, optional
        Run metadata (row/column counts, target, task, checks run).
    """

    def __init__(self, findings: list[Finding], meta: dict[str, Any] | None = None) -> None:
        self.findings: list[Finding] = list(findings)
        self.meta: dict[str, Any] = meta or {}

    def worst(self, n: int = 10) -> list[Finding]:
        """Return the ``n`` most severe findings.

        Findings are sorted by severity (``ERROR`` first); within a severity,
        those pointing at more rows come first.

        Parameters
        ----------
        n : int
            Maximum number of findings to return.

        Returns
        -------
        list of Finding
            Up to ``n`` findings, most severe first.
        """
        ordered = sorted(
            self.findings,
            key=lambda f: (int(f.severity), len(f.rows or [])),
            reverse=True,
        )
        return ordered[:n]

    def by_severity(self, severity: Severity) -> list[Finding]:
        """Return findings with exactly the given severity."""
        return [f for f in self.findings if f.severity == severity]

    def counts(self) -> dict[str, int]:
        """Return a ``{severity_name: count}`` summary."""
        out = {s.name: 0 for s in Severity}
        for f in self.findings:
            out[f.severity.name] += 1
        return out

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict of the whole report."""
        return {
            "meta": self.meta,
            "counts": self.counts(),
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_frame(self) -> pd.DataFrame:
        """Return the findings as a :class:`pandas.DataFrame`, most severe first.

        One row per finding with columns ``check``, ``severity`` (name),
        ``severity_level`` (int, higher is worse), ``column``, ``message``,
        ``n_rows`` (rows the finding points at; 0 when none) and ``detail``
        (the raw detail dict). Handy for filtering, grouping by check, or
        diffing two runs. An empty report gives an empty frame with the same
        columns.
        """
        columns = ["check", "severity", "severity_level", "column", "message", "n_rows", "detail"]
        ordered = self.worst(len(self.findings))
        records = [
            {
                "check": f.check,
                "severity": f.severity.name,
                "severity_level": int(f.severity),
                "column": f.column,
                "message": f.message,
                "n_rows": len(f.rows or []),
                "detail": dict(f.detail),
            }
            for f in ordered
        ]
        frame = pd.DataFrame.from_records(records, columns=columns)
        return frame.astype({"severity_level": "int64", "n_rows": "int64"})

    def to_markdown(self, max_findings: int | None = 50, *, title: str = "ml-xray lint") -> str:
        """Render the report as GitHub-flavoured Markdown.

        Suitable for a pull-request comment or ``$GITHUB_STEP_SUMMARY``: a
        one-line run summary, a severity count table, and a findings table
        sorted most severe first. Pipes, backticks and newlines in messages and
        column names are escaped so they cannot break the table.

        Parameters
        ----------
        max_findings : int or None
            Maximum number of findings to list (default 50). ``None`` lists
            all; any omitted findings are summarised in a trailing note.
        title : str
            Heading text.

        Returns
        -------
        str
            The Markdown document (ends with a newline).
        """
        if max_findings is not None and max_findings < 0:
            raise ValueError(f"max_findings must be >= 0 or None, got {max_findings}")
        counts = self.counts()
        status = "FAIL" if not self else "PASS"
        lines = [f"## {_md_cell(title)}", ""]

        summary = [f"**{status}**", f"{len(self.findings)} findings"]
        if "n_rows" in self.meta and "n_columns" in self.meta:
            summary.append(f"{self.meta['n_rows']} rows × {self.meta['n_columns']} columns")
        if self.meta.get("target") is not None:
            summary.append(f"target `{_md_code(self.meta['target'])}`")
        if self.meta.get("task"):
            summary.append(f"task {self.meta['task']}")
        if "has_split" in self.meta:
            summary.append("with split" if self.meta["has_split"] else "no split")
        lines += [" · ".join(summary), ""]

        lines += ["| Severity | Count |", "|---|---:|"]
        for sev in sorted(Severity, reverse=True):
            lines.append(f"| {sev.name} | {counts[sev.name]} |")
        lines.append("")

        if not self.findings:
            lines.append("No findings.")
            return "\n".join(lines) + "\n"

        limit = len(self.findings) if max_findings is None else max_findings
        shown = self.worst(limit)
        if shown:
            lines += ["| Severity | Check | Column | Rows | Message |", "|---|---|---|---:|---|"]
            for f in shown:
                col = f"`{_md_code(f.column)}`" if f.column else ""
                n_rows = len(f.rows) if f.rows else ""
                lines.append(
                    f"| {f.severity.name} | {_md_cell(f.check)} | {col} | {n_rows} | "
                    f"{_md_cell(f.message)} |"
                )
            lines.append("")
        omitted = len(self.findings) - len(shown)
        if omitted:
            rest = self.worst(len(self.findings))[len(shown) :]
            parts = [
                f"{n} {sev.name}"
                for sev in sorted(Severity, reverse=True)
                if (n := sum(f.severity == sev for f in rest))
            ]
            lines.append(f"_{omitted} more findings not shown ({', '.join(parts)})._")
        return "\n".join(lines).rstrip("\n") + "\n"

    def to_html(self, path: str) -> None:
        """Render the report to a single self-contained HTML file.

        Parameters
        ----------
        path : str
            Destination file path. Overwritten if it exists.
        """
        from ..report import lint_report_html

        html = lint_report_html(self)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(html)

    def __bool__(self) -> bool:
        """``False`` when any ``ERROR`` finding exists (useful for CI gates)."""
        return not any(f.severity >= Severity.ERROR for f in self.findings)

    def __len__(self) -> int:
        return len(self.findings)

    def __iter__(self):
        return iter(self.findings)

    def __repr__(self) -> str:  # pragma: no cover - trivial
        c = self.counts()
        return (
            f"LintReport(findings={len(self.findings)}, "
            f"ERROR={c['ERROR']}, WARN={c['WARN']}, INFO={c['INFO']})"
        )


def _md_cell(text: object) -> str:
    """Escape text for a single Markdown table cell (one line, no stray pipes)."""
    out = " ".join(str(text).split())
    out = out.replace("\\", "\\\\").replace("|", "\\|")
    return out.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _md_code(text: object) -> str:
    """Make text safe inside a single-backtick code span within a table cell."""
    out = " ".join(str(text).split()).replace("`", "'")
    return out.replace("|", "\\|")
