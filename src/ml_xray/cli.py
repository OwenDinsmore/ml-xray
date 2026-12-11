"""Command-line interface: ``ml-xray lint|slices|embed-diff|report``.

Phase 1 implements ``lint`` end-to-end (including a ``--fail-on`` gate for CI).
The ``slices``, ``embed-diff`` and ``report`` subcommands are wired up but raise
a clear "not yet implemented" message until their phases land.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from . import __version__

__all__ = ["main", "build_parser"]


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="ml-xray",
        description="Framework-agnostic ML model & dataset analysis.",
    )
    parser.add_argument("--version", action="version", version=f"ml-xray {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # --- lint -------------------------------------------------------------
    p_lint = sub.add_parser("lint", help="Lint a dataset for QA issues.")
    p_lint.add_argument("data", help="Path to a CSV/Parquet dataset.")
    p_lint.add_argument("--target", default=None, help="Target/label column name.")
    p_lint.add_argument("--split", default=None, help="Column holding train/test split labels.")
    p_lint.add_argument(
        "--task",
        default=None,
        choices=["classification", "regression"],
        help="Learning task (inferred from the target when omitted).",
    )
    p_lint.add_argument(
        "--fail-on",
        default=None,
        choices=["info", "warn", "error"],
        help="Exit non-zero if any finding is at or above this severity.",
    )
    p_lint.add_argument("--html", default=None, help="Write an HTML report to this path.")
    p_lint.add_argument("--json", default=None, help="Write the report dict as JSON to this path.")
    p_lint.add_argument("--seed", type=int, default=0, help="Seed for stochastic checks.")
    p_lint.add_argument(
        "--checks",
        default=None,
        help="Comma-separated checks to run (default: all), e.g. leakage,drift.",
    )
    p_lint.add_argument(
        "--skip", default=None, help="Comma-separated checks to skip, e.g. label_noise."
    )
    p_lint.add_argument(
        "--baseline",
        default=None,
        help=(
            "JSON baseline of accepted findings: known findings (same check/kind/column, "
            "no worse severity) are suppressed and do not count towards --fail-on."
        ),
    )
    p_lint.add_argument(
        "--update-baseline",
        action="store_true",
        help="Write the current findings to --baseline (creating it) and accept them.",
    )
    p_lint.set_defaults(func=_cmd_lint)

    # --- slices -----------------------------------------------------------
    p_slices = sub.add_parser("slices", help="Slice discovery / error analysis.")
    p_slices.add_argument("preds", help="CSV with columns y_true,y_pred[,y_proba] plus features.")
    p_slices.add_argument("--features", default=None, help="Comma-separated feature columns.")
    p_slices.add_argument("--metric", default="auto", help="f1/accuracy/mse/mae/auto.")
    p_slices.add_argument("--max-depth", type=int, default=2, help="Max features per slice.")
    p_slices.add_argument("--min-support", type=int, default=30, help="Min rows per slice.")
    p_slices.add_argument("--top-k", type=int, default=20, help="Number of slices to report.")
    p_slices.add_argument("--html", default=None, help="Write an HTML report to this path.")
    p_slices.set_defaults(func=_cmd_slices)

    # --- embed-diff -------------------------------------------------------
    p_embed = sub.add_parser("embed-diff", help="Compare two embedding spaces.")
    p_embed.add_argument("a", help="Path to embedding matrix A (.npy).")
    p_embed.add_argument("b", help="Path to embedding matrix B (.npy).")
    p_embed.add_argument("--ids", default=None, help="CSV/TXT of row ids aligning A and B.")
    p_embed.add_argument("-k", type=int, default=10, help="Neighborhood size for k-NN overlap.")
    p_embed.add_argument("--html", default=None, help="Write an HTML report to this path.")
    p_embed.set_defaults(func=_cmd_embed_diff)

    # --- report (unified) -------------------------------------------------
    p_report = sub.add_parser("report", help="Combine lint/slices/embed into one report.")
    p_report.add_argument("--lint", default=None, help="Dataset CSV/Parquet for the lint section.")
    p_report.add_argument("--target", default=None, help="Target column for the lint section.")
    p_report.add_argument("--split", default=None, help="Split column for the lint section.")
    p_report.add_argument("--slices", default=None, help="Predictions CSV for the slices section.")
    p_report.add_argument("--features", default=None, help="Comma-separated feature columns.")
    p_report.add_argument(
        "--embed",
        nargs=2,
        metavar=("A", "B"),
        default=None,
        help="Two .npy embedding matrices for the embed section.",
    )
    p_report.add_argument("--html", required=True, help="Write the combined HTML report here.")
    p_report.set_defaults(func=_cmd_report)

    return parser


def _read_table(path: str):
    import pandas as pd

    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _split_names(value: str | None) -> list[str] | None:
    if value is None:
        return None
    names = [v.strip() for v in value.split(",") if v.strip()]
    return names or None


def _cmd_lint(args: argparse.Namespace) -> int:
    import json

    from .lint import Linter, select_checks

    if args.update_baseline and not args.baseline:
        print("error: --update-baseline requires --baseline PATH", file=sys.stderr)
        return 2
    try:
        checks = select_checks(_split_names(args.checks), _split_names(args.skip))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    baseline = None
    if args.baseline and not args.update_baseline:
        try:
            with open(args.baseline, encoding="utf-8") as fh:
                baseline = json.load(fh)
        except FileNotFoundError:
            print(
                f"error: baseline {args.baseline!r} not found "
                "(create it with --update-baseline)",
                file=sys.stderr,
            )
            return 2
        except json.JSONDecodeError as exc:
            print(f"error: baseline {args.baseline!r} is not valid JSON: {exc}", file=sys.stderr)
            return 2

    df = _read_table(args.data)
    if args.target is not None and args.target not in df.columns:
        print(f"error: target column {args.target!r} not found", file=sys.stderr)
        return 2
    split = None
    if args.split is not None:
        if args.split not in df.columns:
            print(f"error: split column {args.split!r} not found", file=sys.stderr)
            return 2
        split = df[args.split]
        df = df.drop(columns=[args.split])

    report = Linter(checks, target=args.target).run(df, split=split, task=args.task, seed=args.seed)

    if args.update_baseline:
        baseline = report.to_baseline()
        with open(args.baseline, "w", encoding="utf-8") as fh:
            json.dump(baseline, fh, indent=2, sort_keys=True)
            fh.write("\n")
        print(f"wrote baseline ({len(baseline['findings'])} entries) to {args.baseline}")
    if baseline is not None:
        try:
            report = report.apply_baseline(baseline)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    counts = report.counts()
    suppressed = f", {len(report.suppressed)} suppressed by baseline" if baseline else ""
    print(
        f"ml-xray lint: {len(report)} findings "
        f"(ERROR={counts['ERROR']}, WARN={counts['WARN']}, INFO={counts['INFO']}{suppressed})"
    )
    for f in report.worst(10):
        col = f" [{f.column}]" if f.column else ""
        print(f"  {f.severity.name:5s} {f.check}{col}: {f.message}")

    if args.html:
        report.to_html(args.html)
        print(f"wrote HTML report to {args.html}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report.to_dict(), fh, indent=2, default=str)
        print(f"wrote JSON report to {args.json}")

    if args.fail_on is not None:
        from .lint.base import Severity

        threshold = Severity.from_name(args.fail_on)
        if any(f.severity >= threshold for f in report):
            print(f"gate failed: findings at or above {args.fail_on.upper()}", file=sys.stderr)
            return 1
    return 0


def _load_preds(path: str, features: str | None):
    """Load a predictions CSV into (features_df, y_true, y_pred, y_proba)."""
    df = _read_table(path)
    if "y_true" not in df.columns or "y_pred" not in df.columns:
        raise ValueError("predictions file must contain 'y_true' and 'y_pred' columns")
    y_true = df["y_true"].to_numpy()
    y_pred = df["y_pred"].to_numpy()
    y_proba = df["y_proba"].to_numpy() if "y_proba" in df.columns else None
    reserved = {"y_true", "y_pred", "y_proba"}
    if features:
        cols = [c.strip() for c in features.split(",") if c.strip()]
    else:
        cols = [c for c in df.columns if c not in reserved]
    return df[cols], y_true, y_pred, y_proba


def _cmd_slices(args: argparse.Namespace) -> int:
    from .slices import SliceFinder

    try:
        X, y_true, y_pred, y_proba = _load_preds(args.preds, args.features)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    finder = SliceFinder(
        metric=args.metric,
        max_depth=args.max_depth,
        min_support=args.min_support,
        top_k=args.top_k,
    ).fit(X, y_true, y_pred, y_proba)
    report = finder.report()

    print(
        f"ml-xray slices: {len(report)} underperforming slices "
        f"(metric={report.metric}, baseline={report.baseline:.4g})"
    )
    for s in report.slices[:10]:
        print(
            f"  {s.describe()}  n={s.support}  {report.metric}={s.metric_value:.3g} "
            f"(delta {s.delta:+.3g}, p={s.p_value:.3g})"
        )
    if args.html:
        report.to_html(args.html)
        print(f"wrote HTML report to {args.html}")
    return 0


def _load_ids(path: str | None, n: int):
    if path is None:
        return None
    import pandas as pd

    if path.endswith((".csv", ".parquet")):
        frame = _read_table(path)
        return frame.iloc[:, 0].tolist()
    return pd.read_csv(path, header=None).iloc[:, 0].tolist()


def _cmd_embed_diff(args: argparse.Namespace) -> int:
    import numpy as np

    from .embed import EmbeddingDiff

    a = np.load(args.a)
    b = np.load(args.b)
    ids = _load_ids(args.ids, a.shape[0])

    report = EmbeddingDiff(k=args.k).fit(a, b, ids=ids).report()
    print(
        f"ml-xray embed-diff: neighbor_overlap={report.neighbor_overlap:.3f} "
        f"cluster_stability(ARI)={report.cluster_stability:.3f} "
        f"mean_drift={float(report.per_point_drift.mean()):.3f}"
    )
    print("  top movers: " + ", ".join(str(m) for m in report.movers[:10]))
    if args.html:
        report.to_html(args.html)
        print(f"wrote HTML report to {args.html}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from .report import embed_section, lint_section, render_report, slice_section

    sections: list[str] = []

    if args.lint:
        from .lint import Linter

        df = _read_table(args.lint)
        split = None
        if args.split and args.split in df.columns:
            split = df[args.split]
            df = df.drop(columns=[args.split])
        if args.target is not None and args.target not in df.columns:
            print(f"error: target column {args.target!r} not found", file=sys.stderr)
            return 2
        report = Linter(target=args.target).run(df, split=split)
        sections.append(lint_section(report))

    if args.slices:
        from .slices import SliceFinder

        X, y_true, y_pred, y_proba = _load_preds(args.slices, args.features)
        sreport = SliceFinder().fit(X, y_true, y_pred, y_proba).report()
        sections.append(slice_section(sreport))

    if args.embed:
        import numpy as np

        from .embed import EmbeddingDiff
        from .report import _projection_data_uri

        a, b = np.load(args.embed[0]), np.load(args.embed[1])
        ereport = EmbeddingDiff().fit(a, b).report()
        sections.append(embed_section(ereport, image=_projection_data_uri(ereport)))

    if not sections:
        print("error: provide at least one of --lint, --slices, --embed", file=sys.stderr)
        return 2

    html = render_report(*sections, title="ml-xray — combined report")
    with open(args.html, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"wrote combined HTML report to {args.html}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``ml-xray`` console script.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments to parse (defaults to ``sys.argv[1:]``).

    Returns
    -------
    int
        Process exit code (``0`` success, ``1`` lint gate failed, ``2`` usage
        error).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
