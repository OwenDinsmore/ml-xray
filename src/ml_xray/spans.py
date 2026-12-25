"""``ml_xray.spans`` -- entity / span-level evaluation for sequence labelling (NER).

Token accuracy hides almost everything that matters in span extraction: a model
that tags ``New York City`` as ``[New York] City`` gets two of three tokens right
but zero entities right. :class:`SpanEvaluation` scores *entities*:

* **Decoding** -- BIO (IOB2), IOB1 and BIOES/IOBES tag sequences are decoded
  into ``(doc, start, end, type)`` spans (``end`` exclusive). ``decode="lenient"``
  repairs ill-formed sequences exactly like ``conlleval`` / ``seqeval``'s default
  mode (an orphan ``I-X`` starts an entity); ``decode="strict"`` drops tokens that
  do not form a valid chunk for the declared scheme (``seqeval`` strict mode).
  Either way, every invalid transition is counted (:attr:`SpanReport.tag_issues`)
  so you know how much the decoder had to guess.
* **Scores** -- strict entity precision / recall / F1 (``seqeval``-compatible),
  micro, macro and per type, with document-bootstrap percentile CIs (documents
  are the unit of resampling, so entities in the same sentence stay together).
* **Matching modes** (SemEval-2013 / ``nervaluate`` style, one-to-one):
  ``strict`` (bounds + type), ``exact`` (bounds only), ``type`` (any overlap,
  same type) and ``partial`` (any overlap, exact bounds worth 1, partial 0.5).
  The gap between ``strict`` and ``type`` is the cost of boundary errors; the gap
  between ``strict`` and ``exact`` is the cost of type errors.
* **Error breakdown** -- every unmatched gold/predicted span is assigned to one
  category: ``type`` (same bounds, wrong type), ``boundary`` (overlap, right type,
  wrong bounds), ``boundary_type`` (both wrong), ``merged`` (one prediction covers
  several gold entities), ``split`` (one gold entity predicted as several pieces),
  ``complex`` (many-to-many overlap), ``missed`` and ``spurious``.
* **Type confusion** -- gold type x predicted type from a one-to-one
  type-agnostic overlap matching, with ``(none)`` row/column for spurious/missed.
* **Weak types** -- types whose strict-F1 bootstrap CI lies entirely below the
  overall micro F1, with their dominant error category.

Inputs are either tag sequences (``list[list[str]]``, one list per document /
sentence) or spans: an iterable of ``(doc, start, end, type)`` tuples or a
DataFrame with ``doc, start, end, type`` columns. Span inputs need ``docs`` (the
list of document ids) only when some documents have no spans on either side.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "Span",
    "SpanEvaluation",
    "SpanReport",
    "tags_to_spans",
    "validate_tags",
    "ERROR_CATEGORIES",
    "MATCH_MODES",
]

SCHEMES = ("BIO", "IOB1", "BIOES")
MATCH_MODES = ("strict", "exact", "type", "partial")
ERROR_CATEGORIES = (
    "type",
    "boundary",
    "boundary_type",
    "merged",
    "split",
    "complex",
    "missed",
    "spurious",
)
NONE_LABEL = "(none)"


@dataclass(frozen=True, order=True)
class Span:
    """A labelled span ``[start, end)`` in document ``doc``."""

    doc: object
    start: int
    end: int
    type: str

    def overlap(self, other: Span) -> int:
        return max(0, min(self.end, other.end) - max(self.start, other.start))

    def same_bounds(self, other: Span) -> bool:
        return self.start == other.start and self.end == other.end


# --------------------------------------------------------------------------- #
# Tag decoding
# --------------------------------------------------------------------------- #


def _split_tag(tag: object) -> tuple[str, str]:
    """Return ``(prefix, type)``; ``O`` / empty / None -> ``("O", "")``."""
    if tag is None or (isinstance(tag, float) and np.isnan(tag)):
        return "O", ""
    tag = str(tag).strip()
    if tag in ("", "O"):
        return "O", ""
    for sep in ("-", "_"):
        if len(tag) > 2 and tag[1] == sep and tag[0] in "BIESLU":
            prefix, typ = tag[0], tag[2:]
            # BILOU aliases
            prefix = {"L": "E", "U": "S"}.get(prefix, prefix)
            return prefix, typ
    if tag in ("B", "I", "E", "S"):
        return tag, "_"
    raise ValueError(
        f"cannot parse tag {tag!r}: expected O or <prefix>-<TYPE> with prefix in B/I/E/S"
    )


def _end_of_chunk(prev_tag: str, tag: str, prev_type: str, type_: str) -> bool:
    # conlleval / seqeval default-mode logic
    if prev_tag in ("E", "S"):
        return True
    if prev_tag in ("B", "I") and tag in ("B", "S", "O"):
        return True
    return prev_tag != "O" and prev_type != type_


def _start_of_chunk(prev_tag: str, tag: str, prev_type: str, type_: str) -> bool:
    if tag in ("B", "S"):
        return True
    if prev_tag in ("E", "S", "O") and tag in ("E", "I"):
        return True
    return tag != "O" and prev_type != type_


def _lenient_spans(parsed: list[tuple[str, str]]) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    prev_tag, prev_type, begin = "O", "", 0
    for i, (tag, typ) in enumerate([*parsed, ("O", "")]):
        if _end_of_chunk(prev_tag, tag, prev_type, typ):
            out.append((begin, i, prev_type))
        if _start_of_chunk(prev_tag, tag, prev_type, typ):
            begin = i
        prev_tag, prev_type = tag, typ
    return out


def _strict_spans(parsed: list[tuple[str, str]], scheme: str) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    n = len(parsed)
    if scheme == "IOB1":
        # In IOB1 every lenient chunk is well formed; B- is only a separator.
        return _lenient_spans(parsed)
    i = 0
    while i < n:
        tag, typ = parsed[i]
        if scheme == "BIOES" and tag == "S":
            out.append((i, i + 1, typ))
            i += 1
            continue
        if tag != "B":
            i += 1
            continue
        j = i + 1
        while j < n and parsed[j] == ("I", typ):
            j += 1
        if scheme == "BIO":
            out.append((i, j, typ))
            i = j
            continue
        # BIOES: B I* E required
        if j < n and parsed[j] == ("E", typ):
            out.append((i, j + 1, typ))
            i = j + 1
        else:
            i = j
    return out


def validate_tags(tags: Sequence[object], scheme: str = "BIO") -> Counter:
    """Count invalid transitions in one tag sequence for ``scheme``.

    Returned keys: ``orphan_inside`` (I-/E- that does not continue a same-type
    chunk), ``unclosed`` (BIOES chunk not ended by E-), ``bad_begin`` (IOB1 B-
    not separating two same-type chunks), ``wrong_prefix`` (prefix not used by the
    scheme, e.g. E-/S- in BIO).
    """
    scheme = _check_scheme(scheme)
    parsed = [_split_tag(t) for t in tags]
    issues: Counter = Counter()
    prev_tag, prev_type = "O", ""
    allowed = {"BIO": "BIO", "IOB1": "BIO", "BIOES": "BIOES"}[scheme]
    for i, (tag, typ) in enumerate(parsed):
        if tag not in allowed:
            issues["wrong_prefix"] += 1
        nxt_tag, nxt_type = parsed[i + 1] if i + 1 < len(parsed) else ("O", "")
        continues = prev_type == typ and prev_tag in ("B", "I")
        if scheme == "BIO" and tag == "I" and not continues:
            issues["orphan_inside"] += 1
        elif scheme == "IOB1" and tag == "B" and not (prev_type == typ and prev_tag in "BI"):
            issues["bad_begin"] += 1
        elif scheme == "BIOES":
            if tag in ("I", "E") and not continues:
                issues["orphan_inside"] += 1
            if tag in ("B", "I") and not (nxt_type == typ and nxt_tag in ("I", "E")):
                issues["unclosed"] += 1
        prev_tag, prev_type = tag, typ
    return issues


def _check_scheme(scheme: str) -> str:
    s = str(scheme).upper().replace("IOB2", "BIO").replace("IOBES", "BIOES")
    s = s.replace("BILOU", "BIOES")
    if s not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES} (or IOB2/IOBES/BILOU), got {scheme!r}")
    return s


def tags_to_spans(
    tags: Sequence[object], scheme: str = "BIO", decode: str = "lenient", doc: object = 0
) -> list[Span]:
    """Decode one tag sequence into :class:`Span` objects (``end`` exclusive)."""
    scheme = _check_scheme(scheme)
    if decode not in ("lenient", "strict"):
        raise ValueError(f"decode must be 'lenient' or 'strict', got {decode!r}")
    parsed = [_split_tag(t) for t in tags]
    raw = _lenient_spans(parsed) if decode == "lenient" else _strict_spans(parsed, scheme)
    return [Span(doc, s, e, t) for s, e, t in raw]


# --------------------------------------------------------------------------- #
# Matching
# --------------------------------------------------------------------------- #


def _greedy_match(
    gold: list[Span], pred: list[Span], require_type: bool, require_exact: bool
) -> list[tuple[int, int, float]]:
    """One-to-one matching: exact-bound pairs first, then largest overlap.

    Returns ``(gold_idx, pred_idx, credit)``; credit is 1 for exact bounds and
    0.5 for partial overlaps.
    """
    cands = []
    for gi, g in enumerate(gold):
        for pi, p in enumerate(pred):
            if require_type and g.type != p.type:
                continue
            ov = g.overlap(p)
            if ov <= 0:
                continue
            exact = g.same_bounds(p)
            if require_exact and not exact:
                continue
            # tie-break deterministically: exact > same type > overlap > position
            cands.append((-int(exact), -int(g.type == p.type), -ov, gi, pi, exact))
    cands.sort()
    used_g: set[int] = set()
    used_p: set[int] = set()
    out = []
    for _, _, _, gi, pi, exact in cands:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        out.append((gi, pi, 1.0 if exact else 0.5))
    return out


def _categorise(gold: list[Span], pred: list[Span]) -> list[dict]:
    """Assign every non-exact-match gold/pred span in one doc to an error category."""
    exact = {(gi, pi) for gi, pi, _ in _greedy_match(gold, pred, True, True)}
    g_left = [i for i in range(len(gold)) if i not in {g for g, _ in exact}]
    p_left = [i for i in range(len(pred)) if i not in {p for _, p in exact}]
    # connected components of the overlap graph between leftover spans
    parent = {("g", i): ("g", i) for i in g_left} | {("p", i): ("p", i) for i in p_left}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for gi in g_left:
        for pi in p_left:
            if gold[gi].overlap(pred[pi]) > 0:
                parent[find(("g", gi))] = find(("p", pi))
    comps: dict = {}
    for node in parent:
        comps.setdefault(find(node), []).append(node)
    events = []
    for nodes in comps.values():
        gs = sorted(i for k, i in nodes if k == "g")
        ps = sorted(i for k, i in nodes if k == "p")
        if not ps:
            cat = "missed"
        elif not gs:
            cat = "spurious"
        elif len(gs) == 1 and len(ps) == 1:
            g, p = gold[gs[0]], pred[ps[0]]
            if g.same_bounds(p):
                cat = "type"
            elif g.type == p.type:
                cat = "boundary"
            else:
                cat = "boundary_type"
        elif len(ps) == 1:
            cat = "merged"
        elif len(gs) == 1:
            cat = "split"
        else:
            cat = "complex"
        if cat in ("missed", "spurious"):
            for i in gs or ps:
                events.append(
                    {
                        "category": cat,
                        "gold": [gold[i]] if cat == "missed" else [],
                        "pred": [pred[i]] if cat == "spurious" else [],
                    }
                )
        else:
            events.append(
                {"category": cat, "gold": [gold[i] for i in gs], "pred": [pred[i] for i in ps]}
            )
    return events


# --------------------------------------------------------------------------- #
# Input normalisation
# --------------------------------------------------------------------------- #


def _is_tag_input(y) -> bool:
    if isinstance(y, pd.DataFrame):
        return False
    y = list(y)
    if not y:
        return True
    first = y[0]
    if isinstance(first, Span):
        return False
    if isinstance(first, str):
        raise ValueError(
            "tag input must be a list of tag sequences (one list per document), "
            "not a flat list of tags; wrap it as [tags]"
        )
    seq = list(first)
    if len(seq) == 4 and not isinstance(seq[1], str) and isinstance(seq[3], str):
        # (doc, start, end, type) tuple
        try:
            int(seq[1]), int(seq[2])
            return False
        except (TypeError, ValueError):
            return True
    return True


def _spans_from_records(y) -> list[Span]:
    if isinstance(y, pd.DataFrame):
        missing = {"doc", "start", "end", "type"} - set(y.columns)
        if missing:
            raise ValueError(f"span DataFrame is missing columns {sorted(missing)}")
        rows = y[["doc", "start", "end", "type"]].itertuples(index=False, name=None)
    else:
        rows = (tuple(r) if not isinstance(r, Span) else (r.doc, r.start, r.end, r.type) for r in y)
    out = []
    for r in rows:
        if len(r) != 4:
            raise ValueError(f"span records must be (doc, start, end, type), got {r!r}")
        doc, s, e, t = r
        s, e = int(s), int(e)
        if s < 0 or e <= s:
            raise ValueError(f"invalid span bounds start={s}, end={e} (end is exclusive)")
        out.append(Span(doc, s, e, str(t)))
    dup = [k for k, v in Counter(out).items() if v > 1]
    if dup:
        raise ValueError(f"duplicate span {dup[0]!r}")
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _prf(tp, n_pred, n_gold):
    tp, n_pred, n_gold = (np.asarray(a, dtype=float) for a in (tp, n_pred, n_gold))
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(n_pred > 0, tp / np.where(n_pred > 0, n_pred, 1), 0.0)
        r = np.where(n_gold > 0, tp / np.where(n_gold > 0, n_gold, 1), 0.0)
        f = np.where(p + r > 0, 2 * p * r / np.where(p + r > 0, p + r, 1), 0.0)
    return p, r, f


@dataclass
class SpanReport:
    """Result of :meth:`SpanEvaluation.fit`.

    Attributes
    ----------
    summary : dict
        Headline numbers: micro P/R/F1 (strict) with CIs, macro F1 with CI,
        entity counts, documents, decoding choices.
    by_type : DataFrame
        Per entity type: support (gold), predicted, tp, precision, recall, f1,
        f1 CI, weak flag, dominant error.
    modes : DataFrame
        Micro precision/recall/F1 (with CIs) under each matching mode.
    errors : DataFrame
        Error category counts (events, gold and predicted spans involved).
    error_examples : DataFrame
        One row per error event with the gold and predicted spans involved.
    confusion : DataFrame
        Gold type (rows) x predicted type (columns), ``(none)`` for missed/spurious.
    tag_issues : DataFrame
        Invalid-transition counts per side (only for tag inputs).
    weak_types : list[str]
        Types whose strict-F1 CI upper bound is below the overall micro F1.
    findings : list[str]
        Plain-language summary lines.
    """

    summary: dict
    by_type: pd.DataFrame
    modes: pd.DataFrame
    errors: pd.DataFrame
    error_examples: pd.DataFrame
    confusion: pd.DataFrame
    tag_issues: pd.DataFrame
    weak_types: list[str] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """JSON-safe dictionary (spans rendered as strings)."""

        def frame(df: pd.DataFrame) -> list[dict]:
            out = df.reset_index().to_dict(orient="records") if df.index.name else None
            if out is None:
                out = df.to_dict(orient="records")
            return [{k: _jsonable(v) for k, v in r.items()} for r in out]

        return {
            "summary": {k: _jsonable(v) for k, v in self.summary.items()},
            "by_type": frame(self.by_type),
            "modes": frame(self.modes),
            "errors": frame(self.errors),
            "confusion": {
                str(r): {str(c): int(v) for c, v in row.items()}
                for r, row in self.confusion.iterrows()
            },
            "tag_issues": frame(self.tag_issues),
            "weak_types": list(self.weak_types),
            "findings": list(self.findings),
        }

    def to_markdown(self) -> str:
        s = self.summary
        lines = [
            "## Span evaluation",
            "",
            f"Strict micro F1 **{s['f1']:.3f}** "
            f"[{s['f1_ci'][0]:.3f}, {s['f1_ci'][1]:.3f}] — precision {s['precision']:.3f}, "
            f"recall {s['recall']:.3f}, macro F1 {s['macro_f1']:.3f} "
            f"({s['n_gold']} gold / {s['n_pred']} predicted entities, {s['n_docs']} documents)",
            "",
            "| type | support | predicted | precision | recall | F1 | F1 CI | weak | top error |",
            "|---|---:|---:|---:|---:|---:|---|---|---|",
        ]
        for t, r in self.by_type.iterrows():
            top = "" if pd.isna(r["top_error"]) else r["top_error"]
            lines.append(
                f"| {t} | {r['support']} | {r['predicted']} | {r['precision']:.3f} | "
                f"{r['recall']:.3f} | {r['f1']:.3f} | [{r['f1_lo']:.3f}, {r['f1_hi']:.3f}] | "
                f"{'yes' if r['weak'] else ''} | {top} |"
            )
        lines += ["", "| mode | precision | recall | F1 |", "|---|---:|---:|---:|"]
        for m, r in self.modes.iterrows():
            lines.append(f"| {m} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |")
        lines += ["", "| error | events | gold spans | predicted spans |", "|---|---:|---:|---:|"]
        for c, r in self.errors.iterrows():
            if r["events"]:
                lines.append(f"| {c} | {r['events']} | {r['gold_spans']} | {r['pred_spans']} |")
        if self.findings:
            lines += [""] + [f"- {f}" for f in self.findings]
        return "\n".join(lines) + "\n"


def _jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, Span):
        return f"{v.type}[{v.start}:{v.end}]"
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return v


class SpanEvaluation:
    """Entity-level evaluation of sequence-labelling predictions.

    Parameters
    ----------
    scheme : {"BIO", "IOB1", "BIOES"}
        Tagging scheme of tag inputs (aliases: IOB2, IOBES, BILOU).
    decode : {"lenient", "strict"}
        ``lenient`` = conlleval/seqeval default repair; ``strict`` = drop
        ill-formed chunks (seqeval ``mode="strict"``).
    n_boot : int
        Document-bootstrap replicates for CIs (0 disables CIs).
    ci : float
        Confidence level of percentile intervals.
    min_support : int
        Minimum gold support for a type to be flagged weak.
    random_state : int or None
    max_examples : int
        Error examples kept per category.
    """

    def __init__(
        self,
        scheme: str = "BIO",
        decode: str = "lenient",
        n_boot: int = 1000,
        ci: float = 0.95,
        min_support: int = 5,
        random_state: int | None = 0,
        max_examples: int = 20,
    ):
        self.scheme = _check_scheme(scheme)
        if decode not in ("lenient", "strict"):
            raise ValueError(f"decode must be 'lenient' or 'strict', got {decode!r}")
        if not 0 < ci < 1:
            raise ValueError("ci must be in (0, 1)")
        if n_boot < 0:
            raise ValueError("n_boot must be >= 0")
        self.decode = decode
        self.n_boot = int(n_boot)
        self.ci = float(ci)
        self.min_support = int(min_support)
        self.random_state = random_state
        self.max_examples = int(max_examples)
        self.report_: SpanReport | None = None

    # ------------------------------------------------------------------ #
    def fit(self, y_true, y_pred, docs: Iterable | None = None) -> SpanEvaluation:
        gold_by_doc, pred_by_doc, tag_issues = self._normalise(y_true, y_pred, docs)
        self.report_ = self._evaluate(gold_by_doc, pred_by_doc, tag_issues)
        return self

    def report(self) -> SpanReport:
        if self.report_ is None:
            raise RuntimeError("call fit() first")
        return self.report_

    # ------------------------------------------------------------------ #
    def _normalise(self, y_true, y_pred, docs):
        true_tags, pred_tags = _is_tag_input(y_true), _is_tag_input(y_pred)
        if true_tags != pred_tags:
            raise ValueError("y_true and y_pred must both be tag sequences or both be spans")
        issues_rows = []
        if true_tags:
            yt, yp = [list(s) for s in y_true], [list(s) for s in y_pred]
            if len(yt) != len(yp):
                raise ValueError(f"y_true has {len(yt)} documents but y_pred has {len(yp)}")
            ids = list(docs) if docs is not None else list(range(len(yt)))
            if len(ids) != len(yt):
                raise ValueError("docs must have one id per tag sequence")
            if len(set(ids)) != len(ids):
                raise ValueError("docs ids must be unique")
            gold, pred = {}, {}
            tot = {"gold": Counter(), "pred": Counter()}
            bad_docs = {"gold": 0, "pred": 0}
            n_tok = 0
            for d, t, p in zip(ids, yt, yp):
                if len(t) != len(p):
                    raise ValueError(
                        f"document {d!r}: {len(t)} gold tags but {len(p)} predicted tags"
                    )
                n_tok += len(t)
                gold[d] = tags_to_spans(t, self.scheme, self.decode, d)
                pred[d] = tags_to_spans(p, self.scheme, self.decode, d)
                for side, seq in (("gold", t), ("pred", p)):
                    c = validate_tags(seq, self.scheme)
                    tot[side] += c
                    bad_docs[side] += int(sum(c.values()) > 0)
            for side in ("gold", "pred"):
                row = {"side": side, "documents_affected": bad_docs[side], "tokens": n_tok}
                for k in ("orphan_inside", "unclosed", "bad_begin", "wrong_prefix"):
                    row[k] = int(tot[side].get(k, 0))
                row["total"] = int(sum(tot[side].values()))
                issues_rows.append(row)
        else:
            gs, ps = _spans_from_records(y_true), _spans_from_records(y_pred)
            ids = list(docs) if docs is not None else []
            seen = set(ids)
            for s in [*gs, *ps]:
                if s.doc not in seen:
                    if docs is not None:
                        raise ValueError(f"span document {s.doc!r} not in docs")
                    seen.add(s.doc)
                    ids.append(s.doc)
            gold = {d: [] for d in ids}
            pred = {d: [] for d in ids}
            for s in gs:
                gold[s.doc].append(s)
            for s in ps:
                pred[s.doc].append(s)
            for d in ids:
                gold[d].sort()
                pred[d].sort()
        tag_issues = pd.DataFrame(issues_rows)
        if not tag_issues.empty:
            tag_issues = tag_issues.set_index("side")
        return gold, pred, tag_issues

    # ------------------------------------------------------------------ #
    def _evaluate(self, gold_by_doc, pred_by_doc, tag_issues) -> SpanReport:
        docs = list(gold_by_doc)
        n_docs = len(docs)
        if n_docs == 0:
            raise ValueError("no documents to evaluate")
        types = sorted(
            {s.type for d in docs for s in gold_by_doc[d]}
            | {s.type for d in docs for s in pred_by_doc[d]}
        )
        tix = {t: i for i, t in enumerate(types)}
        n_t = len(types)
        # per-doc counts: [tp, n_pred, n_gold] per type (strict)
        per_type = np.zeros((n_docs, max(n_t, 1), 3))
        # per-doc mode counts: [credit, n_pred, n_gold]
        per_mode = np.zeros((n_docs, len(MATCH_MODES), 3))
        err_counts = {c: [0, 0, 0] for c in ERROR_CATEGORIES}
        err_by_type: dict[str, Counter] = {t: Counter() for t in types}
        examples: dict[str, list] = {c: [] for c in ERROR_CATEGORIES}
        conf_labels = [*types, NONE_LABEL]
        conf = np.zeros((len(conf_labels), len(conf_labels)), dtype=int)
        cix = {t: i for i, t in enumerate(conf_labels)}

        mode_rules = {
            "strict": (True, True),
            "exact": (False, True),
            "type": (True, False),
            "partial": (False, False),
        }
        for di, d in enumerate(docs):
            g, p = gold_by_doc[d], pred_by_doc[d]
            for s in g:
                per_type[di, tix[s.type], 2] += 1
            for s in p:
                per_type[di, tix[s.type], 1] += 1
            for mi, m in enumerate(MATCH_MODES):
                req_type, req_exact = mode_rules[m]
                matches = _greedy_match(g, p, req_type, req_exact)
                if m == "partial":
                    credit = sum(c for _, _, c in matches)
                else:
                    credit = len(matches)
                per_mode[di, mi] = (credit, len(p), len(g))
                if m == "strict":
                    for gi, _, _ in matches:
                        per_type[di, tix[g[gi].type], 0] += 1
                if m == "partial":
                    mg = {gi for gi, _, _ in matches}
                    mp = {pi for _, pi, _ in matches}
                    for gi, pi, _ in matches:
                        conf[cix[g[gi].type], cix[p[pi].type]] += 1
                    for gi in set(range(len(g))) - mg:
                        conf[cix[g[gi].type], cix[NONE_LABEL]] += 1
                    for pi in set(range(len(p))) - mp:
                        conf[cix[NONE_LABEL], cix[p[pi].type]] += 1
            for ev in _categorise(g, p):
                c = ev["category"]
                err_counts[c][0] += 1
                err_counts[c][1] += len(ev["gold"])
                err_counts[c][2] += len(ev["pred"])
                for t in {s.type for s in ev["gold"]} | {s.type for s in ev["pred"]}:
                    err_by_type[t][c] += 1
                if len(examples[c]) < self.max_examples:
                    examples[c].append(
                        {
                            "doc": d,
                            "category": c,
                            "gold": "; ".join(f"{s.type}[{s.start}:{s.end}]" for s in ev["gold"]),
                            "pred": "; ".join(f"{s.type}[{s.start}:{s.end}]" for s in ev["pred"]),
                        }
                    )

        # ---- point estimates
        tot_t = per_type.sum(axis=0)
        p_t, r_t, f_t = _prf(tot_t[:, 0], tot_t[:, 1], tot_t[:, 2])
        tot_m = per_mode.sum(axis=0)
        p_m, r_m, f_m = _prf(tot_m[:, 0], tot_m[:, 1], tot_m[:, 2])
        micro_p, micro_r, micro_f = p_m[0], r_m[0], f_m[0]
        macro_f = float(f_t[:n_t].mean()) if n_t else 0.0

        # ---- document bootstrap
        alpha = (1 - self.ci) / 2
        nan2 = (np.nan, np.nan)
        type_ci = np.full((max(n_t, 1), 2), np.nan)
        mode_ci = {k: np.full((len(MATCH_MODES), 2), np.nan) for k in ("p", "r", "f")}
        macro_ci = nan2
        if self.n_boot > 0 and n_docs > 1:
            rng = np.random.default_rng(self.random_state)
            boot_t = np.empty((self.n_boot, max(n_t, 1), 3))
            boot_m = np.empty((self.n_boot, len(MATCH_MODES), 3))
            chunk = max(1, min(self.n_boot, 2_000_000 // max(n_docs, 1)))
            flat_t = per_type.reshape(n_docs, -1)
            flat_m = per_mode.reshape(n_docs, -1)
            for b0 in range(0, self.n_boot, chunk):
                b1 = min(self.n_boot, b0 + chunk)
                idx = rng.integers(0, n_docs, size=(b1 - b0, n_docs))
                w = np.zeros((b1 - b0, n_docs))
                np.add.at(w, (np.arange(b1 - b0)[:, None], idx), 1.0)
                boot_t[b0:b1] = (w @ flat_t).reshape(b1 - b0, max(n_t, 1), 3)
                boot_m[b0:b1] = (w @ flat_m).reshape(b1 - b0, len(MATCH_MODES), 3)
            _, _, bf_t = _prf(boot_t[..., 0], boot_t[..., 1], boot_t[..., 2])
            bp_m, br_m, bf_m = _prf(boot_m[..., 0], boot_m[..., 1], boot_m[..., 2])
            q = [alpha, 1 - alpha]
            type_ci = np.quantile(bf_t, q, axis=0).T
            for k, arr in (("p", bp_m), ("r", br_m), ("f", bf_m)):
                mode_ci[k] = np.quantile(arr, q, axis=0).T
            if n_t:
                # macro over types present (gold or pred) in the replicate
                present = (boot_t[..., 1] + boot_t[..., 2]) > 0
                with np.errstate(invalid="ignore"):
                    bmacro = np.where(present, bf_t, 0).sum(axis=1) / np.maximum(
                        present.sum(axis=1), 1
                    )
                macro_ci = tuple(float(x) for x in np.quantile(bmacro, q))

        # ---- tables
        rows = []
        weak = []
        for t in types:
            i = tix[t]
            support = int(tot_t[i, 2])
            top = err_by_type[t].most_common(1)
            is_weak = bool(
                support >= self.min_support
                and np.isfinite(type_ci[i, 1])
                and type_ci[i, 1] < micro_f
            )
            if is_weak:
                weak.append(t)
            rows.append(
                {
                    "type": t,
                    "support": support,
                    "predicted": int(tot_t[i, 1]),
                    "tp": int(tot_t[i, 0]),
                    "precision": float(p_t[i]),
                    "recall": float(r_t[i]),
                    "f1": float(f_t[i]),
                    "f1_lo": float(type_ci[i, 0]),
                    "f1_hi": float(type_ci[i, 1]),
                    "weak": is_weak,
                    "top_error": top[0][0] if top else None,
                }
            )
        by_type = pd.DataFrame(
            rows,
            columns=[
                "type",
                "support",
                "predicted",
                "tp",
                "precision",
                "recall",
                "f1",
                "f1_lo",
                "f1_hi",
                "weak",
                "top_error",
            ],
        ).set_index("type")
        modes = pd.DataFrame(
            {
                "matched": tot_m[:, 0],
                "predicted": tot_m[:, 1].astype(int),
                "gold": tot_m[:, 2].astype(int),
                "precision": p_m,
                "precision_lo": mode_ci["p"][:, 0],
                "precision_hi": mode_ci["p"][:, 1],
                "recall": r_m,
                "recall_lo": mode_ci["r"][:, 0],
                "recall_hi": mode_ci["r"][:, 1],
                "f1": f_m,
                "f1_lo": mode_ci["f"][:, 0],
                "f1_hi": mode_ci["f"][:, 1],
            },
            index=pd.Index(MATCH_MODES, name="mode"),
        )
        errors = pd.DataFrame(
            [
                {"category": c, "events": v[0], "gold_spans": v[1], "pred_spans": v[2]}
                for c, v in err_counts.items()
            ]
        ).set_index("category")
        error_examples = pd.DataFrame(
            [e for c in ERROR_CATEGORIES for e in examples[c]],
            columns=["doc", "category", "gold", "pred"],
        )
        confusion = pd.DataFrame(conf, index=conf_labels, columns=conf_labels)
        confusion.index.name = "gold"
        confusion.columns.name = "pred"
        n_gold, n_pred = int(tot_m[0, 2]), int(tot_m[0, 1])
        summary = {
            "precision": float(micro_p),
            "recall": float(micro_r),
            "f1": float(micro_f),
            "precision_ci": tuple(float(x) for x in mode_ci["p"][0]),
            "recall_ci": tuple(float(x) for x in mode_ci["r"][0]),
            "f1_ci": tuple(float(x) for x in mode_ci["f"][0]),
            "macro_f1": macro_f,
            "macro_f1_ci": macro_ci,
            "n_gold": n_gold,
            "n_pred": n_pred,
            "n_correct": int(tot_m[0, 0]),
            "n_docs": n_docs,
            "n_types": n_t,
            "scheme": self.scheme,
            "decode": self.decode,
            "ci": self.ci,
            "n_boot": self.n_boot if n_docs > 1 else 0,
        }
        report = SpanReport(
            summary=summary,
            by_type=by_type,
            modes=modes,
            errors=errors,
            error_examples=error_examples,
            confusion=confusion,
            tag_issues=tag_issues,
            weak_types=weak,
        )
        report.findings = self._findings(report)
        return report

    # ------------------------------------------------------------------ #
    def _findings(self, r: SpanReport) -> list[str]:
        s = r.summary
        out = [
            f"Strict entity F1 {s['f1']:.3f} (P {s['precision']:.3f}, R {s['recall']:.3f}) "
            f"over {s['n_gold']} gold entities in {s['n_docs']} documents."
        ]
        f_type, f_exact = r.modes.loc["type", "f1"], r.modes.loc["exact", "f1"]
        if f_type - s["f1"] >= 0.02:
            out.append(
                f"Boundary errors cost {f_type - s['f1']:.3f} F1: with overlap-tolerant "
                f"matching (same type) F1 would be {f_type:.3f}."
            )
        if f_exact - s["f1"] >= 0.02:
            out.append(
                f"Type errors cost {f_exact - s['f1']:.3f} F1: ignoring types, exact-bound "
                f"F1 would be {f_exact:.3f}."
            )
        errs = r.errors["events"]
        if errs.sum():
            top = errs.idxmax()
            out.append(f"Most common error: {top} ({int(errs[top])} of {int(errs.sum())} events).")
        for t in r.weak_types:
            row = r.by_type.loc[t]
            out.append(
                f"Weak type {t}: F1 {row['f1']:.3f} [{row['f1_lo']:.3f}, {row['f1_hi']:.3f}] "
                f"below overall {s['f1']:.3f} (support {row['support']}, "
                f"mostly {row['top_error']})."
            )
        if not r.tag_issues.empty and "total" in r.tag_issues:
            pred_bad = int(r.tag_issues.loc["pred", "total"])
            if pred_bad:
                out.append(
                    f"{pred_bad} invalid {self.scheme} transitions in predictions "
                    f"({int(r.tag_issues.loc['pred', 'documents_affected'])} documents) were "
                    f"{'repaired conlleval-style' if self.decode == 'lenient' else 'dropped'}."
                )
            gold_bad = int(r.tag_issues.loc["gold", "total"])
            if gold_bad:
                out.append(
                    f"Gold labels contain {gold_bad} invalid {self.scheme} transitions; check "
                    "the scheme setting or the annotation export."
                )
        return out
