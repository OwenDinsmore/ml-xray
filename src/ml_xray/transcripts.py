"""``ml_xray.transcripts`` -- error analysis for speech-to-text / OCR transcripts.

A single corpus WER number says little about *what* a recogniser gets wrong.
:class:`TranscriptEval` takes reference and hypothesis transcripts (it never
runs or trains a model) and answers:

* **How good is it?** -- corpus word error rate (WER), character error rate
  (CER), sentence error rate and the substitution / deletion / insertion
  rates, each with utterance-bootstrap confidence intervals (utterances are
  the independent unit, not words). WER before normalisation is reported too,
  so a score that moves a lot with casing/punctuation is flagged.
* **What kind of errors?** -- the edit-distance alignment of every utterance
  (hits, substitutions, deletions, insertions), the most frequent substitution
  pairs, the most deleted and inserted words, and per-word recall with Wilson
  intervals for frequent reference words.
* **Hallucinations and dropouts** -- empty outputs for non-empty references,
  insertion bursts (more inserted words than the reference has), and
  repetition loops (an n-gram repeated ``loop_repeats`` times in a row that the
  reference does not repeat) -- classic failure modes of seq2seq recognisers.
* **For whom?** -- WER per declared group (speaker, accent, device, channel)
  with bootstrap CIs, tested against the rest of the corpus with a label
  permutation test (BH-corrected) -> ``group_gap``; WER by reference length.
* **Is the candidate better?** -- with ``candidate=`` hypotheses for the same
  utterances, a paired bootstrap CI for the WER difference and a sign-flip
  permutation test on per-utterance error differences, plus win/loss counts.

Example
-------
>>> from ml_xray.transcripts import TranscriptEval
>>> report = TranscriptEval().fit(refs, hyps, groups=speaker)
>>> print(report.summary())
>>> report.substitutions.head()     # most frequent (ref -> hyp) swaps
>>> report.groups.query("gap_flag")
>>> report.alignment(0)             # aligned ops for utterance 0
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

__all__ = [
    "TranscriptEval",
    "TranscriptReport",
    "TranscriptFinding",
    "align",
    "edit_distance",
    "normalize_text",
    "word_error_rate",
]

_SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}
_WS = re.compile(r"\s+")


# --------------------------------------------------------------------------- #
# Text + alignment primitives
# --------------------------------------------------------------------------- #


def normalize_text(text: Any) -> str:
    """Lowercase, NFKC-normalise, turn punctuation into spaces (keeping
    apostrophes inside words, e.g. ``don't``) and collapse whitespace."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    s = unicodedata.normalize("NFKC", str(text)).lower()
    chars = []
    for i, ch in enumerate(s):
        if unicodedata.category(ch).startswith("P"):
            inner = 0 < i < len(s) - 1 and s[i - 1].isalnum() and s[i + 1].isalnum()
            chars.append(ch if ch in "'\u2019" and inner else " ")
        else:
            chars.append(ch)
    return _WS.sub(" ", "".join(chars)).strip()


def _raw_text(text: Any) -> str:
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    return _WS.sub(" ", str(text)).strip()


def _dp(r: np.ndarray, h: np.ndarray, keep: bool) -> tuple[int, np.ndarray | None]:
    """Levenshtein DP over integer-coded sequences, one numpy row at a time.

    Within a row the insertion recurrence ``cur[j] = min(cur[j], cur[j-1] + 1)``
    is solved with a running minimum of ``cur - j``.
    """
    m = len(h)
    j = np.arange(m + 1)
    prev = j.copy()
    rows = [prev] if keep else None
    for i in range(1, len(r) + 1):
        cur = np.empty(m + 1, dtype=np.int64)
        cur[0] = i
        if m:
            cost = (h != r[i - 1]).astype(np.int64)
            cur[1:] = np.minimum(prev[1:] + 1, prev[:-1] + cost)
            cur = np.minimum.accumulate(cur - j) + j
        prev = cur
        if keep:
            rows.append(cur)
    mat = np.vstack(rows) if keep else None
    return int(prev[m]), mat


def _encode(*seqs: Sequence[Any]) -> list[np.ndarray]:
    vocab: dict[Any, int] = {}
    return [np.array([vocab.setdefault(t, len(vocab)) for t in s], dtype=np.int64) for s in seqs]


def edit_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Levenshtein distance between two token (or character) sequences."""
    ra, rb = _encode(a, b)
    return _dp(ra, rb, keep=False)[0]


def align(ref: Sequence[Any], hyp: Sequence[Any]) -> list[tuple[str, Any, Any]]:
    """Minimum-edit alignment as ``(op, ref_token, hyp_token)`` tuples.

    ``op`` is ``"hit"``, ``"sub"``, ``"del"`` (ref token missing; hyp is
    ``None``) or ``"ins"`` (extra hyp token; ref is ``None``). Ties prefer the
    diagonal, then deletions, matching common WER tooling.
    """
    ref, hyp = list(ref), list(hyp)
    r, h = _encode(ref, hyp)
    _, d = _dp(r, h, keep=True)
    i, j = len(ref), len(hyp)
    ops: list[tuple[str, Any, Any]] = []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            ops.append(("hit" if r[i - 1] == h[j - 1] else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            ops.append(("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1]))
            j -= 1
    return ops[::-1]


def word_error_rate(
    references: Sequence[Any],
    hypotheses: Sequence[Any],
    normalize: str | Callable[[Any], str] | None = "basic",
) -> float:
    """Corpus WER: total word edits / total reference words."""
    norm_fn = _norm_fn(normalize)
    errs = tot = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        rt, ht = norm_fn(ref).split(), norm_fn(hyp).split()
        errs += edit_distance(rt, ht)
        tot += len(rt)
    return errs / tot if tot else float("nan")


def _norm_fn(normalize: str | Callable[[Any], str] | None) -> Callable[[Any], str]:
    if normalize is None or normalize == "none":
        return _raw_text
    if normalize == "basic":
        return normalize_text
    if callable(normalize):
        return lambda t: _raw_text(normalize(t))
    raise ValueError("normalize must be 'basic', 'none', None or a callable")


def _max_loop(tokens: list[str], max_n: int = 3) -> tuple[int, tuple[str, ...]]:
    """Longest run of an n-gram (n <= max_n) repeated back to back."""
    best, gram = 1, ()
    L = len(tokens)
    for n in range(1, max_n + 1):
        for start in range(n):
            run = 1
            for k in range(start + n, L - n + 1, n):
                if tokens[k : k + n] == tokens[k - n : k]:
                    run += 1
                    if run > best:
                        best, gram = run, tuple(tokens[k : k + n])
                else:
                    run = 1
    return best, gram


# --------------------------------------------------------------------------- #
# Stats helpers
# --------------------------------------------------------------------------- #


def _wilson(k: float, n: float, alpha: float) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - hw), min(1.0, c + hw))


def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        f = float(x)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


@dataclass
class TranscriptFinding:
    severity: str
    code: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "details": _jsonable(self.details),
        }


@dataclass
class TranscriptReport:
    """Result of :meth:`TranscriptEval.fit`.

    Attributes
    ----------
    metrics : DataFrame
        ``wer``, ``cer``, ``ser``, ``sub_rate``, ``del_rate``, ``ins_rate`` and
        ``raw_wer`` (before normalisation) with utterance-bootstrap CIs.
    utterances : DataFrame
        One row per utterance: word/char counts, hits/S/D/I, per-utterance WER
        and the hallucination / loop / empty-output flags.
    substitutions, deletions, insertions : DataFrame
        Most frequent error tokens (``top_k`` rows each).
    words : DataFrame
        Per frequent reference word: occurrences, recall with Wilson CI,
        substitution and deletion counts and the most common replacement.
    groups : DataFrame
        Per group (if ``groups`` given): WER with CI, gap vs rest, permutation
        p / BH q and ``gap_flag``.
    lengths : DataFrame
        WER by reference-length bin with CIs.
    comparison : dict
        Candidate vs primary hypotheses (empty when no candidate).
    findings : list of TranscriptFinding
    """

    n: int
    n_ref_words: int
    metrics: pd.DataFrame
    utterances: pd.DataFrame
    substitutions: pd.DataFrame
    deletions: pd.DataFrame
    insertions: pd.DataFrame
    words: pd.DataFrame
    groups: pd.DataFrame
    lengths: pd.DataFrame
    comparison: dict[str, Any]
    findings: list[TranscriptFinding]
    _ref_tokens: list[list[str]] = field(repr=False, default_factory=list)
    _hyp_tokens: list[list[str]] = field(repr=False, default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(f.severity == "error" for f in self.findings)

    def __bool__(self) -> bool:
        return self.ok

    def metric(self, name: str) -> float:
        return float(self.metrics.set_index("metric").loc[name, "estimate"])

    def alignment(self, i: int) -> list[tuple[str, Any, Any]]:
        """Aligned ``(op, ref, hyp)`` tuples for utterance ``i``."""
        return align(self._ref_tokens[i], self._hyp_tokens[i])

    def worst(self, k: int = 10) -> pd.DataFrame:
        """Utterances contributing the most word errors."""
        return self.utterances.sort_values(["errors", "wer"], ascending=False).head(k)

    def flagged(self) -> pd.DataFrame:
        u = self.utterances
        return u[u["hallucination"] | u["loop"] | u["empty_output"]]

    def summary(self) -> str:
        lines = [f"TranscriptEval: {self.n} utterances, {self.n_ref_words} reference words"]
        for _, r in self.metrics.iterrows():
            lines.append(
                f"  {r['metric']:<9} {r['estimate']:.4f}  [{r['ci_low']:.4f}, {r['ci_high']:.4f}]"
            )
        if len(self.substitutions):
            top = ", ".join(
                f"{a}->{b} ({c})"
                for a, b, c in self.substitutions[["ref", "hyp", "count"]]
                .head(5)
                .itertuples(index=False)
            )
            lines.append(f"  top substitutions: {top}")
        if len(self.groups):
            lines.append("  WER by group:")
            for _, r in self.groups.iterrows():
                flag = "  <- gap" if r["gap_flag"] else ""
                lines.append(
                    f"    {r['group']}: {r['wer']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}] "
                    f"n={int(r['n_utterances'])} q={r['q_value']:.3g}{flag}"
                )
        c = self.comparison
        if c:
            lines.append(
                f"  candidate WER {c['wer_candidate']:.4f} vs {c['wer_primary']:.4f}: "
                f"diff {c['diff']:+.4f} [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] "
                f"p={c['p_value']:.3g} (wins {c['wins']}, losses {c['losses']})"
            )
        if self.findings:
            lines.append("Findings:")
            for f in sorted(self.findings, key=lambda f: _SEVERITY_ORDER[f.severity]):
                lines.append(f"  [{f.severity}] {f.code}: {f.message}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            {
                "n": self.n,
                "n_ref_words": self.n_ref_words,
                "metrics": self.metrics.to_dict(orient="records"),
                "substitutions": self.substitutions.to_dict(orient="records"),
                "deletions": self.deletions.to_dict(orient="records"),
                "insertions": self.insertions.to_dict(orient="records"),
                "words": self.words.to_dict(orient="records"),
                "groups": self.groups.to_dict(orient="records"),
                "lengths": self.lengths.to_dict(orient="records"),
                "comparison": self.comparison,
                "findings": [f.to_dict() for f in self.findings],
                "ok": self.ok,
            }
        )

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def to_markdown(self) -> str:
        out = ["## Transcript errors", "", "| metric | estimate | CI |", "| --- | --- | --- |"]
        for _, r in self.metrics.iterrows():
            out.append(
                f"| {r['metric']} | {r['estimate']:.4f} | "
                f"{r['ci_low']:.4f} – {r['ci_high']:.4f} |"
            )
        if len(self.groups):
            out += [
                "",
                "| group | utterances | WER | CI | q | gap |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
            for _, r in self.groups.iterrows():
                out.append(
                    f"| {r['group']} | {int(r['n_utterances'])} | {r['wer']:.4f} | "
                    f"{r['ci_low']:.4f} – {r['ci_high']:.4f} | {r['q_value']:.3g} | "
                    f"{'yes' if r['gap_flag'] else ''} |"
                )
        if len(self.substitutions):
            out += ["", "| reference | hypothesis | count |", "| --- | --- | --- |"]
            for _, r in self.substitutions.head(10).iterrows():
                out.append(f"| {r['ref']} | {r['hyp']} | {int(r['count'])} |")
        if self.findings:
            out += ["", "**Findings**", ""]
            for f in sorted(self.findings, key=lambda f: _SEVERITY_ORDER[f.severity]):
                out.append(f"- **{f.severity}** `{f.code}`: {f.message}")
        return "\n".join(out)

    def plot(self, kind: str = "errors", ax: Any = None) -> Any:
        """``kind="errors"``: S/D/I rates; ``"groups"``: WER per group with CIs;
        ``"lengths"``: WER by reference length."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4))
        if kind == "errors":
            m = self.metrics.set_index("metric").loc[["sub_rate", "del_rate", "ins_rate"]]
            yerr = np.vstack([m["estimate"] - m["ci_low"], m["ci_high"] - m["estimate"]])
            ax.bar(["substitutions", "deletions", "insertions"], m["estimate"], yerr=yerr)
            ax.set_ylabel("errors per reference word")
        elif kind in ("groups", "lengths"):
            df = self.groups if kind == "groups" else self.lengths
            if not len(df):
                raise ValueError(f"no {kind} to plot")
            labels = df["group" if kind == "groups" else "bin"].astype(str)
            yerr = np.vstack([df["wer"] - df["ci_low"], df["ci_high"] - df["wer"]])
            ax.bar(labels, df["wer"], yerr=yerr, color="#4C72B0")
            ax.axhline(self.metric("wer"), color="k", ls="--", lw=1, label="corpus WER")
            ax.set_ylabel("WER")
            ax.legend()
            ax.tick_params(axis="x", rotation=45)
        else:
            raise ValueError("kind must be 'errors', 'groups' or 'lengths'")
        return ax


# --------------------------------------------------------------------------- #
# Evaluator
# --------------------------------------------------------------------------- #


class TranscriptEval:
    """Error analysis of speech-recognition / OCR transcripts.

    Parameters
    ----------
    normalize : "basic", "none"/None or callable
        Text normalisation applied to both sides before scoring ("basic":
        lowercase, NFKC, punctuation stripped). ``raw_wer`` always uses
        whitespace-only normalisation.
    n_bootstrap : int
        Utterance-bootstrap replicates for CIs.
    n_permutations : int
        Permutations for the group-gap and candidate tests.
    alpha : float
        1 - confidence level and the significance level for findings.
    min_group_utterances : int
        Groups with fewer utterances are reported but not tested.
    min_gap : float
        Minimum absolute WER gap vs the rest for ``gap_flag`` (besides BH q).
    loop_repeats : int
        An n-gram (n <= 3) repeated this many times back to back in the
        hypothesis, but not in the reference, marks a repetition loop.
    min_word_count : int
        Reference words with fewer occurrences are left out of ``words``.
    top_k : int
        Rows kept in the substitution / deletion / insertion tables.
    random_state : int or None
    """

    def __init__(
        self,
        normalize: str | Callable[[Any], str] | None = "basic",
        n_bootstrap: int = 1000,
        n_permutations: int = 2000,
        alpha: float = 0.05,
        min_group_utterances: int = 20,
        min_gap: float = 0.02,
        loop_repeats: int = 4,
        min_word_count: int = 10,
        top_k: int = 20,
        random_state: int | None = 0,
    ):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if n_bootstrap < 1 or n_permutations < 1:
            raise ValueError("n_bootstrap and n_permutations must be >= 1")
        if loop_repeats < 2:
            raise ValueError("loop_repeats must be >= 2")
        self._norm = _norm_fn(normalize)
        self.normalize = normalize
        self.n_bootstrap = n_bootstrap
        self.n_permutations = n_permutations
        self.alpha = alpha
        self.min_group_utterances = min_group_utterances
        self.min_gap = min_gap
        self.loop_repeats = loop_repeats
        self.min_word_count = min_word_count
        self.top_k = top_k
        self.random_state = random_state

    # ------------------------------------------------------------------ #

    def fit(
        self,
        references: Sequence[Any],
        hypotheses: Sequence[Any],
        groups: Sequence[Any] | None = None,
        candidate: Sequence[Any] | None = None,
    ) -> TranscriptReport:
        refs, hyps = list(references), list(hypotheses)
        n = len(refs)
        if n == 0:
            raise ValueError("no utterances")
        if len(hyps) != n:
            raise ValueError(f"{n} references but {len(hyps)} hypotheses")
        if groups is not None and len(groups) != n:
            raise ValueError("groups must have one entry per utterance")
        if candidate is not None and len(candidate) != n:
            raise ValueError("candidate must have one hypothesis per utterance")
        rng = np.random.default_rng(self.random_state)

        rtok = [self._norm(r).split() for r in refs]
        htok = [self._norm(h).split() for h in hyps]
        if sum(map(len, rtok)) == 0:
            raise ValueError("all references are empty after normalisation")

        rows, sub_c, del_c, ins_c = [], Counter(), Counter(), Counter()
        word_occ, word_hit, word_sub, word_del = Counter(), Counter(), Counter(), Counter()
        word_repl: dict[str, Counter] = {}
        for i in range(n):
            rt, ht = rtok[i], htok[i]
            cnt = Counter()
            for op, a, b in align(rt, ht):
                cnt[op] += 1
                if a is not None:
                    word_occ[a] += 1
                if op == "hit":
                    word_hit[a] += 1
                elif op == "sub":
                    sub_c[(a, b)] += 1
                    word_sub[a] += 1
                    word_repl.setdefault(a, Counter())[b] += 1
                elif op == "del":
                    del_c[a] += 1
                    word_del[a] += 1
                else:
                    ins_c[b] += 1
            rs, hs = " ".join(rt), " ".join(ht)
            cer_err = edit_distance(rs, hs)
            raw_r, raw_h = _raw_text(refs[i]).split(), _raw_text(hyps[i]).split()
            loop_n, loop_gram = _max_loop(ht)
            ref_loop, _ = _max_loop(rt)
            loop = loop_n >= self.loop_repeats and loop_n > ref_loop
            errors = cnt["sub"] + cnt["del"] + cnt["ins"]
            rows.append(
                {
                    "ref_words": len(rt),
                    "hyp_words": len(ht),
                    "hits": cnt["hit"],
                    "substitutions": cnt["sub"],
                    "deletions": cnt["del"],
                    "insertions": cnt["ins"],
                    "errors": errors,
                    "wer": errors / len(rt) if rt else float("nan"),
                    "ref_chars": len(rs),
                    "char_errors": cer_err,
                    "raw_ref_words": len(raw_r),
                    "raw_errors": edit_distance(raw_r, raw_h),
                    "empty_output": len(rt) > 0 and len(ht) == 0,
                    "hallucination": cnt["ins"] >= max(3, len(rt)),
                    "loop": loop,
                    "loop_ngram": " ".join(loop_gram) if loop else "",
                    "reference": rs,
                    "hypothesis": hs,
                }
            )
        utt = pd.DataFrame(rows)
        if groups is not None:
            utt.insert(0, "group", pd.Series(list(groups), dtype=object).astype(str).values)

        N = utt["ref_words"].to_numpy(float)
        E = utt["errors"].to_numpy(float)
        idx = rng.integers(0, n, size=(self.n_bootstrap, n))

        metrics = self._metrics(utt, idx)
        tables = self._tables(
            sub_c, del_c, ins_c, word_occ, word_hit, word_sub, word_del, word_repl
        )
        group_df = self._groups(utt, rng) if groups is not None else _empty_groups()
        length_df = self._lengths(utt, rng)
        comparison = self._compare(rtok, E, N, candidate, idx, rng) if candidate is not None else {}
        report = TranscriptReport(
            n=n,
            n_ref_words=int(N.sum()),
            metrics=metrics,
            utterances=utt,
            substitutions=tables[0],
            deletions=tables[1],
            insertions=tables[2],
            words=tables[3],
            groups=group_df,
            lengths=length_df,
            comparison=comparison,
            findings=[],
            _ref_tokens=rtok,
            _hyp_tokens=htok,
        )
        report.findings = self._findings(report)
        return report

    # ------------------------------------------------------------------ #

    def _ci(self, boot: np.ndarray) -> tuple[float, float]:
        boot = boot[~np.isnan(boot)]
        if not len(boot):
            return (float("nan"), float("nan"))
        lo, hi = np.quantile(boot, [self.alpha / 2, 1 - self.alpha / 2])
        return float(lo), float(hi)

    def _metrics(self, utt: pd.DataFrame, idx: np.ndarray) -> pd.DataFrame:
        N = utt["ref_words"].to_numpy(float)
        C = utt["ref_chars"].to_numpy(float)
        nb = N[idx].sum(1)
        defs = {
            "wer": (utt["errors"], N, nb),
            "cer": (utt["char_errors"], C, C[idx].sum(1)),
            "sub_rate": (utt["substitutions"], N, nb),
            "del_rate": (utt["deletions"], N, nb),
            "ins_rate": (utt["insertions"], N, nb),
        }
        out = []
        for name, (num, den, den_b) in defs.items():
            num = num.to_numpy(float)
            est = num.sum() / den.sum() if den.sum() else float("nan")
            lo, hi = self._ci(_ratio(num[idx].sum(1), den_b))
            out.append({"metric": name, "estimate": est, "ci_low": lo, "ci_high": hi})
        wrong = (utt["errors"] > 0).to_numpy(float)
        lo, hi = self._ci(wrong[idx].mean(1))
        out.append({"metric": "ser", "estimate": wrong.mean(), "ci_low": lo, "ci_high": hi})
        rn = utt["raw_errors"].to_numpy(float)
        rd = utt["raw_ref_words"].to_numpy(float)
        lo, hi = self._ci(_ratio(rn[idx].sum(1), rd[idx].sum(1)))
        est = rn.sum() / rd.sum() if rd.sum() else float("nan")
        out.append({"metric": "raw_wer", "estimate": est, "ci_low": lo, "ci_high": hi})
        return pd.DataFrame(out)

    def _tables(self, sub_c, del_c, ins_c, occ, hit, wsub, wdel, repl) -> tuple[pd.DataFrame, ...]:
        k = self.top_k
        subs = pd.DataFrame(
            [{"ref": a, "hyp": b, "count": c} for (a, b), c in sub_c.most_common(k)],
            columns=["ref", "hyp", "count"],
        )
        dels = pd.DataFrame(
            [
                {"word": w, "count": c, "share_of_occurrences": c / occ[w]}
                for w, c in del_c.most_common(k)
            ],
            columns=["word", "count", "share_of_occurrences"],
        )
        ins = pd.DataFrame(
            [{"word": w, "count": c} for w, c in ins_c.most_common(k)], columns=["word", "count"]
        )
        wrows = []
        for w, o in occ.items():
            if o < self.min_word_count:
                continue
            lo, hi = _wilson(hit[w], o, self.alpha)
            top = repl[w].most_common(1)[0][0] if w in repl else ""
            wrows.append(
                {
                    "word": w,
                    "occurrences": o,
                    "recall": hit[w] / o,
                    "ci_low": lo,
                    "ci_high": hi,
                    "substituted": wsub[w],
                    "deleted": wdel[w],
                    "top_replacement": top,
                }
            )
        words = pd.DataFrame(
            wrows,
            columns=[
                "word",
                "occurrences",
                "recall",
                "ci_low",
                "ci_high",
                "substituted",
                "deleted",
                "top_replacement",
            ],
        )
        words = words.sort_values(["recall", "occurrences"], ascending=[True, False])
        return subs, dels, ins, words.reset_index(drop=True)

    def _groups(self, utt: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        labels = utt["group"].to_numpy()
        levels, codes = np.unique(labels, return_inverse=True)
        G = len(levels)
        N = utt["ref_words"].to_numpy(float)
        E = utt["errors"].to_numpy(float)
        tot_e, tot_n = E.sum(), N.sum()

        def gap(c: np.ndarray) -> np.ndarray:
            ge = np.bincount(c, weights=E, minlength=G)
            gn = np.bincount(c, weights=N, minlength=G)
            return _ratio(ge, gn) - _ratio(tot_e - ge, tot_n - gn)

        obs = gap(codes)
        exceed = np.zeros(G)
        for _ in range(self.n_permutations):
            exceed += np.abs(gap(rng.permutation(codes))) >= np.abs(obs) - 1e-12
        p = (exceed + 1) / (self.n_permutations + 1)

        rows = []
        for g in range(G):
            members = np.flatnonzero(codes == g)
            ng = len(members)
            b = members[rng.integers(0, ng, size=(self.n_bootstrap, ng))]
            lo, hi = self._ci(_ratio(E[b].sum(1), N[b].sum(1)))
            testable = ng >= self.min_group_utterances and N[members].sum() > 0
            rows.append(
                {
                    "group": levels[g],
                    "n_utterances": ng,
                    "ref_words": int(N[members].sum()),
                    "wer": E[members].sum() / N[members].sum() if N[members].sum() else np.nan,
                    "ci_low": lo,
                    "ci_high": hi,
                    "gap_vs_rest": obs[g],
                    "p_value": p[g] if testable else np.nan,
                }
            )
        df = pd.DataFrame(rows)
        df["q_value"] = _bh(df["p_value"].to_numpy(float))
        df["gap_flag"] = (
            ((df["q_value"] < self.alpha) & (df["gap_vs_rest"].abs() >= self.min_gap))
            .fillna(False)
            .astype(bool)
        )
        return df.sort_values("wer", ascending=False).reset_index(drop=True)

    def _lengths(self, utt: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        N = utt["ref_words"].to_numpy(float)
        E = utt["errors"].to_numpy(float)
        edges = [1, 5, 10, 20, 40, np.inf]
        rows = []
        for lo_e, hi_e in zip(edges[:-1], edges[1:]):
            members = np.flatnonzero((N >= lo_e) & (N < hi_e))
            if not len(members):
                continue
            b = members[rng.integers(0, len(members), size=(self.n_bootstrap, len(members)))]
            lo, hi = self._ci(_ratio(E[b].sum(1), N[b].sum(1)))
            label = f"{lo_e}-{int(hi_e) - 1}" if np.isfinite(hi_e) else f"{lo_e}+"
            rows.append(
                {
                    "bin": label,
                    "n_utterances": len(members),
                    "wer": E[members].sum() / N[members].sum(),
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
        return pd.DataFrame(rows, columns=["bin", "n_utterances", "wer", "ci_low", "ci_high"])

    def _compare(
        self,
        rtok: list[list[str]],
        E: np.ndarray,
        N: np.ndarray,
        candidate: Sequence[Any],
        idx: np.ndarray,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        Ec = np.array(
            [edit_distance(rt, self._norm(h).split()) for rt, h in zip(rtok, candidate)], float
        )
        d = Ec - E
        tot = N.sum()
        diff = d.sum() / tot
        lo, hi = self._ci(_ratio(d[idx].sum(1), N[idx].sum(1)))
        signs = rng.choice([-1.0, 1.0], size=(self.n_permutations, len(d)))
        null = (signs * d).sum(1) / tot
        p = (np.sum(np.abs(null) >= abs(diff) - 1e-12) + 1) / (self.n_permutations + 1)
        return {
            "wer_primary": E.sum() / tot,
            "wer_candidate": Ec.sum() / tot,
            "diff": diff,
            "ci_low": lo,
            "ci_high": hi,
            "p_value": float(p),
            "wins": int((d < 0).sum()),
            "losses": int((d > 0).sum()),
            "ties": int((d == 0).sum()),
        }

    def _findings(self, rep: TranscriptReport) -> list[TranscriptFinding]:
        out: list[TranscriptFinding] = []
        u = rep.utterances
        a = self.alpha
        if rep.comparison:
            c = rep.comparison
            if c["p_value"] < a and c["diff"] > 0:
                out.append(
                    TranscriptFinding(
                        "error",
                        "candidate_worse",
                        f"candidate WER {c['wer_candidate']:.4f} is worse than "
                        f"{c['wer_primary']:.4f} (+{c['diff']:.4f}, p={c['p_value']:.3g}).",
                        dict(c),
                    )
                )
            elif c["p_value"] < a:
                out.append(
                    TranscriptFinding(
                        "info",
                        "candidate_better",
                        f"candidate WER {c['wer_candidate']:.4f} beats {c['wer_primary']:.4f} "
                        f"({c['diff']:+.4f}, p={c['p_value']:.3g}).",
                        dict(c),
                    )
                )
            else:
                out.append(
                    TranscriptFinding(
                        "info",
                        "candidate_no_difference",
                        f"candidate vs primary WER difference {c['diff']:+.4f} is not "
                        f"significant (p={c['p_value']:.3g}).",
                        dict(c),
                    )
                )
        for col, code, what in (
            ("empty_output", "empty_outputs", "returned nothing for a non-empty reference"),
            ("hallucination", "hallucinations", "inserted at least as many words as the reference"),
            ("loop", "repetition_loops", "contain a repetition loop"),
        ):
            k = int(u[col].sum())
            if k:
                out.append(
                    TranscriptFinding(
                        "warning",
                        code,
                        f"{k} utterance(s) ({k / rep.n:.1%}) {what}.",
                        {"count": k, "rows": u.index[u[col]].tolist()[:50]},
                    )
                )
        flagged = rep.groups[rep.groups["gap_flag"]] if len(rep.groups) else rep.groups
        worse = flagged[flagged["gap_vs_rest"] > 0] if len(flagged) else flagged
        if len(worse):
            names = ", ".join(f"{g} ({w:.3f})" for g, w in zip(worse["group"], worse["wer"]))
            out.append(
                TranscriptFinding(
                    "warning",
                    "group_gap",
                    f"WER is significantly higher than the rest for: {names} "
                    f"(corpus {rep.metric('wer'):.3f}).",
                    {"groups": worse["group"].tolist()},
                )
            )
        raw, normed = rep.metric("raw_wer"), rep.metric("wer")
        if np.isfinite(raw) and raw - normed > 0.05:
            out.append(
                TranscriptFinding(
                    "info",
                    "normalisation_sensitive",
                    f"WER drops from {raw:.3f} to {normed:.3f} after normalisation; "
                    "compare systems with the same normaliser.",
                    {"raw_wer": raw, "wer": normed},
                )
            )
        tot_err = u["errors"].sum()
        if tot_err:
            d_share = u["deletions"].sum() / tot_err
            if d_share > 0.5:
                out.append(
                    TranscriptFinding(
                        "info",
                        "deletion_heavy",
                        f"{d_share:.0%} of errors are deletions (truncated audio, VAD or "
                        "end-of-utterance cut-offs?).",
                        {"deletion_share": d_share},
                    )
                )
            k = max(1, int(math.ceil(0.1 * rep.n)))
            top_share = np.sort(u["errors"].to_numpy())[::-1][:k].sum() / tot_err
            if rep.n >= 20 and top_share > 0.5:
                out.append(
                    TranscriptFinding(
                        "info",
                        "errors_concentrated",
                        f"the worst 10% of utterances hold {top_share:.0%} of all word errors.",
                        {"top_decile_share": top_share},
                    )
                )
        return out


def _empty_groups() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "group",
            "n_utterances",
            "ref_words",
            "wer",
            "ci_low",
            "ci_high",
            "gap_vs_rest",
            "p_value",
            "q_value",
            "gap_flag",
        ]
    )
