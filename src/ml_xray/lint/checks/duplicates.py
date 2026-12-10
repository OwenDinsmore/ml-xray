"""Exact and near-duplicate row detection.

Exact duplicates are found with a plain hash of feature rows. Near-duplicates
are found with a small, dependency-free MinHash + LSH implementation over each
row's set of ``column=value`` tokens: rows are shingled, hashed into a compact
signature, banded into LSH buckets, and candidate pairs are confirmed by
estimated Jaccard similarity before being reported as clusters. Clusters made
only of identical rows are left to the exact-duplicate finding.

When a target is set, exact-duplicate feature rows that carry *different*
labels are reported separately: no model can fit both, so they are either label
noise or a missing feature.

Every hash is process-independent (no reliance on Python's randomized ``hash``),
so the same input and seed give the same findings in every run.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from ..base import Check, Finding, LintContext, Severity, register_check

__all__ = ["DuplicatesCheck"]

_NUM_PERM = 64
_BANDS = 16  # rows-per-band = _NUM_PERM / _BANDS = 4
_JACCARD_THRESHOLD = 0.8
# Universal hashing h(x) = (a*x + b) mod p over the Mersenne prime 2^31 - 1.
# Inputs are reduced mod p first, so a*x + b < 2^62 never overflows int64.
_PRIME = (1 << 31) - 1
_MAX_CONFLICT_GROUPS = 50


def _column_seed(col: object) -> int:
    """Stable 32-bit seed for a column name (``hash(str)`` is randomized per process)."""
    digest = hashlib.blake2b(repr(col).encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little")


def _row_tokens(df: pd.DataFrame) -> list[frozenset[int]]:
    """Turn each row into a set of hashed ``column=value`` tokens."""
    tokens: list[list[int]] = [[] for _ in range(len(df))]
    for col in df.columns:
        col_hash = pd.util.hash_array(df[col].astype("object").to_numpy())
        name_seed = _column_seed(col)
        for i, h in enumerate(col_hash):
            tokens[i].append(int(h) ^ name_seed)
    return [frozenset(t) for t in tokens]


def _minhash_signatures(token_sets: list[frozenset[int]], seed: int) -> np.ndarray:
    """Compute an ``(n_rows, _NUM_PERM)`` MinHash signature matrix."""
    rng = np.random.default_rng(seed)
    a = rng.integers(1, _PRIME, size=_NUM_PERM, dtype=np.int64)
    b = rng.integers(0, _PRIME, size=_NUM_PERM, dtype=np.int64)
    sig = np.full((len(token_sets), _NUM_PERM), _PRIME, dtype=np.int64)
    for i, tokens in enumerate(token_sets):
        if not tokens:
            continue
        vals = np.fromiter((t % _PRIME for t in tokens), dtype=np.int64, count=len(tokens))
        # (a * x + b) mod p, one column per permutation; take the per-column min.
        hashed = (np.outer(vals, a) + b) % _PRIME
        sig[i] = hashed.min(axis=0)
    return sig


class _Union:
    """Tiny union-find for grouping candidate rows into clusters."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[ry] = rx


@register_check
class DuplicatesCheck(Check):
    """Report exact duplicate rows and near-duplicate clusters."""

    name = "duplicates"
    description = "Exact duplicate rows and near-duplicate clusters via MinHash + LSH."

    def run(self, ctx: LintContext) -> list[Finding]:
        df = ctx.df[ctx.feature_columns].reset_index(drop=True)
        if df.shape[1] == 0 or len(df) < 2:
            return []

        findings: list[Finding] = []
        exact_rows = self._exact_duplicates(df)
        if exact_rows:
            findings.append(
                Finding(
                    check=self.name,
                    severity=Severity.WARN,
                    message=f"{len(exact_rows)} exact duplicate rows (beyond first occurrence).",
                    column=None,
                    detail={"n_exact_duplicates": len(exact_rows), "kind": "exact"},
                    rows=exact_rows,
                )
            )

        conflict = self._conflicting_labels(df, ctx.target_series)
        if conflict is not None:
            findings.append(conflict)

        near_clusters = self._near_duplicate_clusters(df, ctx.seed)
        if near_clusters:
            involved = sorted({r for cluster in near_clusters for r in cluster})
            findings.append(
                Finding(
                    check=self.name,
                    severity=Severity.INFO,
                    message=(
                        f"{len(near_clusters)} near-duplicate clusters "
                        f"({len(involved)} rows, Jaccard >= {_JACCARD_THRESHOLD})."
                    ),
                    column=None,
                    detail={
                        "n_clusters": len(near_clusters),
                        "clusters": [list(map(int, c)) for c in near_clusters[:50]],
                        "kind": "near",
                    },
                    rows=involved,
                )
            )
        return findings

    @staticmethod
    def _exact_duplicates(df: pd.DataFrame) -> list[int]:
        dup_mask = df.duplicated(keep="first").to_numpy()
        return [int(i) for i in np.flatnonzero(dup_mask)]

    def _conflicting_labels(self, df: pd.DataFrame, y: pd.Series | None) -> Finding | None:
        """Identical feature rows that carry more than one distinct label."""
        if y is None:
            return None
        y = y.reset_index(drop=True)
        dup_mask = df.duplicated(keep=False).to_numpy() & y.notna().to_numpy()
        if not dup_mask.any():
            return None
        positions = np.flatnonzero(dup_mask)
        sub = df.iloc[positions]
        # One integer id per distinct feature row (NaNs compare equal, as in duplicated()).
        group_ids = sub.groupby(list(sub.columns), dropna=False, sort=False).ngroup().to_numpy()
        labels = y.iloc[positions].to_numpy()
        frame = pd.DataFrame({"g": group_ids, "y": labels, "pos": positions})
        n_labels = frame.groupby("g")["y"].nunique()
        bad = n_labels[n_labels > 1].index
        if len(bad) == 0:
            return None
        conflicted = frame[frame["g"].isin(bad)]
        groups = [sorted(map(int, g["pos"])) for _, g in conflicted.groupby("g", sort=False)]
        groups.sort(key=lambda g: (-len(g), g[0]))
        rows = sorted(int(r) for r in conflicted["pos"])
        return Finding(
            check=self.name,
            severity=Severity.WARN,
            message=(
                f"{len(groups)} group(s) of identical feature rows have conflicting "
                f"labels ({len(rows)} rows)."
            ),
            column=None,
            detail={
                "kind": "conflicting_labels",
                "n_groups": len(groups),
                "n_rows": len(rows),
                "groups": groups[:_MAX_CONFLICT_GROUPS],
            },
            rows=rows,
        )

    def _near_duplicate_clusters(self, df: pd.DataFrame, seed: int) -> list[list[int]]:
        token_sets = _row_tokens(df)
        sig = _minhash_signatures(token_sets, seed)
        rows_per_band = _NUM_PERM // _BANDS

        # LSH: rows agreeing on a whole band land in the same bucket -> candidates.
        candidates: set[tuple[int, int]] = set()
        for band in range(_BANDS):
            start = band * rows_per_band
            block = sig[:, start : start + rows_per_band]
            buckets: dict[tuple[int, ...], list[int]] = {}
            for i in range(block.shape[0]):
                buckets.setdefault(tuple(block[i].tolist()), []).append(i)
            for members in buckets.values():
                if len(members) > 1:
                    for a_idx in range(len(members)):
                        for b_idx in range(a_idx + 1, len(members)):
                            candidates.add((members[a_idx], members[b_idx]))

        uf = _Union(len(df))
        matched = False
        for i, j in candidates:
            est = float(np.mean(sig[i] == sig[j]))
            if est >= _JACCARD_THRESHOLD:
                uf.union(i, j)
                matched = True
        if not matched:
            return []

        groups: dict[int, list[int]] = {}
        for i in range(len(df)):
            groups.setdefault(uf.find(i), []).append(i)
        clusters = [sorted(g) for g in groups.values() if len(g) > 1]
        # Drop clusters whose rows are all identical: the exact-duplicate finding
        # already covers them (the first occurrence is not in that finding's rows,
        # so a subset test against it is not enough).
        clusters = [c for c in clusters if len(df.iloc[c].drop_duplicates()) > 1]
        return sorted(clusters, key=lambda c: (-len(c), c[0]))
