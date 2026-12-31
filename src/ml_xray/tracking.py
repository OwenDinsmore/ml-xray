"""Multi-object tracking evaluation: is the tracker losing objects or swapping them?

A detector can find every object in every frame and still be a bad tracker if it
hands the same person a new identity after each occlusion.  :class:`TrackingEval`
scores tracker *output* against ground-truth tracks (no model is run) and splits
the errors into detection and association parts:

- **CLEAR MOT.**  Frame-by-frame matching in the standard way: a ground-truth
  object keeps last frame's hypothesis while their overlap stays above the
  threshold, the rest are matched by Hungarian assignment on overlap.  This
  gives FN, FP, identity switches (IDSW), fragmentations, MOTA, MOTP (mean
  overlap of matches) and the mostly-tracked / partially-tracked / mostly-lost
  split of ground-truth tracks (>= 80% / in between / <= 20% of frames tracked).
- **Identity scores.**  IDF1 / IDP / IDR from the global one-to-one assignment of
  ground-truth ids to predicted ids (per sequence) that maximises the number of
  frames they are matched in.
- **Confidence intervals.**  Every count above is additive over frames, so
  sequences (or, with fewer than ``min_units`` sequences, contiguous blocks of
  ``block_frames`` frames) are bootstrapped as clusters.  Identity matching is
  done once on the full sequence and counted per frame, so a block CI does not
  re-match ids.
- **Where the switches happen.**  Each switch is labelled a *re-identification
  failure* (the object was unmatched in the previous frame, e.g. after an
  occlusion) or a *mid-track swap* (it was matched in the previous frame).
- **Small objects.**  With boxes, the miss rate of the smallest third of
  ground-truth boxes (by area) is compared with the largest third.
- **Candidate comparison.**  ``compare=`` another tracker's output on the same
  ground truth; MOTA / IDF1 / switch-rate differences get paired cluster-bootstrap
  CIs and p-values.

All p-values that can raise a finding share one Benjamini-Hochberg family.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import norm

__all__ = ["TrackingEval", "TrackingReport", "box_iou"]

_BOX = ["x", "y", "w", "h"]
_POINT = ["x", "y"]


def _bh(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values (NaN entries pass through)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out.tolist()
    q = p[ok]
    m = q.size
    order = np.argsort(q)
    ranked = q[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.clip(ranked, 0.0, 1.0)
    out[ok] = adj
    return out.tolist()


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between ``(n, 4)`` and ``(m, 4)`` arrays of ``x, y, w, h`` boxes."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0][:, None], b[:, 0][None])
    ih = np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1][:, None], b[:, 1][None])
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(union > 0, inter / union, 0.0)
    return out


def _prepare(df: pd.DataFrame, name: str, cols: list[str]) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")
    need = ["frame", "id", *cols]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns {missing}")
    out = df.copy()
    if "sequence" not in out.columns:
        out["sequence"] = "seq"
    out = out[["sequence", "frame", "id", *cols]].reset_index(drop=True)
    if out[cols].isna().any().any() or not np.isfinite(out[cols].to_numpy(float)).all():
        raise ValueError(f"{name} has non-finite coordinates")
    if out.duplicated(["sequence", "frame", "id"]).any():
        raise ValueError(f"{name} has the same id twice in one frame")
    return out


@dataclass
class _Run:
    """Per-frame counts and per-track bookkeeping for one tracker output."""

    frames: pd.DataFrame  # sequence, frame, unit, n_gt, n_pred, tp, fn, fp, idsw, ... per frame
    tracks: pd.DataFrame  # per ground-truth track
    switches: pd.DataFrame
    gt_rows: pd.DataFrame  # gt rows with matched flag + area


def _similarity(g: np.ndarray, p: np.ndarray, kind: str, scale: float) -> np.ndarray:
    if kind == "box":
        return box_iou(g, p)
    d = np.sqrt(((g[:, None, :] - p[None, :, :]) ** 2).sum(-1))
    return np.clip(1.0 - d / scale, 0.0, None)  # 1 at same point, 0 at the max distance


def _evaluate(
    gt: pd.DataFrame, pr: pd.DataFrame, kind: str, cols: list[str], thr: float, scale: float
) -> _Run:
    frame_rows = []
    switch_rows = []
    gt_matched = np.zeros(len(gt), dtype=bool)
    track_stats: dict[tuple, dict] = {}
    pair_frames: list[tuple] = []  # (seq, frame, g, p) every above-threshold pair
    gt_by = {k: v for k, v in gt.groupby(["sequence", "frame"], sort=False)}
    pr_by = {k: v for k, v in pr.groupby(["sequence", "frame"], sort=False)}
    keys = sorted(set(gt_by) | set(pr_by), key=lambda k: (str(k[0]), k[1]))
    last_match: dict[tuple, Any] = {}  # (seq, gid) -> pid of last match
    prev_frame_matched: dict[tuple, bool] = {}  # (seq, gid) -> matched in its previous frame
    for seq, frame in keys:
        g = gt_by.get((seq, frame))
        p = pr_by.get((seq, frame))
        gids = [] if g is None else g["id"].tolist()
        pids = [] if p is None else p["id"].tolist()
        tp = idsw = 0
        sim_sum = 0.0
        matches: dict[int, int] = {}
        if gids and pids:
            S = _similarity(g[cols].to_numpy(float), p[cols].to_numpy(float), kind, scale)
            valid = S >= thr
            for gi, pi in zip(*np.nonzero(valid)):
                pair_frames.append((seq, frame, gids[gi], pids[pi]))
            # 1) keep last frame's correspondences that are still valid
            pid_pos = {pid: j for j, pid in enumerate(pids)}
            for i, gid in enumerate(gids):
                lp = last_match.get((seq, gid))
                if lp is not None and lp in pid_pos and valid[i, pid_pos[lp]]:
                    if pid_pos[lp] not in matches.values():
                        matches[i] = pid_pos[lp]
            # 2) Hungarian on the rest
            free_g = [i for i in range(len(gids)) if i not in matches]
            free_p = [j for j in range(len(pids)) if j not in set(matches.values())]
            if free_g and free_p:
                sub = S[np.ix_(free_g, free_p)]
                cost = np.where(sub >= thr, 1.0 - sub, 1e6)
                ri, ci = linear_sum_assignment(cost)
                for r, c in zip(ri, ci):
                    if sub[r, c] >= thr:
                        matches[free_g[r]] = free_p[c]
            for i, j in matches.items():
                gid, pid = gids[i], pids[j]
                lp = last_match.get((seq, gid))
                if lp is not None and lp != pid:
                    idsw += 1
                    switch_rows.append(
                        {
                            "sequence": seq,
                            "frame": frame,
                            "gt_id": gid,
                            "from_pred": lp,
                            "to_pred": pid,
                            "kind": (
                                "mid_track_swap"
                                if prev_frame_matched.get((seq, gid), False)
                                else "reid_failure"
                            ),
                        }
                    )
                last_match[(seq, gid)] = pid
                sim_sum += float(S[i, j])
                tp += 1
        if g is not None:
            gt_matched[g.index.to_numpy()[list(matches.keys())]] = True
            matched_set = set(matches.keys())
            for i, gid in enumerate(gids):
                st = track_stats.setdefault(
                    (seq, gid), {"frames": 0, "tracked": 0, "frag": 0, "was": None}
                )
                st["frames"] += 1
                now = i in matched_set
                st["tracked"] += int(now)
                if now and st["was"] is False and st["tracked"] > 1:
                    st["frag"] += 1
                st["was"] = now
                prev_frame_matched[(seq, gid)] = now
        frame_rows.append(
            {
                "sequence": seq,
                "frame": frame,
                "n_gt": len(gids),
                "n_pred": len(pids),
                "tp": tp,
                "fn": len(gids) - tp,
                "fp": len(pids) - tp,
                "idsw": idsw,
                "sim_sum": sim_sum,
            }
        )
    frames = pd.DataFrame(frame_rows)
    if frames.empty:
        raise ValueError("no frames to evaluate")

    # global identity assignment per sequence
    pf = pd.DataFrame(pair_frames, columns=["sequence", "frame", "g", "p"])
    frames["idtp"] = 0
    assigned: dict[tuple, Any] = {}
    if not pf.empty:
        counts = pf.groupby(["sequence", "g", "p"]).size()
        for seq, c in counts.groupby(level=0):
            c = c.droplevel(0)
            gs = sorted(set(c.index.get_level_values(0)), key=str)
            ps = sorted(set(c.index.get_level_values(1)), key=str)
            gi = {v: k for k, v in enumerate(gs)}
            pj = {v: k for k, v in enumerate(ps)}
            M = np.zeros((len(gs), len(ps)))
            for (gg, pp), n in c.items():
                M[gi[gg], pj[pp]] = n
            r, cc = linear_sum_assignment(-M)
            for a, b in zip(r, cc):
                if M[a, b] > 0:
                    assigned[(seq, gs[a])] = ps[b]
        keep = [assigned.get((s, g)) == p for s, g, p in zip(pf.sequence, pf.g, pf.p)]
        idtp = pf[keep].groupby(["sequence", "frame"]).size().rename("idtp_c")
        frames = frames.merge(idtp, left_on=["sequence", "frame"], right_index=True, how="left")
        frames["idtp"] = frames.pop("idtp_c").fillna(0).astype(int)

    trows = []
    for (seq, gid), st in track_stats.items():
        ratio = st["tracked"] / st["frames"]
        trows.append(
            {
                "sequence": seq,
                "gt_id": gid,
                "frames": st["frames"],
                "tracked": st["tracked"],
                "coverage": ratio,
                "fragments": st["frag"],
                "status": "MT" if ratio >= 0.8 else ("ML" if ratio <= 0.2 else "PT"),
                "assigned_pred": assigned.get((seq, gid)),
            }
        )
    tracks = pd.DataFrame(trows)
    switches = pd.DataFrame(
        switch_rows, columns=["sequence", "frame", "gt_id", "from_pred", "to_pred", "kind"]
    )
    if not tracks.empty:
        sw = switches.groupby(["sequence", "gt_id"]).size().rename("switches")
        tracks = tracks.merge(sw, left_on=["sequence", "gt_id"], right_index=True, how="left")
        tracks["switches"] = tracks["switches"].fillna(0).astype(int)
    gt_rows = gt.copy()
    gt_rows["matched"] = gt_matched
    return _Run(frames=frames, tracks=tracks, switches=switches, gt_rows=gt_rows)


def _assign_units(frames: pd.DataFrame, block: int, min_units: int) -> pd.Series:
    seqs = frames["sequence"].astype(str)
    if seqs.nunique() >= min_units:
        return seqs
    rank = frames.groupby("sequence")["frame"].rank(method="dense").astype(int) - 1
    return seqs + "#" + (rank // block).astype(str)


_SUM = ["n_gt", "n_pred", "tp", "fn", "fp", "idsw", "idtp", "sim_sum"]


def _scores(t: np.ndarray) -> dict[str, float]:
    """Scores from summed count vectors (columns as in ``_SUM``)."""
    n_gt, n_pred, tp, fn, fp, idsw, idtp, sim = t
    nan = float("nan")
    return {
        "mota": 1.0 - (fn + fp + idsw) / n_gt if n_gt else nan,
        "motp": sim / tp if tp else nan,
        "idf1": 2 * idtp / (n_gt + n_pred) if (n_gt + n_pred) else nan,
        "idp": idtp / n_pred if n_pred else nan,
        "idr": idtp / n_gt if n_gt else nan,
        "precision": tp / n_pred if n_pred else nan,
        "recall": tp / n_gt if n_gt else nan,
        "idsw_per_100": 100 * idsw / tp if tp else nan,
    }


def _boot_p(diffs: np.ndarray, point: float) -> float:
    """Two-sided bootstrap p-value for H0: difference = 0 (centred percentile method)."""
    d = diffs[np.isfinite(diffs)]
    if d.size < 20:
        return float("nan")
    se = d.std(ddof=1)
    if se <= 0:
        return 1.0 if point == 0 else 0.0
    return float(2 * norm.sf(abs(point) / se))


@dataclass
class TrackingReport:
    """Result of :meth:`TrackingEval.fit`."""

    scores: dict[str, float]
    ci: dict[str, tuple[float, float]]
    counts: dict[str, int]
    track_split: dict[str, int]
    switch_kinds: dict[str, int]
    size: dict[str, Any] | None
    comparison: dict[str, Any] | None
    n_units: int
    unit_kind: str
    findings: list[dict[str, Any]] = field(default_factory=list)
    _tracks: pd.DataFrame = field(default=None, repr=False)
    _sequences: pd.DataFrame = field(default=None, repr=False)
    _switches: pd.DataFrame = field(default=None, repr=False)

    @property
    def ok(self) -> bool:
        return not any(f["severity"] == "warning" for f in self.findings)

    def tracks_frame(self) -> pd.DataFrame:
        """Per ground-truth track: coverage, fragments, switches, MT/PT/ML status."""
        return self._tracks.copy()

    def sequences_frame(self) -> pd.DataFrame:
        """Per sequence: counts and MOTA / IDF1 / MOTP."""
        return self._sequences.copy()

    def switches_frame(self) -> pd.DataFrame:
        """Every identity switch with its kind (re-identification failure or swap)."""
        return self._switches.copy()

    def to_dict(self) -> dict[str, Any]:
        def clean(v: Any) -> Any:
            if isinstance(v, dict):
                return {str(k): clean(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [clean(x) for x in v]
            if isinstance(v, (np.integer,)):
                return int(v)
            if isinstance(v, (float, np.floating)):
                return None if not np.isfinite(v) else float(v)
            return v

        return clean(
            {
                "scores": self.scores,
                "ci": self.ci,
                "counts": self.counts,
                "track_split": self.track_split,
                "switch_kinds": self.switch_kinds,
                "size": self.size,
                "comparison": self.comparison,
                "n_units": self.n_units,
                "unit_kind": self.unit_kind,
                "findings": self.findings,
                "ok": self.ok,
            }
        )

    def to_json(self, **kw: Any) -> str:
        return json.dumps(self.to_dict(), **kw)

    def summary(self) -> str:
        s, c = self.scores, self.ci
        lines = [
            f"TrackingEval: {self.counts['n_gt']} gt boxes, {self.counts['n_pred']} predictions, "
            f"{self.n_units} bootstrap {self.unit_kind}",
            f"  MOTA {s['mota']:.3f} [{c['mota'][0]:.3f}, {c['mota'][1]:.3f}]  "
            f"IDF1 {s['idf1']:.3f} [{c['idf1'][0]:.3f}, {c['idf1'][1]:.3f}]  "
            f"MOTP {s['motp']:.3f}",
            f"  FN {self.counts['fn']}  FP {self.counts['fp']}  IDSW {self.counts['idsw']} "
            f"({self.switch_kinds['reid_failure']} re-id, "
            f"{self.switch_kinds['mid_track_swap']} swaps)  Frag {self.counts['frag']}",
            f"  tracks MT {self.track_split['MT']} / PT {self.track_split['PT']} / "
            f"ML {self.track_split['ML']}",
        ]
        if self.comparison:
            for k in ("mota", "idf1"):
                d = self.comparison[k]
                lines.append(
                    f"  candidate - baseline {k.upper()}: {d['diff']:+.3f} "
                    f"[{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] q={d['q']:.3g}"
                )
        for f in self.findings:
            lines.append(f"  [{f['severity']}] {f['message']}")
        return "\n".join(lines)


class TrackingEval:
    """Evaluate multi-object tracker output against ground-truth tracks.

    Parameters
    ----------
    geometry:
        ``"box"`` (columns ``x, y, w, h``, similarity = IoU) or ``"point"``
        (columns ``x, y``, similarity = ``1 - distance / max_distance``).
    threshold:
        Minimum IoU for a match (boxes).  For points, use ``max_distance``.
    max_distance:
        Largest point distance that still counts as a match (points only).
    block_frames, min_units:
        With fewer than ``min_units`` sequences, contiguous blocks of
        ``block_frames`` frames are the bootstrap clusters.
    switch_share:
        Warn when identity switches are more than this share of all MOTA errors
        *and* IDF1 is significantly below MOTA's detection-only ceiling (recall).
    """

    def __init__(
        self,
        geometry: str = "box",
        threshold: float = 0.5,
        max_distance: float | None = None,
        n_boot: int = 1000,
        alpha: float = 0.05,
        block_frames: int = 50,
        min_units: int = 5,
        switch_share: float = 0.2,
        random_state: int | None = 0,
    ) -> None:
        if geometry not in ("box", "point"):
            raise ValueError("geometry must be 'box' or 'point'")
        if geometry == "point" and (max_distance is None or max_distance <= 0):
            raise ValueError("geometry='point' needs a positive max_distance")
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self.geometry = geometry
        self.threshold = threshold
        self.max_distance = max_distance
        self.n_boot = int(n_boot)
        self.alpha = alpha
        self.block_frames = int(block_frames)
        self.min_units = int(min_units)
        self.switch_share = switch_share
        self.random_state = random_state

    def fit(
        self, gt: pd.DataFrame, pred: pd.DataFrame, compare: pd.DataFrame | None = None
    ) -> TrackingReport:
        cols = _BOX if self.geometry == "box" else _POINT
        gt = _prepare(gt, "gt", cols)
        pr = _prepare(pred, "pred", cols)
        if self.geometry == "box" and ((gt["w"] <= 0) | (gt["h"] <= 0)).any():
            raise ValueError("gt boxes need positive w and h")
        base = self._eval(gt, pr)
        cand = self._eval(gt, _prepare(compare, "compare", cols)) if compare is not None else None

        frames = base.frames.copy()
        frames["unit"] = _assign_units(frames, self.block_frames, self.min_units)
        unit_kind = "sequences" if frames["sequence"].nunique() >= self.min_units else "blocks"
        U = frames.groupby("unit")[_SUM].sum()
        units = U.index
        Ub = U.to_numpy(float)
        rng = np.random.default_rng(self.random_state)
        idx = rng.integers(0, len(units), size=(self.n_boot, len(units)))
        boot_tot = np.stack([Ub[i].sum(0) for i in idx])
        point_tot = Ub.sum(0)
        scores = _scores(point_tot)
        boot_scores = [_scores(b) for b in boot_tot]
        lo, hi = self.alpha / 2, 1 - self.alpha / 2
        ci = {}
        for k in scores:
            v = np.array([b[k] for b in boot_scores], dtype=float)
            v = v[np.isfinite(v)]
            ci[k] = (
                (float(np.quantile(v, lo)), float(np.quantile(v, hi))) if v.size else (np.nan,) * 2
            )
        tracks = base.tracks
        counts = {k: int(point_tot[i]) for i, k in enumerate(_SUM) if k != "sim_sum"}
        counts["frag"] = int(tracks["fragments"].sum()) if not tracks.empty else 0
        split = {k: int((tracks.get("status") == k).sum()) for k in ("MT", "PT", "ML")}
        kinds = base.switches["kind"].value_counts()
        switch_kinds = {k: int(kinds.get(k, 0)) for k in ("reid_failure", "mid_track_swap")}

        tests: list[tuple[str, float, dict]] = []  # (key, p, finding)

        # association problem: IDF1 well below recall-limited ceiling with many switches
        errs = counts["fn"] + counts["fp"] + counts["idsw"]
        share = counts["idsw"] / errs if errs else 0.0
        gap = scores["recall"] - scores["idr"]
        gaps = np.array([b["recall"] - b["idr"] for b in boot_scores], dtype=float)
        p_gap = _boot_p(gaps, gap)
        if share > self.switch_share:
            tests.append(
                (
                    "association",
                    p_gap,
                    {
                        "severity": "warning",
                        "check": "association",
                        "message": (
                            f"identity switches are {share:.0%} of MOTA errors and IDR is "
                            f"{gap:.3f} below detection recall: the tracker finds objects "
                            "but loses their identities"
                        ),
                    },
                )
            )

        # small objects missed more often
        size = None
        if self.geometry == "box" and len(base.gt_rows) >= 30:
            g = base.gt_rows
            area = g["w"] * g["h"]
            q1, q2 = np.quantile(area, [1 / 3, 2 / 3])
            small, large = g[area <= q1], g[area >= q2]
            ms, ml = 1 - small["matched"].mean(), 1 - large["matched"].mean()
            n1, n2 = len(small), len(large)
            pp = (ms * n1 + ml * n2) / (n1 + n2)
            se = np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
            z = (ms - ml) / se if se > 0 else 0.0
            p_size = float(norm.sf(z))  # one-sided: small missed more
            size = {
                "small_area_max": float(q1),
                "large_area_min": float(q2),
                "miss_rate_small": float(ms),
                "miss_rate_large": float(ml),
                "n_small": n1,
                "n_large": n2,
                "p": p_size,
            }
            tests.append(
                (
                    "small_objects",
                    p_size,
                    {
                        "severity": "info",
                        "check": "small_objects",
                        "message": (
                            f"smallest third of objects missed {ms:.1%} of the time vs "
                            f"{ml:.1%} for the largest third"
                        ),
                    },
                )
            )

        comparison = None
        if cand is not None:
            cf = cand.frames.merge(
                frames[["sequence", "frame", "unit"]], on=["sequence", "frame"], how="left"
            )
            C = cf.groupby("unit")[_SUM].sum().reindex(units).fillna(0).to_numpy(float)
            cand_tot = C.sum(0)
            cs = _scores(cand_tot)
            cboot = [_scores(C[i].sum(0)) for i in idx]
            comparison = {}
            for k, better in (("mota", 1), ("idf1", 1), ("idsw_per_100", -1)):
                d = cs[k] - scores[k]
                bd = np.array([c[k] - b[k] for c, b in zip(cboot, boot_scores)], dtype=float)
                fin = bd[np.isfinite(bd)]
                p = _boot_p(bd, d)
                comparison[k] = {
                    "baseline": scores[k],
                    "candidate": cs[k],
                    "diff": d,
                    "ci": (
                        (float(np.quantile(fin, lo)), float(np.quantile(fin, hi)))
                        if fin.size
                        else (np.nan, np.nan)
                    ),
                    "p": p,
                }
                worse = d * better < 0
                tests.append(
                    (
                        f"compare_{k}",
                        p,
                        {
                            "severity": "warning" if worse else "info",
                            "check": "comparison",
                            "message": (
                                f"candidate {'worse' if worse else 'better'} on {k}: "
                                f"{cs[k]:.3f} vs {scores[k]:.3f}"
                            ),
                        },
                    )
                )

        qs = _bh([t[1] for t in tests])
        findings = []
        for (key, p, f), q in zip(tests, qs):
            if comparison is not None and key.startswith("compare_"):
                comparison[key[len("compare_") :]]["q"] = q
            if np.isfinite(q) and q < self.alpha:
                f = dict(f, p=p, q=q)
                findings.append(f)
        if comparison is not None:
            for v in comparison.values():
                v.setdefault("q", float("nan"))

        seq = base.frames.groupby("sequence")[_SUM].sum()
        srows = []
        for s, r in seq.iterrows():
            sc = _scores(r.to_numpy(float))
            srows.append({"sequence": s, **r.drop("sim_sum").astype(int).to_dict(), **sc})
        return TrackingReport(
            scores=scores,
            ci=ci,
            counts=counts,
            track_split=split,
            switch_kinds=switch_kinds,
            size=size,
            comparison=comparison,
            n_units=len(units),
            unit_kind=unit_kind,
            findings=findings,
            _tracks=tracks,
            _sequences=pd.DataFrame(srows),
            _switches=base.switches,
        )

    def _eval(self, gt: pd.DataFrame, pr: pd.DataFrame) -> _Run:
        cols = _BOX if self.geometry == "box" else _POINT
        if self.geometry == "box":
            return _evaluate(gt, pr, "box", cols, self.threshold, 1.0)
        # points: similarity = 1 - d / max_distance (>= 0 within range); match if d <= max
        return _evaluate(gt, pr, "point", cols, 1e-12, float(self.max_distance) * (1 + 1e-9))
