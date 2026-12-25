"""Object-detection evaluation from boxes you already have.

:class:`DetectionEval` takes ground-truth boxes and a detector's scored boxes
(one row per box, keyed by image) and answers the questions a single mAP
number hides. It never needs the model.

* **How good is it, with what uncertainty?** COCO-style average precision:
  greedy score-ordered matching per image and class, 101-point interpolated AP
  (or all-point/VOC with ``method="voc"``), ``AP50``, ``AP75`` and ``AP`` averaged
  over IoU 0.50:0.95, per class and by object size (small / medium / large by
  box area). Image-level bootstrap intervals are given for every headline
  number and every class, because a class with 15 boxes has a wide AP.

* **Why is AP lost?** Every false positive at IoU 0.5 is classified in the
  spirit of TIDE (Bolya et al., 2020):

  - ``cls``   -- right box (IoU >= 0.5) on an object of another class,
  - ``loc``   -- right class but poorly localised (0.1 <= IoU < 0.5),
  - ``both``  -- wrong class and poorly localised,
  - ``dupe``  -- right class and box, but the object was already matched by a
    higher-scoring detection,
  - ``bkg``   -- fires on background (IoU < 0.1 with every object),

  and unmatched objects not explained by a ``cls``/``loc`` error are ``missed``.
  Each error type is then fixed by an oracle (re-label / snap the box when the
  object is still unmatched, otherwise suppress; remove dupes and background;
  drop missed objects) and the **AP gain from fixing it** (``dAP``) is
  reported, so the error that actually costs the most AP is named. Oracles for
  *all* false positives and *all* false negatives bound what better ranking vs
  better recall could buy.

* **Where?** The most confused class pairs, per-class error counts, the
  best-F1 operating point per class, and the images with the most errors at a
  global best-F1 score threshold.

Ignore regions (``ignore_col``, e.g. COCO ``iscrowd``) absorb any number of
detections without counting them as true or false positives. Objects outside
an area range are ignored for that range, and unmatched detections outside the
range are ignored too (the COCO convention).

Example
-------
>>> from ml_xray.detection import DetectionEval
>>> report = DetectionEval().fit(gt_df, pred_df)  # doctest: +SKIP
>>> print(report.summary())  # doctest: +SKIP
>>> report.per_class.sort_values("ap50").head()  # doctest: +SKIP
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "DetectionEval",
    "DetectionReport",
    "box_iou",
    "average_precision",
]

_EPS = 1e-12
_RECALL_POINTS = np.linspace(0.0, 1.0, 101)
_DEFAULT_IOUS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
_COCO_AREAS = {
    "small": (0.0, 32.0**2),
    "medium": (32.0**2, 96.0**2),
    "large": (96.0**2, float("inf")),
}
ERROR_TYPES = ("cls", "loc", "both", "dupe", "bkg", "missed")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, pd.DataFrame):
        return _jsonable(value.reset_index().to_dict(orient="records"))
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if np.isfinite(v) else None
    if isinstance(value, np.generic):
        return value.item()
    return value


def box_iou(a, b) -> np.ndarray:
    """Pairwise IoU of ``xyxy`` boxes ``a`` (n, 4) and ``b`` (m, 4) -> (n, m).

    Zero-area boxes have IoU 0 with everything.
    """
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    out = np.zeros_like(inter)
    np.divide(inter, union, out=out, where=union > 0)
    return out


def _ap_sorted(tp: np.ndarray, w: np.ndarray, n_gt: float, method: str) -> float:
    """AP of detections already sorted by descending score."""
    if not n_gt > 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    ctp = np.cumsum(w * tp)
    cfp = np.cumsum(w * (1.0 - tp))
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, _EPS)
    env = np.maximum.accumulate(precision[::-1])[::-1]
    if method == "coco":
        idx = np.searchsorted(recall, _RECALL_POINTS - 1e-12, side="left")
        p = np.where(idx < len(env), env[np.minimum(idx, len(env) - 1)], 0.0)
        return float(p.mean())
    dr = np.diff(np.concatenate([[0.0], recall]))
    return float(np.sum(dr * env))


def average_precision(scores, tp, n_gt, weights=None, method: str = "coco") -> float:
    """Average precision of scored detections with true-positive flags.

    ``method="coco"`` is 101-point interpolated AP; ``"voc"`` is all-point
    (area under the precision envelope). ``n_gt`` is the number of objects;
    ``nan`` when it is 0. Ties in score keep input order (stable sort).
    """
    if method not in ("coco", "voc"):
        raise ValueError("method must be 'coco' or 'voc'")
    scores = np.asarray(scores, dtype=float)
    tp = np.asarray(tp, dtype=float)
    w = np.ones_like(tp) if weights is None else np.asarray(weights, dtype=float)
    order = np.argsort(-scores, kind="mergesort")
    return _ap_sorted(tp[order], w[order], float(n_gt), method)


def _nanmean_cols(arr: np.ndarray) -> np.ndarray:
    """Column-wise nanmean that returns nan (without a warning) for all-nan columns."""
    arr = np.atleast_2d(np.asarray(arr, dtype=float))
    ok = np.isfinite(arr)
    n = ok.sum(axis=0)
    total = np.where(ok, arr, 0.0).sum(axis=0)
    return np.where(n > 0, total / np.maximum(n, 1), np.nan)


def _quantiles(samples: np.ndarray, ci: float) -> tuple[float, float]:
    s = np.asarray(samples, dtype=float)
    s = s[np.isfinite(s)]
    if len(s) == 0:
        return float("nan"), float("nan")
    a = (1.0 - ci) / 2.0
    return float(np.quantile(s, a)), float(np.quantile(s, 1.0 - a))


@dataclass
class _Match:
    tp: np.ndarray  # (n_pred,) bool, matched a non-ignored object
    ign: np.ndarray  # (n_pred,) bool, ignored (matched ignore region / out of range)
    gt_match: np.ndarray  # (n_gt,) index of matching pred or -1
    gt_ign: np.ndarray  # (n_gt,) bool, object ignored for this evaluation


@dataclass
class DetectionReport:
    """Result of :meth:`DetectionEval.fit`."""

    labels: list
    metrics: dict
    per_class: pd.DataFrame
    by_size: pd.DataFrame
    errors: dict
    error_counts: pd.DataFrame
    confusions: pd.DataFrame
    worst_images: pd.DataFrame
    findings: list[str]
    diagnostics: dict
    _curves: dict = field(default_factory=dict, repr=False)

    @property
    def map(self) -> float:
        """AP averaged over IoU 0.50:0.95 and classes."""
        return self.metrics["map"]

    @property
    def map50(self) -> float:
        return self.metrics["map50"]

    def pr_curve(self, label) -> pd.DataFrame:
        """Precision / recall / score along the ranked detections of ``label`` (IoU 0.5)."""
        if label not in self._curves:
            raise KeyError(f"unknown label {label!r}")
        return self._curves[label].copy()

    def summary(self) -> str:
        m, d = self.metrics, self.diagnostics
        lines = [
            f"DetectionEval: images={d['n_images']} objects={d['n_gt']} "
            f"detections={d['n_pred']} classes={len(self.labels)}",
            f"  AP={m['map']:.3f} [{m['map_lo']:.3f}, {m['map_hi']:.3f}]  "
            f"AP50={m['map50']:.3f} [{m['map50_lo']:.3f}, {m['map50_hi']:.3f}]  "
            f"AP75={m['map75']:.3f}",
        ]
        if len(self.by_size):
            parts = [
                f"{name} {row['ap']:.3f} (n={int(row['n_gt'])})"
                for name, row in self.by_size.iterrows()
            ]
            lines.append("  by size: " + ", ".join(parts))
        e = self.errors
        if e.get("dap"):
            dap = ", ".join(f"{k} {v * 100:+.1f}" for k, v in e["dap"].items())
            lines.append(f"  AP50 gain from fixing each error type (points): {dap}")
            lines.append(
                f"  all FP fixed {e['dap_fp'] * 100:+.1f}, all FN fixed {e['dap_fn'] * 100:+.1f}"
            )
        weakest = self.per_class.dropna(subset=["ap50"]).sort_values("ap50").head(3)
        for lab, row in weakest.iterrows():
            lines.append(
                f"  weak class {lab}: AP50 {row['ap50']:.3f} "
                f"[{row['ap50_lo']:.3f}, {row['ap50_hi']:.3f}] (n_gt={int(row['n_gt'])})"
            )
        if self.findings:
            lines.append("findings:")
            lines += [f"  - {f}" for f in self.findings]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return _jsonable(
            {
                "labels": self.labels,
                "metrics": self.metrics,
                "per_class": self.per_class,
                "by_size": self.by_size,
                "errors": self.errors,
                "error_counts": self.error_counts,
                "confusions": self.confusions,
                "worst_images": self.worst_images,
                "findings": self.findings,
                "diagnostics": self.diagnostics,
            }
        )

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def __repr__(self) -> str:
        m = self.metrics
        return (
            f"DetectionReport(AP={m['map']:.3f}, AP50={m['map50']:.3f}, "
            f"classes={len(self.labels)}, findings={len(self.findings)})"
        )


class DetectionEval:
    """Evaluate object detections against ground-truth boxes.

    Parameters
    ----------
    iou_thresholds:
        IoU thresholds averaged for ``AP`` (default COCO 0.50:0.05:0.95). 0.5 and
        0.75 are always evaluated for ``AP50`` / ``AP75``.
    max_dets:
        Keep only the top-scoring ``max_dets`` detections per image (COCO: 100).
        ``None`` keeps all.
    area_ranges:
        ``{name: (lo, hi)}`` box-area ranges for the size breakdown (default COCO
        small < 32^2 <= medium < 96^2 <= large). ``{}`` disables it.
    method:
        ``"coco"`` (101-point interpolation) or ``"voc"`` (all-point).
    box_format:
        ``"xyxy"`` or ``"xywh"`` (x, y, width, height).
    image_col, label_col, score_col:
        Column names. ``box_cols`` is four column names, or one column holding
        4-sequences.
    ignore_col:
        Optional boolean ground-truth column marking ignore regions (crowd).
    background_iou:
        IoU below which a false positive is a background error (TIDE: 0.1).
    n_boot, ci, random_state:
        Image-level bootstrap for intervals (``n_boot=0`` disables).
    min_gt_per_class:
        Classes with fewer objects are flagged as unreliable.
    n_worst:
        Rows in :attr:`DetectionReport.worst_images`.
    """

    def __init__(
        self,
        iou_thresholds=None,
        max_dets: int | None = 100,
        area_ranges: dict | None = None,
        method: str = "coco",
        box_format: str = "xyxy",
        image_col: str = "image_id",
        label_col: str = "label",
        score_col: str = "score",
        box_cols=("x1", "y1", "x2", "y2"),
        ignore_col: str | None = None,
        background_iou: float = 0.1,
        n_boot: int = 200,
        ci: float = 0.95,
        random_state: int | None = 0,
        min_gt_per_class: int = 10,
        n_worst: int = 10,
    ):
        if method not in ("coco", "voc"):
            raise ValueError("method must be 'coco' or 'voc'")
        if box_format not in ("xyxy", "xywh"):
            raise ValueError("box_format must be 'xyxy' or 'xywh'")
        ious = _DEFAULT_IOUS if iou_thresholds is None else tuple(iou_thresholds)
        ious = tuple(sorted({round(float(t), 6) for t in ious}))
        if not ious or any(not 0.0 < t <= 1.0 for t in ious):
            raise ValueError("iou_thresholds must be in (0, 1]")
        if not 0.0 <= background_iou < 0.5:
            raise ValueError("background_iou must be in [0, 0.5)")
        if not 0.0 < ci < 1.0:
            raise ValueError("ci must be in (0, 1)")
        if max_dets is not None and max_dets < 1:
            raise ValueError("max_dets must be >= 1 or None")
        self.iou_thresholds = ious
        self.max_dets = max_dets
        self.area_ranges = dict(_COCO_AREAS if area_ranges is None else area_ranges)
        self.method = method
        self.box_format = box_format
        self.image_col = image_col
        self.label_col = label_col
        self.score_col = score_col
        self.box_cols = box_cols
        self.ignore_col = ignore_col
        self.background_iou = float(background_iou)
        self.n_boot = int(n_boot)
        self.ci = float(ci)
        self.random_state = random_state
        self.min_gt_per_class = int(min_gt_per_class)
        self.n_worst = int(n_worst)

    # ------------------------------------------------------------------ input
    def _frame(self, data, name: str, need_score: bool) -> pd.DataFrame:
        df = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        need = [self.image_col, self.label_col]
        if need_score:
            need.append(self.score_col)
        cols = [self.box_cols] if isinstance(self.box_cols, str) else list(self.box_cols)
        if not isinstance(self.box_cols, str) and len(cols) != 4:
            raise ValueError("box_cols must be four column names or one column name")
        missing = [c for c in need + cols if c not in df.columns]
        if missing:
            raise ValueError(f"{name} is missing columns {missing}")
        return df

    def _boxes(self, df: pd.DataFrame, name: str) -> np.ndarray:
        if len(df) == 0:
            return np.zeros((0, 4))
        if isinstance(self.box_cols, str):
            try:
                b = np.array([np.asarray(v, dtype=float).ravel() for v in df[self.box_cols]])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name}: '{self.box_cols}' must hold 4 numbers") from exc
            if b.ndim != 2 or b.shape[1] != 4:
                raise ValueError(f"{name}: '{self.box_cols}' must hold 4 numbers")
        else:
            b = df[list(self.box_cols)].to_numpy(dtype=float)
        if not np.isfinite(b).all():
            raise ValueError(f"{name} has non-finite box coordinates")
        if self.box_format == "xywh":
            b = b.copy()
            b[:, 2] = b[:, 0] + b[:, 2]
            b[:, 3] = b[:, 1] + b[:, 3]
        if ((b[:, 2] < b[:, 0]) | (b[:, 3] < b[:, 1])).any():
            raise ValueError(f"{name} has boxes with negative width or height")
        return b

    def _prepare(self, gt, pred):
        g = self._frame(gt, "gt", need_score=False)
        p = self._frame(pred, "pred", need_score=True)
        gb = self._boxes(g, "gt")
        pb = self._boxes(p, "pred")
        ps = p[self.score_col].to_numpy(dtype=float) if len(p) else np.zeros(0)
        if not np.isfinite(ps).all():
            raise ValueError("pred has non-finite scores")
        if self.ignore_col is not None:
            if self.ignore_col not in g.columns:
                raise ValueError(f"gt is missing ignore column '{self.ignore_col}'")
            g_ignore = g[self.ignore_col].fillna(False).astype(bool).to_numpy()
        else:
            g_ignore = np.zeros(len(g), dtype=bool)

        img_codes, images = pd.factorize(
            pd.concat([g[self.image_col], p[self.image_col]], ignore_index=True)
        )
        gimg, pimg = img_codes[: len(g)], img_codes[len(g) :]
        gt_labels = pd.unique(g[self.label_col])
        try:
            gt_labels = sorted(gt_labels)
        except TypeError:
            gt_labels = list(gt_labels)
        extra = [x for x in pd.unique(p[self.label_col]) if x not in set(gt_labels)]
        labels = list(gt_labels) + list(extra)
        lab_index = {lab: i for i, lab in enumerate(labels)}
        gcls = np.array([lab_index[x] for x in g[self.label_col]], dtype=int)
        pcls = np.array([lab_index[x] for x in p[self.label_col]], dtype=int)

        # top max_dets per image by score (stable)
        order = np.lexsort((np.arange(len(p)), -ps, pimg))
        keep = np.ones(len(p), dtype=bool)
        n_dropped = 0
        if self.max_dets is not None and len(p):
            rank = np.empty(len(p), dtype=int)
            sorted_img = pimg[order]
            starts = np.r_[0, np.flatnonzero(np.diff(sorted_img)) + 1]
            counts = np.diff(np.r_[starts, len(order)])
            rank[order] = np.arange(len(order)) - np.repeat(starts, counts)
            keep = rank < self.max_dets
            n_dropped = int((~keep).sum())
        pb, ps, pcls, pimg = pb[keep], ps[keep], pcls[keep], pimg[keep]

        return dict(
            images=list(images),
            labels=labels,
            extra_labels=extra,
            gb=gb,
            gcls=gcls,
            gimg=gimg,
            g_ignore=g_ignore,
            pb=pb,
            ps=ps,
            pcls=pcls,
            pimg=pimg,
            n_dropped=n_dropped,
        )

    # --------------------------------------------------------------- matching
    def _build_groups(self, d) -> list[dict]:
        groups = []
        n_img = len(d["images"])
        g_by = [[] for _ in range(n_img)]
        p_by = [[] for _ in range(n_img)]
        for i, im in enumerate(d["gimg"]):
            g_by[im].append(i)
        for j, im in enumerate(d["pimg"]):
            p_by[im].append(j)
        for im in range(n_img):
            gi = np.array(g_by[im], dtype=int)
            pj = np.array(p_by[im], dtype=int)
            if len(pj):
                pj = pj[np.argsort(-d["ps"][pj], kind="mergesort")]
            iou = box_iou(d["pb"][pj], d["gb"][gi]) if len(pj) and len(gi) else None
            groups.append(dict(gi=gi, pj=pj, iou=iou))
        return groups

    def _match(self, d, groups, thr: float, area=None) -> _Match:
        n_p, n_g = len(d["ps"]), len(d["gcls"])
        tp = np.zeros(n_p, dtype=bool)
        ign = np.zeros(n_p, dtype=bool)
        gt_match = np.full(n_g, -1, dtype=int)
        gt_ign = d["g_ignore"].copy()
        if area is not None:
            lo, hi = area
            garea = (d["gb"][:, 2] - d["gb"][:, 0]) * (d["gb"][:, 3] - d["gb"][:, 1])
            gt_ign |= (garea < lo) | (garea >= hi)
            parea = (d["pb"][:, 2] - d["pb"][:, 0]) * (d["pb"][:, 3] - d["pb"][:, 1])
        for grp in groups:
            gi, pj, iou = grp["gi"], grp["pj"], grp["iou"]
            if len(pj) == 0:
                continue
            if len(gi):
                gc = d["gcls"][gi]
                gign = gt_ign[gi]
                crowd = d["g_ignore"][gi]
                taken = np.zeros(len(gi), dtype=bool)
            for r, j in enumerate(pj):
                hit = -1
                if len(gi):
                    row = iou[r]
                    cand = (gc == d["pcls"][j]) & ~taken & (row >= thr - 1e-12)
                    real = cand & ~gign
                    if real.any():
                        hit = int(np.flatnonzero(real)[np.argmax(row[real])])
                        tp[j] = True
                    elif cand.any():
                        hit = int(np.flatnonzero(cand)[np.argmax(row[cand])])
                        ign[j] = True
                    if hit >= 0:
                        if tp[j]:
                            gt_match[gi[hit]] = j
                        if not crowd[hit]:
                            taken[hit] = True
                if hit < 0 and area is not None:
                    a = parea[j]
                    if a < area[0] or a >= area[1]:
                        ign[j] = True
        return _Match(tp=tp, ign=ign, gt_match=gt_match, gt_ign=gt_ign)

    # -------------------------------------------------------------------- AP
    @staticmethod
    def _class_orders(d) -> list[np.ndarray]:
        out = []
        for c in range(len(d["labels"])):
            idx = np.flatnonzero(d["pcls"] == c)
            out.append(idx[np.argsort(-d["ps"][idx], kind="mergesort")])
        return out

    def _class_aps(self, d, orders, m: _Match, w_img=None) -> np.ndarray:
        aps = np.full(len(d["labels"]), np.nan)
        valid_gt = ~m.gt_ign
        for c, idx in enumerate(orders):
            gmask = valid_gt & (d["gcls"] == c)
            if w_img is None:
                n_gt = float(gmask.sum())
            else:
                n_gt = float(w_img[d["gimg"][gmask]].sum())
            if n_gt <= 0:
                continue
            idx = idx[~m.ign[idx]]
            w = np.ones(len(idx)) if w_img is None else w_img[d["pimg"][idx]].astype(float)
            aps[c] = _ap_sorted(m.tp[idx].astype(float), w, n_gt, self.method)
        return aps

    def _ap_records(self, labels_n, cls, score, tp, active, n_gt) -> np.ndarray:
        aps = np.full(labels_n, np.nan)
        for c in range(labels_n):
            if n_gt[c] <= 0:
                continue
            mask = active & (cls == c)
            aps[c] = average_precision(score[mask], tp[mask], n_gt[c], method=self.method)
        return aps

    # ---------------------------------------------------------------- errors
    def _errors(self, d, groups, m: _Match):
        n_p, n_g = len(d["ps"]), len(d["gcls"])
        t_f, t_b = 0.5, self.background_iou
        etype = np.full(n_p, "", dtype=object)
        target = np.full(n_p, -1, dtype=int)
        for grp in groups:
            gi, pj, iou = grp["gi"], grp["pj"], grp["iou"]
            for r, j in enumerate(pj):
                if m.tp[j] or m.ign[j]:
                    continue
                if len(gi) == 0:
                    etype[j] = "bkg"
                    continue
                row = np.where(d["g_ignore"][gi], -1.0, iou[r])
                same = d["gcls"][gi] == d["pcls"][j]
                s_row = np.where(same, row, -1.0)
                o_row = np.where(~same, row, -1.0)
                s_i, o_i = int(np.argmax(s_row)), int(np.argmax(o_row))
                s_v, o_v = s_row[s_i], o_row[o_i]
                if s_v >= t_f:
                    etype[j], target[j] = "dupe", gi[s_i]
                elif o_v >= t_f:
                    etype[j], target[j] = "cls", gi[o_i]
                elif s_v >= t_b:
                    etype[j], target[j] = "loc", gi[s_i]
                elif o_v >= t_b:
                    etype[j], target[j] = "both", gi[o_i]
                else:
                    etype[j] = "bkg"
        unmatched = (m.gt_match < 0) & ~m.gt_ign
        explained = np.zeros(n_g, dtype=bool)
        for t in ("cls", "loc"):
            tg = target[etype == t]
            explained[tg[tg >= 0]] = True
        missed = unmatched & ~explained
        return etype, target, missed

    def _oracles(self, d, m: _Match, etype, target, missed):
        L = len(d["labels"])
        valid_gt = ~m.gt_ign
        n_gt = np.array([float((valid_gt & (d["gcls"] == c)).sum()) for c in range(L)])
        active0 = ~m.ign
        tp0 = m.tp.astype(float)
        cls0 = d["pcls"].copy()
        score = d["ps"]

        def mean_ap(cls, tp, active, ngt):
            aps = self._ap_records(L, cls, score, tp, active, ngt)
            return float(np.nanmean(aps)) if np.isfinite(aps).any() else float("nan")

        base = mean_ap(cls0, tp0, active0, n_gt)
        order = np.argsort(-score, kind="mergesort")
        dap = {}
        for t in ERROR_TYPES:
            cls, tp, active, ngt = cls0.copy(), tp0.copy(), active0.copy(), n_gt.copy()
            if t == "missed":
                for c in range(L):
                    ngt[c] -= float((missed & (d["gcls"] == c)).sum())
            elif t in ("cls", "loc"):
                claimed = m.gt_match >= 0
                for j in order:
                    if etype[j] != t:
                        continue
                    g = target[j]
                    if g >= 0 and not claimed[g]:
                        claimed[g] = True
                        cls[j] = d["gcls"][g]
                        tp[j] = 1.0
                    else:
                        active[j] = False
            else:
                active &= etype != t
            dap[t] = mean_ap(cls, tp, active, ngt) - base
        fp_fixed = mean_ap(cls0, tp0, active0 & (tp0 > 0), n_gt)
        fn_ngt = np.array([float((m.tp & active0 & (cls0 == c)).sum()) for c in range(L)])
        fn_ngt = np.where(n_gt > 0, fn_ngt, 0.0)
        fn_fixed = mean_ap(cls0, tp0, active0, fn_ngt)
        return base, dap, fp_fixed - base, fn_fixed - base

    # -------------------------------------------------------------------- fit
    def fit(self, gt, pred) -> DetectionReport:
        """Evaluate detections ``pred`` against ground truth ``gt``.

        Both are DataFrames (or record lists / dicts of columns) with one row per
        box: ``image_id``, ``label``, the four box columns and, for ``pred``,
        ``score``. Images that appear in only one of them count (an image with
        no objects turns every detection into a false positive).
        """
        d = self._prepare(gt, pred)
        L, n_img = len(d["labels"]), len(d["images"])
        if L == 0:
            raise ValueError("gt and pred contain no boxes")
        groups = self._build_groups(d)
        orders = self._class_orders(d)
        thrs = sorted(set(self.iou_thresholds) | {0.5, 0.75})
        matches = {t: self._match(d, groups, t) for t in thrs}
        ap = {t: self._class_aps(d, orders, matches[t]) for t in thrs}

        def mean(x):
            return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")

        ap_avg = _nanmean_cols(np.vstack([ap[t] for t in self.iou_thresholds]))
        valid_gt = ~d["g_ignore"]
        n_gt_c = np.array([int((valid_gt & (d["gcls"] == c)).sum()) for c in range(L)])
        has_gt = n_gt_c > 0

        # bootstrap over images
        rng = np.random.default_rng(self.random_state)
        boot_map = np.full(self.n_boot, np.nan)
        boot_map50 = np.full(self.n_boot, np.nan)
        boot_c50 = np.full((self.n_boot, L), np.nan)
        boot_c = np.full((self.n_boot, L), np.nan)
        for b in range(self.n_boot):
            w = rng.multinomial(n_img, np.full(n_img, 1.0 / n_img)).astype(float)
            per_t = {t: self._class_aps(d, orders, matches[t], w) for t in thrs}
            avg = _nanmean_cols(np.vstack([per_t[t] for t in self.iou_thresholds]))
            boot_c50[b], boot_c[b] = per_t[0.5], avg
            boot_map50[b], boot_map[b] = mean(per_t[0.5]), mean(avg)

        m50 = matches[0.5]
        map50, map_ = mean(ap[0.5]), mean(ap_avg)
        lo50, hi50 = _quantiles(boot_map50, self.ci)
        lo, hi = _quantiles(boot_map, self.ci)
        metrics = {
            "map": map_,
            "map_lo": lo,
            "map_hi": hi,
            "map50": map50,
            "map50_lo": lo50,
            "map50_hi": hi50,
            "map75": mean(ap[0.75]),
            "ap_by_iou": {f"{t:.2f}": mean(ap[t]) for t in self.iou_thresholds},
        }

        # per class + PR curves + best-F1 operating points
        rows, curves = [], {}
        pooled_s, pooled_tp = [], []
        for c, lab in enumerate(d["labels"]):
            idx = orders[c][~m50.ign[orders[c]]]
            tp = m50.tp[idx].astype(float)
            s = d["ps"][idx]
            pooled_s.append(s)
            pooled_tp.append(tp)
            ctp, cfp = np.cumsum(tp), np.cumsum(1.0 - tp)
            n = n_gt_c[c]
            prec = ctp / np.maximum(ctp + cfp, _EPS)
            rec = ctp / n if n > 0 else np.full(len(tp), np.nan)
            curves[lab] = pd.DataFrame({"score": s, "precision": prec, "recall": rec, "tp": tp})
            if n > 0 and len(tp):
                f1 = 2 * prec * rec / np.maximum(prec + rec, _EPS)
                k = int(np.argmax(f1))
                best = (float(s[k]), float(prec[k]), float(rec[k]), float(f1[k]))
                max_rec = float(rec[-1])
            else:
                best = (np.nan,) * 4
                max_rec = 0.0 if n > 0 else np.nan
            ci50 = _quantiles(boot_c50[:, c], self.ci)
            cia = _quantiles(boot_c[:, c], self.ci)
            rows.append(
                {
                    "label": lab,
                    "n_gt": int(n),
                    "n_pred": int((d["pcls"] == c).sum()),
                    "ap": float(ap_avg[c]),
                    "ap_lo": cia[0],
                    "ap_hi": cia[1],
                    "ap50": float(ap[0.5][c]),
                    "ap50_lo": ci50[0],
                    "ap50_hi": ci50[1],
                    "ap75": float(ap[0.75][c]),
                    "max_recall": max_rec,
                    "best_f1": best[3],
                    "best_f1_score": best[0],
                    "best_f1_precision": best[1],
                    "best_f1_recall": best[2],
                }
            )
        per_class = pd.DataFrame(rows).set_index("label")

        # size breakdown
        size_rows = []
        for name, rng_ in self.area_ranges.items():
            ms = {t: self._match(d, groups, t, area=rng_) for t in self.iou_thresholds}
            aps = np.vstack([self._class_aps(d, orders, ms[t]) for t in self.iou_thresholds])
            any_m = ms[self.iou_thresholds[0]]
            ap50_s = (
                self._class_aps(d, orders, ms[0.5])
                if 0.5 in ms
                else self._class_aps(d, orders, self._match(d, groups, 0.5, area=rng_))
            )
            size_rows.append(
                {
                    "size": name,
                    "n_gt": int((~any_m.gt_ign).sum()),
                    "ap": mean(_nanmean_cols(aps)),
                    "ap50": mean(ap50_s),
                }
            )
        by_size = (
            pd.DataFrame(size_rows).set_index("size")
            if size_rows
            else pd.DataFrame(columns=["n_gt", "ap", "ap50"])
        )

        # error analysis at IoU 0.5
        etype, target, missed = self._errors(d, groups, m50)
        base, dap, dap_fp, dap_fn = self._oracles(d, m50, etype, target, missed)
        counts = {t: int((etype == t).sum()) for t in ERROR_TYPES if t != "missed"}
        counts["missed"] = int(missed.sum())
        n_fp = int((~m50.tp & ~m50.ign).sum())
        n_fn = int(((m50.gt_match < 0) & ~m50.gt_ign).sum())
        errors = {
            "counts": counts,
            "dap": dap,
            "dap_fp": dap_fp,
            "dap_fn": dap_fn,
            "n_tp": int(m50.tp.sum()),
            "n_fp": n_fp,
            "n_fn": n_fn,
            "largest": max(dap, key=lambda k: dap[k]) if dap else None,
        }
        ec = []
        for c, lab in enumerate(d["labels"]):
            r = {"label": lab}
            for t in ERROR_TYPES[:-1]:
                r[t] = int(((etype == t) & (d["pcls"] == c)).sum())
            r["missed"] = int((missed & (d["gcls"] == c)).sum())
            ec.append(r)
        error_counts = pd.DataFrame(ec).set_index("label")

        cmask = etype == "cls"
        if cmask.any():
            conf = pd.DataFrame(
                {
                    "predicted": [d["labels"][c] for c in d["pcls"][cmask]],
                    "actual": [d["labels"][c] for c in d["gcls"][target[cmask]]],
                }
            )
            confusions = (
                conf.value_counts()
                .rename("count")
                .reset_index()
                .sort_values(["count", "predicted"], ascending=[False, True], kind="mergesort")
                .reset_index(drop=True)
            )
        else:
            confusions = pd.DataFrame(columns=["predicted", "actual", "count"])

        # global operating point + worst images
        s_all = np.concatenate(pooled_s) if pooled_s else np.zeros(0)
        tp_all = np.concatenate(pooled_tp) if pooled_tp else np.zeros(0)
        n_valid = int(n_gt_c.sum())
        thr_score = float("nan")
        if len(s_all) and n_valid:
            o = np.argsort(-s_all, kind="mergesort")
            ctp, cfp = np.cumsum(tp_all[o]), np.cumsum(1 - tp_all[o])
            prec, rec = ctp / (ctp + cfp), ctp / n_valid
            f1 = 2 * prec * rec / np.maximum(prec + rec, _EPS)
            thr_score = float(s_all[o][int(np.argmax(f1))])
        above = d["ps"] >= thr_score if np.isfinite(thr_score) else np.zeros(len(d["ps"]), bool)
        img_rows = []
        for im in range(n_img):
            pm = (d["pimg"] == im) & above
            gm = (d["gimg"] == im) & ~m50.gt_ign
            n_tp_i = int((pm & m50.tp).sum())
            n_fp_i = int((pm & ~m50.tp & ~m50.ign).sum())
            n_g = int(gm.sum())
            img_rows.append(
                {
                    "image_id": d["images"][im],
                    "n_gt": n_g,
                    "tp": n_tp_i,
                    "fp": n_fp_i,
                    "fn": n_g - n_tp_i,
                    "errors": n_fp_i + n_g - n_tp_i,
                }
            )
        img_df = pd.DataFrame(img_rows)
        worst = (
            img_df.sort_values(["errors", "fp"], ascending=False, kind="mergesort")
            .head(self.n_worst)
            .reset_index(drop=True)
            if len(img_df)
            else img_df
        )

        diagnostics = {
            "n_images": n_img,
            "n_gt": int(n_valid),
            "n_ignore_regions": int(d["g_ignore"].sum()),
            "n_pred": int(len(d["ps"])),
            "n_pred_dropped_max_dets": d["n_dropped"],
            "n_classes_with_gt": int(has_gt.sum()),
            "extra_labels": d["extra_labels"],
            "operating_score": thr_score,
            "method": self.method,
            "iou_thresholds": list(self.iou_thresholds),
            "n_boot": self.n_boot,
            "ap50_check": base,
        }
        findings = self._findings(metrics, per_class, by_size, errors, confusions, diagnostics, d)
        return DetectionReport(
            labels=list(d["labels"]),
            metrics=metrics,
            per_class=per_class,
            by_size=by_size,
            errors=errors,
            error_counts=error_counts,
            confusions=confusions,
            worst_images=worst,
            findings=findings,
            diagnostics=diagnostics,
            _curves=curves,
        )

    # ---------------------------------------------------------------- findings
    def _findings(self, metrics, per_class, by_size, errors, confusions, diag, d) -> list[str]:
        out = []
        if diag["extra_labels"]:
            out.append(
                f"WARN: detections use labels with no ground truth "
                f"{[str(x) for x in diag['extra_labels']]} -- all of them are false "
                f"positives (label mapping mismatch?)"
            )
        if diag["n_pred_dropped_max_dets"]:
            out.append(
                f"INFO: {diag['n_pred_dropped_max_dets']} detections beyond the top "
                f"{self.max_dets} per image were dropped before scoring"
            )
        if len(d["ps"]) > 1 and np.ptp(d["ps"]) == 0:
            out.append(
                "WARN: every detection has the same score -- AP depends on input order; "
                "pass real confidences"
            )
        small = per_class[(per_class["n_gt"] > 0) & (per_class["n_gt"] < self.min_gt_per_class)]
        if len(small):
            out.append(
                f"INFO: {len(small)} class(es) have fewer than {self.min_gt_per_class} "
                f"objects ({', '.join(map(str, small.index[:5]))}); their AP is unreliable"
            )
        if np.isfinite(metrics["map50_lo"]):
            weak = per_class[per_class["ap50_hi"] < metrics["map50_lo"]]
            for lab, row in weak.sort_values("ap50").head(3).iterrows():
                out.append(
                    f"WARN: class {lab} is significantly below the rest: AP50 "
                    f"{row['ap50']:.3f} [{row['ap50_lo']:.3f}, {row['ap50_hi']:.3f}] vs "
                    f"mAP50 {metrics['map50']:.3f} [{metrics['map50_lo']:.3f}, "
                    f"{metrics['map50_hi']:.3f}]"
                )
        dap = errors["dap"]
        if dap and errors["largest"] is not None and dap[errors["largest"]] > 0.01:
            k = errors["largest"]
            hint = {
                "cls": "classification between similar classes",
                "loc": "box localisation",
                "both": "detections on the wrong object entirely",
                "dupe": "duplicate suppression (NMS threshold)",
                "bkg": "background false alarms (hard-negative mining / score threshold)",
                "missed": "recall (objects never detected)",
            }[k]
            out.append(
                f"INFO: largest fixable AP50 loss is '{k}' ({dap[k] * 100:+.1f} points): "
                f"work on {hint}"
            )
        m50, m75 = metrics["map50"], metrics["map75"]
        if np.isfinite(m50) and m50 > 0.2 and np.isfinite(m75) and m75 / m50 < 0.5:
            out.append(
                f"WARN: AP75 is {m75 / m50:.0%} of AP50 -- boxes find objects but are loose "
                f"(localisation, not recognition, limits AP)"
            )
        if "small" in by_size.index and "large" in by_size.index:
            s, la = by_size.loc["small"], by_size.loc["large"]
            if (
                s["n_gt"] >= self.min_gt_per_class
                and la["n_gt"] >= self.min_gt_per_class
                and np.isfinite(s["ap"])
                and np.isfinite(la["ap"])
                and la["ap"] - s["ap"] > 0.2
            ):
                out.append(
                    f"INFO: small objects are much harder: AP {s['ap']:.3f} (small) vs "
                    f"{la['ap']:.3f} (large)"
                )
        if len(confusions):
            top = confusions.iloc[0]
            if int(top["count"]) >= 5:
                out.append(
                    f"INFO: most common class confusion: {top['actual']} detected as "
                    f"{top['predicted']} ({int(top['count'])} times)"
                )
        return out
