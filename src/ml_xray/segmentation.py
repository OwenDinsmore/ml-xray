"""``ml_xray.segmentation`` -- semantic segmentation evaluation and error analysis.

A single mIoU number hides most of what goes wrong in a segmentation model.
:class:`SegmentationEval` takes ground-truth and predicted label masks (one
integer class id per pixel) and reports:

* **Region scores** -- per-class IoU, Dice, pixel precision and recall from the
  dataset-level confusion matrix (``ignore_index`` pixels are excluded), plus
  mIoU, pixel accuracy, mean class accuracy and frequency-weighted IoU. Every
  score gets an **image-bootstrap** percentile CI (images are resampled, so
  correlated pixels of one image stay together).
* **Boundary F1** (Csurka et al., 2013) per class: the share of predicted
  boundary pixels within ``boundary_tolerance`` pixels of a true boundary
  (precision) and vice versa (recall). A class with good IoU but poor boundary
  F1 is right about *where* but sloppy about *edges*.
* **Image-level presence errors** -- per class, the share of images that
  contain the class but get no predicted pixel of it (*missed images*) and of
  images without it that get some (*hallucinated images*). Pixel IoU barely
  notices a small object missed in many images; this does.
* **Component recall by size** -- each connected component of a class in the
  ground truth counts as detected when at least ``component_overlap`` of its
  pixels are predicted as that class. Recall is broken down into small /
  medium / large components (COCO area thresholds by default), which exposes
  models that only segment big blobs.
* **Confusion** -- row-normalised class confusion and the most confused
  (true, predicted) pairs by share of the true class's pixels.
* **Worst images** -- lowest per-image mIoU, and **findings**: weak classes
  (IoU CI entirely below the overall mIoU), boundary gaps, small-object misses,
  hallucinating classes and dominant confusions.

The module only *evaluates* predictions; it never trains or runs a model.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage

__all__ = ["SegmentationEval", "SegmentationReport", "boundary_mask"]

_SIZE_BUCKETS = ("small", "medium", "large")


def boundary_mask(mask: np.ndarray) -> np.ndarray:
    """Pixels of a boolean ``mask`` that touch a non-mask pixel (4-connectivity).

    Pixels on the image border count as boundary when they belong to the mask,
    matching the usual BF-score convention.
    """
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return mask.copy()
    eroded = ndimage.binary_erosion(
        mask, structure=ndimage.generate_binary_structure(2, 1), border_value=0
    )
    return mask & ~eroded


def _within(src: np.ndarray, dst: np.ndarray, tol: float) -> int:
    """Number of ``src`` pixels within Euclidean distance ``tol`` of a ``dst`` pixel."""
    n_src = int(src.sum())
    if n_src == 0 or not dst.any():
        return 0
    dist = ndimage.distance_transform_edt(~dst)
    return int((dist[src] <= tol).sum())


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out = np.full(np.broadcast(num, den).shape, np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


def _scores_from_confusion(cm: np.ndarray) -> dict[str, np.ndarray]:
    """Per-class and overall scores from a (..., C, C) confusion (rows = truth)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    gt = cm.sum(axis=-1).astype(float)
    pred = cm.sum(axis=-2).astype(float)
    union = gt + pred - tp
    iou = _safe_div(tp, union)
    dice = _safe_div(2 * tp, gt + pred)
    recall = _safe_div(tp, gt)
    precision = _safe_div(tp, pred)
    total = gt.sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        miou = np.nanmean(np.where(union > 0, iou, np.nan), axis=-1)
        mean_acc = np.nanmean(np.where(gt > 0, recall, np.nan), axis=-1)
        pixel_acc = _safe_div(tp.sum(axis=-1), total)
        freq = _safe_div(gt, total[..., None])
        fwiou = np.nansum(np.where(union > 0, freq * np.nan_to_num(iou), 0.0), axis=-1)
    return {
        "iou": iou,
        "dice": dice,
        "recall": recall,
        "precision": precision,
        "miou": miou,
        "mean_acc": mean_acc,
        "pixel_acc": pixel_acc,
        "fwiou": fwiou,
    }


@dataclass
class SegmentationReport:
    """Result of :meth:`SegmentationEval.report`."""

    summary: dict[str, Any]
    by_class: pd.DataFrame
    confusion: pd.DataFrame
    confused_pairs: pd.DataFrame
    components: pd.DataFrame
    per_image: pd.DataFrame
    worst_images: pd.DataFrame
    findings: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        def _clean(v: Any) -> Any:
            if isinstance(v, (np.floating, float)):
                return None if not np.isfinite(v) else float(v)
            if isinstance(v, np.integer):
                return int(v)
            if isinstance(v, (list, tuple)):
                return [_clean(x) for x in v]
            if isinstance(v, dict):
                return {k: _clean(x) for k, x in v.items()}
            return v

        def _frame(df: pd.DataFrame) -> list[dict[str, Any]]:
            return [_clean(r) for r in df.reset_index().to_dict(orient="records")]

        return {
            "summary": _clean(self.summary),
            "by_class": _frame(self.by_class),
            "confused_pairs": _frame(self.confused_pairs),
            "components": _frame(self.components),
            "worst_images": _frame(self.worst_images),
            "findings": _clean(self.findings),
        }

    def to_markdown(self) -> str:
        s = self.summary

        def f(x: Any) -> str:
            return "n/a" if x is None or not np.isfinite(x) else f"{x:.3f}"

        lo, hi = s["miou_ci"]
        lines = [
            "## Segmentation evaluation",
            "",
            f"- images: {s['n_images']}, classes: {s['n_classes']}, "
            f"scored pixels: {s['n_pixels']:,} (ignored: {s['n_ignored']:,})",
            f"- mIoU **{f(s['miou'])}** (95% CI {f(lo)}–{f(hi)}), pixel acc {f(s['pixel_acc'])}, "
            f"mean acc {f(s['mean_acc'])}, fwIoU {f(s['fwiou'])}, "
            f"mean boundary F1 {f(s['mean_boundary_f1'])}",
            "",
            "| class | IoU | IoU CI | Dice | boundary F1 | missed imgs | halluc. imgs "
            "| small recall |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for name, r in self.by_class.iterrows():
            lines.append(
                f"| {name} | {f(r['iou'])} | {f(r['iou_lo'])}–{f(r['iou_hi'])} | {f(r['dice'])} | "
                f"{f(r['boundary_f1'])} | {f(r['missed_image_rate'])} | "
                f"{f(r['hallucinated_image_rate'])} | "
                f"{f(r['small_recall'])} |"
            )
        if self.findings:
            lines += ["", "### Findings", ""]
            lines += [f"- **{x['kind']}** — {x['message']}" for x in self.findings]
        return "\n".join(lines) + "\n"


class SegmentationEval:
    """Evaluate semantic segmentation masks.

    Parameters
    ----------
    num_classes:
        Number of classes (ids ``0 .. num_classes-1``). Inferred from the data
        when omitted.
    class_names:
        Optional names, one per class id.
    ignore_index:
        Ground-truth value marking unlabelled pixels (excluded everywhere,
        including predictions at those pixels). ``None`` disables it.
    boundary_tolerance:
        Distance in pixels within which a boundary pixel counts as matched.
    component_overlap:
        Share of a ground-truth component that must be predicted as its class
        for the component to count as detected.
    size_thresholds:
        ``(small_max, medium_max)`` component areas in pixels; COCO's
        ``(32**2, 96**2)`` by default.
    n_boot, seed, ci:
        Image-bootstrap replicates, RNG seed and CI level (``n_boot=0`` skips).
    worst_k:
        Number of worst images to list.
    min_support:
        Minimum number of images containing a class before it can be flagged.
    """

    def __init__(
        self,
        num_classes: int | None = None,
        class_names: Sequence[str] | None = None,
        ignore_index: int | None = 255,
        boundary_tolerance: float = 2.0,
        component_overlap: float = 0.5,
        size_thresholds: tuple[int, int] = (32**2, 96**2),
        n_boot: int = 1000,
        seed: int = 0,
        ci: float = 0.95,
        worst_k: int = 10,
        min_support: int = 5,
    ) -> None:
        if boundary_tolerance < 0:
            raise ValueError("boundary_tolerance must be >= 0")
        if not 0 < component_overlap <= 1:
            raise ValueError("component_overlap must be in (0, 1]")
        if size_thresholds[0] >= size_thresholds[1]:
            raise ValueError("size_thresholds must be increasing")
        if not 0 < ci < 1:
            raise ValueError("ci must be in (0, 1)")
        self.num_classes = num_classes
        self.class_names = list(class_names) if class_names is not None else None
        self.ignore_index = ignore_index
        self.boundary_tolerance = float(boundary_tolerance)
        self.component_overlap = float(component_overlap)
        self.size_thresholds = size_thresholds
        self.n_boot = int(n_boot)
        self.seed = seed
        self.ci = ci
        self.worst_k = int(worst_k)
        self.min_support = int(min_support)
        self._fitted = False

    # ------------------------------------------------------------------ fit
    def _coerce(self, masks: Any, what: str) -> list[np.ndarray]:
        if isinstance(masks, np.ndarray):
            if masks.ndim == 2:
                masks = [masks]
            elif masks.ndim != 3:
                raise ValueError(f"{what} must be 2-D masks or a 3-D (n, H, W) array")
        out = []
        for i, m in enumerate(masks):
            a = np.asarray(m)
            if a.ndim != 2:
                raise ValueError(f"{what}[{i}] must be a 2-D mask, got shape {a.shape}")
            if a.dtype.kind == "f":
                if not np.all(np.isfinite(a)) or not np.all(a == np.round(a)):
                    raise ValueError(f"{what}[{i}] must hold integer class ids")
            elif a.dtype.kind not in "iub":
                raise ValueError(f"{what}[{i}] must hold integer class ids")
            out.append(a.astype(np.int64))
        return out

    def fit(
        self,
        y_true: Any,
        y_pred: Any,
        image_ids: Sequence[Any] | None = None,
    ) -> SegmentationEval:
        """Accumulate statistics for paired ground-truth and predicted masks."""
        gts = self._coerce(y_true, "y_true")
        preds = self._coerce(y_pred, "y_pred")
        if len(gts) != len(preds):
            raise ValueError(f"{len(gts)} ground-truth masks but {len(preds)} predictions")
        if not gts:
            raise ValueError("no masks given")
        ids = list(image_ids) if image_ids is not None else list(range(len(gts)))
        if len(ids) != len(gts):
            raise ValueError("image_ids must have one entry per mask")
        if len(set(ids)) != len(ids):
            raise ValueError("image_ids must be unique")

        ign = self.ignore_index
        valid_masks = []
        max_id = -1
        for i, (g, p) in enumerate(zip(gts, preds)):
            if g.shape != p.shape:
                raise ValueError(f"mask {ids[i]!r}: shape {g.shape} vs prediction {p.shape}")
            valid = np.ones(g.shape, bool) if ign is None else g != ign
            valid_masks.append(valid)
            if valid.any():
                max_id = max(max_id, int(g[valid].max()), int(p[valid].max()))
                if g[valid].min() < 0 or p[valid].min() < 0:
                    raise ValueError(f"mask {ids[i]!r}: negative class id")
        C = self.num_classes if self.num_classes is not None else max(max_id + 1, 1)
        if max_id >= C:
            raise ValueError(f"class id {max_id} >= num_classes={C}")
        if self.class_names is not None and len(self.class_names) != C:
            raise ValueError(f"{len(self.class_names)} class_names for {C} classes")
        names = self.class_names or [str(c) for c in range(C)]

        n = len(gts)
        conf = np.zeros((n, C, C), dtype=np.int64)
        bnd = np.zeros((n, C, 4), dtype=np.int64)  # pred_bnd, pred_matched, gt_bnd, gt_matched
        present_gt = np.zeros((n, C), bool)
        present_pred = np.zeros((n, C), bool)
        comp_rows: list[tuple[int, int, int, bool]] = []
        n_ignored = 0
        tol = self.boundary_tolerance
        s1, s2 = self.size_thresholds
        struct = ndimage.generate_binary_structure(2, 2)

        for i, (g, p, valid) in enumerate(zip(gts, preds, valid_masks)):
            n_ignored += int((~valid).sum())
            gv, pv = g[valid], p[valid]
            conf[i] = np.bincount(gv * C + pv, minlength=C * C).reshape(C, C)
            present_gt[i] = conf[i].sum(axis=1) > 0
            present_pred[i] = conf[i].sum(axis=0) > 0
            for c in np.flatnonzero(present_gt[i] | present_pred[i]):
                gm = (g == c) & valid
                pm = (p == c) & valid
                gb, pb = boundary_mask(gm), boundary_mask(pm)
                bnd[i, c] = (
                    int(pb.sum()),
                    _within(pb, gb, tol),
                    int(gb.sum()),
                    _within(gb, pb, tol),
                )
                if gm.any():
                    lab, k = ndimage.label(gm, structure=struct)
                    if k:
                        areas = np.bincount(lab.ravel(), minlength=k + 1)[1:]
                        hit = np.bincount(lab[pm].ravel(), minlength=k + 1)[1:]
                        for a, h in zip(areas, hit):
                            bucket = 0 if a <= s1 else (1 if a <= s2 else 2)
                            comp_rows.append(
                                (c, bucket, int(a), bool(h >= self.component_overlap * a))
                            )

        self._C, self._names, self._ids = C, names, ids
        self._conf, self._bnd = conf, bnd
        self._present_gt, self._present_pred = present_gt, present_pred
        self._comp = np.array(comp_rows, dtype=np.int64).reshape(-1, 4)
        self._n_ignored = n_ignored
        self._fitted = True
        return self

    # --------------------------------------------------------------- report
    def _bootstrap(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n, C = self._conf.shape[0], self._C
        nan = np.full(C, np.nan)
        if self.n_boot <= 0 or n < 2:
            return np.array([np.nan, np.nan]), nan, nan
        rng = np.random.default_rng(self.seed)
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=self.n_boot).astype(float)
        flat = self._conf.reshape(n, C * C).astype(float)
        boot = (w @ flat).reshape(self.n_boot, C, C)
        sc = _scores_from_confusion(boot)
        a = (1 - self.ci) / 2 * 100
        with np.errstate(invalid="ignore"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                miou_ci = np.nanpercentile(sc["miou"], [a, 100 - a])
                lo = np.nanpercentile(sc["iou"], a, axis=0)
                hi = np.nanpercentile(sc["iou"], 100 - a, axis=0)
        return miou_ci, lo, hi

    def report(self) -> SegmentationReport:
        if not self._fitted:
            raise RuntimeError("call fit() first")
        C, names = self._C, self._names
        total_cm = self._conf.sum(axis=0)
        sc = _scores_from_confusion(total_cm)
        miou_ci, iou_lo, iou_hi = self._bootstrap()

        b = self._bnd.sum(axis=0)
        bf_p = _safe_div(b[:, 1], b[:, 0])
        bf_r = _safe_div(b[:, 3], b[:, 2])
        bf1 = _safe_div(2 * bf_p * bf_r, bf_p + bf_r)
        bf1 = np.where((b[:, 0] > 0) & (b[:, 2] > 0) & np.isnan(bf1), 0.0, bf1)
        bf1 = np.where((b[:, 0] > 0) ^ (b[:, 2] > 0), 0.0, bf1)

        pg, pp = self._present_gt, self._present_pred
        n_with = pg.sum(axis=0)
        n_without = (~pg).sum(axis=0)
        missed_rate = _safe_div((pg & ~pp).sum(axis=0), n_with)
        halluc_rate = _safe_div((~pg & pp).sum(axis=0), n_without)

        comp = self._comp
        comp_records = []
        rec_by = np.full((C, 3), np.nan)
        for c in range(C):
            for k, bucket in enumerate(_SIZE_BUCKETS):
                sel = (comp[:, 0] == c) & (comp[:, 1] == k) if len(comp) else np.zeros(0, bool)
                m = int(sel.sum())
                det = int(comp[sel, 3].sum()) if m else 0
                if m:
                    rec_by[c, k] = det / m
                comp_records.append(
                    {
                        "class": names[c],
                        "size": bucket,
                        "n_components": m,
                        "detected": det,
                        "recall": det / m if m else np.nan,
                    }
                )
        components = pd.DataFrame(comp_records)

        gt_px = total_cm.sum(axis=1)
        by_class = pd.DataFrame(
            {
                "gt_pixels": gt_px,
                "pred_pixels": total_cm.sum(axis=0),
                "images_with_class": n_with,
                "iou": sc["iou"],
                "iou_lo": iou_lo,
                "iou_hi": iou_hi,
                "dice": sc["dice"],
                "precision": sc["precision"],
                "recall": sc["recall"],
                "boundary_precision": bf_p,
                "boundary_recall": bf_r,
                "boundary_f1": bf1,
                "missed_image_rate": missed_rate,
                "hallucinated_image_rate": halluc_rate,
                "small_recall": rec_by[:, 0],
                "medium_recall": rec_by[:, 1],
                "large_recall": rec_by[:, 2],
            },
            index=pd.Index(names, name="class"),
        )

        row = total_cm.sum(axis=1, keepdims=True).astype(float)
        conf_norm = _safe_div(total_cm, row)
        confusion = pd.DataFrame(conf_norm, index=pd.Index(names, name="true"), columns=names)
        pairs = []
        for t in range(C):
            for q in range(C):
                if t != q and total_cm[t, q] > 0:
                    pairs.append(
                        {
                            "true": names[t],
                            "pred": names[q],
                            "pixels": int(total_cm[t, q]),
                            "share_of_true": float(conf_norm[t, q]),
                        }
                    )
        confused_pairs = (
            pd.DataFrame(pairs, columns=["true", "pred", "pixels", "share_of_true"])
            .sort_values(["share_of_true", "pixels"], ascending=False)
            .reset_index(drop=True)
        )

        img_sc = _scores_from_confusion(self._conf)
        per_image = pd.DataFrame(
            {
                "miou": img_sc["miou"],
                "pixel_acc": img_sc["pixel_acc"],
                "n_classes_true": pg.sum(axis=1),
                "n_missed_classes": (pg & ~pp).sum(axis=1),
                "n_hallucinated_classes": (~pg & pp).sum(axis=1),
            },
            index=pd.Index(self._ids, name="image"),
        )
        worst = (
            per_image.dropna(subset=["miou"]).sort_values("miou", kind="stable").head(self.worst_k)
        )

        with np.errstate(invalid="ignore"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mean_bf1 = float(np.nanmean(bf1)) if np.isfinite(bf1).any() else np.nan

        summary = {
            "n_images": int(self._conf.shape[0]),
            "n_classes": int(C),
            "n_pixels": int(total_cm.sum()),
            "n_ignored": int(self._n_ignored),
            "miou": float(sc["miou"]),
            "miou_ci": (float(miou_ci[0]), float(miou_ci[1])),
            "pixel_acc": float(sc["pixel_acc"]),
            "mean_acc": float(sc["mean_acc"]),
            "fwiou": float(sc["fwiou"]),
            "mean_dice": float(np.nanmean(sc["dice"])) if np.isfinite(sc["dice"]).any() else np.nan,
            "mean_boundary_f1": mean_bf1,
            "boundary_tolerance": self.boundary_tolerance,
        }
        findings = self._findings(by_class, confused_pairs, float(sc["miou"]))
        return SegmentationReport(
            summary=summary,
            by_class=by_class,
            confusion=confusion,
            confused_pairs=confused_pairs,
            components=components,
            per_image=per_image,
            worst_images=worst,
            findings=findings,
        )

    def _findings(
        self, by_class: pd.DataFrame, pairs: pd.DataFrame, miou: float
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        ok = by_class["images_with_class"] >= self.min_support
        for name, r in by_class[ok].iterrows():
            if np.isfinite(r["iou_hi"]) and r["iou_hi"] < miou:
                out.append(
                    {
                        "kind": "weak_class",
                        "class": name,
                        "value": float(r["iou"]),
                        "message": f"class {name}: IoU {r['iou']:.3f} (CI up to {r['iou_hi']:.3f}) "
                        f"is below mIoU {miou:.3f}",
                    }
                )
            if (
                np.isfinite(r["iou"])
                and np.isfinite(r["boundary_f1"])
                and r["iou"] >= 0.5
                and r["boundary_f1"] < r["iou"] - 0.2
            ):
                out.append(
                    {
                        "kind": "boundary_gap",
                        "class": name,
                        "value": float(r["boundary_f1"]),
                        "message": f"class {name}: boundary F1 {r['boundary_f1']:.3f} "
                        f"far below IoU {r['iou']:.3f} "
                        f"(regions right, edges off by more than {self.boundary_tolerance:g}px)",
                    }
                )
            sm, lg = r["small_recall"], r["large_recall"]
            if np.isfinite(sm) and np.isfinite(lg) and lg - sm >= 0.3:
                out.append(
                    {
                        "kind": "small_object_miss",
                        "class": name,
                        "value": float(sm),
                        "message": f"class {name}: small-component recall {sm:.2f} "
                        f"vs large {lg:.2f}",
                    }
                )
            if np.isfinite(r["missed_image_rate"]) and r["missed_image_rate"] >= 0.2:
                out.append(
                    {
                        "kind": "missed_images",
                        "class": name,
                        "value": float(r["missed_image_rate"]),
                        "message": f"class {name}: not predicted at all in "
                        f"{r['missed_image_rate']:.0%} of images that contain it",
                    }
                )
        for name, r in by_class.iterrows():
            if np.isfinite(r["hallucinated_image_rate"]) and r["hallucinated_image_rate"] >= 0.2:
                out.append(
                    {
                        "kind": "hallucinated_images",
                        "class": name,
                        "value": float(r["hallucinated_image_rate"]),
                        "message": f"class {name}: predicted in "
                        f"{r['hallucinated_image_rate']:.0%} of images that lack it",
                    }
                )
        for _, r in pairs.head(3).iterrows():
            if r["share_of_true"] >= 0.1:
                out.append(
                    {
                        "kind": "confusion",
                        "class": r["true"],
                        "value": float(r["share_of_true"]),
                        "message": f"{r['share_of_true']:.0%} of {r['true']} pixels "
                        f"predicted as {r['pred']}",
                    }
                )
        return out
