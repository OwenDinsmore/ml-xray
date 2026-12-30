"""Keypoint / pose-estimation evaluation from coordinates you already have.

:class:`KeypointEval` takes ground-truth keypoints and a model's scored
keypoint predictions (long format: one row per object and keypoint, keyed by
image) and answers the questions one COCO keypoint AP number hides. It never
needs the model.

* **How good is it, with what uncertainty?** COCO keypoint AP from the object
  keypoint similarity (OKS)::

      ks_i = exp(-d_i^2 / (2 * s^2 * k_i^2)),   k_i = 2 * sigma_i,   s^2 = area
      OKS  = mean of ks_i over the keypoints labelled in the ground truth

  with COCO's greedy score-ordered matching per image, 101-point interpolated
  AP, ``AP50``, ``AP75``, ``AP`` over OKS 0.50:0.95, ``AR`` and the medium /
  large object-size breakdown. Image-level bootstrap intervals are given for
  every headline number. COCO per-keypoint sigmas are used for the 17 COCO
  keypoint names; other skeletons pass ``sigmas``.

* **Which keypoints fail, and how?** For each object matched at OKS 0.5, every
  labelled keypoint is classified after Ronchi & Perona (2017):

  - ``good``      -- ks >= 0.85,
  - ``jitter``    -- 0.5 <= ks < 0.85 (right joint, imprecise),
  - ``inversion`` -- ks < 0.5, but within ks 0.5 of the *left/right
    counterpart* on the same person (left wrist put on the right wrist),
  - ``swap``      -- ks < 0.5, but within ks 0.5 of a keypoint of *another*
    person in the image,
  - ``miss``      -- none of the above (or not predicted).

  Each error type is then fixed by an oracle (the affected keypoints are moved
  onto their ground truth) and the **AP gain from fixing it** (``dAP``) is
  reported, together with a perfect-rescoring oracle (``score``: scores
  replaced by each prediction's best OKS), dropping background false positives
  (``bkg``: best OKS < 0.1) and dropping unmatched objects (``fn``).

* **Per keypoint:** PCK@alpha (distance <= ``alpha`` x object scale, the
  scale being ``sqrt(area)`` or a per-object ``norm_col``, e.g. head size for
  PCKh) and mean ks with bootstrap CIs, median normalised error, error-type
  shares, and visible (``v=2``) vs occluded (``v=1``) PCK.

* **Left/right confusion:** per flip pair (``left_*``/``right_*`` names, or
  ``flip_pairs``), the rate at which *both* keypoints are inverted (the
  skeleton is mirrored) with a Wilson interval.

* **Who is it worse for?** With ``group_col`` (a per-object column such as
  crowding, camera or skin tone), per-group recall, object OKS (0 when
  unmatched) and PCK, and the OKS gap vs the other objects permutation-tested
  with Benjamini-Hochberg control.

* **Is the candidate better?** ``fit(gt, pred, candidate=...)`` compares two
  models on the same images with a paired image bootstrap of the AP and
  per-keypoint PCK differences.

Ground-truth objects with no labelled keypoint are dropped (COCO ignores them
for keypoint AP) and counted in :attr:`KeypointReport.diagnostics`. Without an
``area_col``, an object's area is the area of the box around its labelled
keypoints (smaller than the COCO segment area, so OKS is stricter).

Example
-------
>>> from ml_xray.keypoints import KeypointEval
>>> report = KeypointEval().fit(gt_df, pred_df)  # doctest: +SKIP
>>> print(report.summary())  # doctest: +SKIP
>>> report.per_keypoint.sort_values("pck").head()  # doctest: +SKIP
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "KeypointEval",
    "KeypointReport",
    "COCO_KEYPOINTS",
    "COCO_SIGMAS",
    "object_keypoint_similarity",
]

_EPS = np.spacing(1)
_RECALL_POINTS = np.linspace(0.0, 1.0, 101)
_DEFAULT_OKS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
_COCO_AREAS = {"medium": (32.0**2, 96.0**2), "large": (96.0**2, float("inf"))}

COCO_KEYPOINTS = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
COCO_SIGMAS = dict(
    zip(
        COCO_KEYPOINTS,
        (
            0.026,
            0.025,
            0.025,
            0.035,
            0.035,
            0.079,
            0.079,
            0.072,
            0.072,
            0.062,
            0.062,
            0.107,
            0.107,
            0.087,
            0.087,
            0.089,
            0.089,
        ),
    )
)
ERROR_TYPES = ("good", "jitter", "inversion", "swap", "miss")
_GOOD, _JITTER, _INV, _SWAP, _MISS = range(5)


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
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if np.isfinite(v) else None
    if isinstance(value, np.generic):
        return value.item()
    return value


def _keypoint_ks(pred_xy, gt_xy, area, sigmas) -> np.ndarray:
    """Per-keypoint similarity; broadcasts, missing (NaN) predictions give 0."""
    d2 = np.sum((np.asarray(pred_xy, float) - np.asarray(gt_xy, float)) ** 2, axis=-1)
    var = (2.0 * np.asarray(sigmas, float)) ** 2
    e = d2 / var / (np.asarray(area, float)[..., None] + _EPS) / 2.0
    ks = np.exp(-e)
    return np.where(np.isfinite(ks), ks, 0.0)


def object_keypoint_similarity(pred_xy, gt_xy, gt_visible, area, sigmas) -> np.ndarray:
    """COCO OKS between predictions ``(P, K, 2)`` and ground truth ``(G, K, 2)``.

    ``gt_visible`` is ``(G, K)`` (``> 0`` = labelled), ``area`` is ``(G,)``,
    ``sigmas`` is ``(K,)``. Returns ``(P, G)``; NaN predicted coordinates count
    as ks 0 and ground truth with no labelled keypoint gives NaN.
    """
    p = np.asarray(pred_xy, float).reshape(-1, len(sigmas), 2)
    g = np.asarray(gt_xy, float).reshape(-1, len(sigmas), 2)
    lab = np.asarray(gt_visible).reshape(len(g), -1) > 0
    area = np.asarray(area, float).reshape(-1)
    if len(p) == 0 or len(g) == 0:
        return np.zeros((len(p), len(g)))
    ks = _keypoint_ks(p[:, None], np.where(lab[..., None], g, 0.0)[None], area[None, :], sigmas)
    n = lab.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (ks * lab[None]).sum(axis=-1) / n[None, :]


def _ap_sorted(tp: np.ndarray, w: np.ndarray, n_gt: float) -> float:
    """101-point interpolated AP of predictions already sorted by descending score."""
    if not n_gt > 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    ctp = np.cumsum(w * tp)
    cfp = np.cumsum(w * (1.0 - tp))
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    env = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, _RECALL_POINTS - 1e-12, side="left")
    p = np.where(idx < len(env), env[np.minimum(idx, len(env) - 1)], 0.0)
    return float(p.mean())


def _quantiles(samples, ci: float) -> tuple[float, float]:
    s = np.asarray(samples, float)
    s = s[np.isfinite(s)]
    if len(s) < 2:
        return float("nan"), float("nan")
    a = (1.0 - ci) / 2.0
    return float(np.quantile(s, a)), float(np.quantile(s, 1.0 - a))


def _wilson(k: float, n: float, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / np.arange(1, len(pv) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(pv)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def _auto_flip(names) -> np.ndarray:
    index = {n: i for i, n in enumerate(names)}
    flip = np.full(len(names), -1, dtype=int)
    swaps = (("left", "right"), ("Left", "Right"), ("l_", "r_"), ("L_", "R_"))
    for i, n in enumerate(names):
        for a, b in swaps:
            for x, y in ((a, b), (b, a)):
                if n.startswith(x) or (len(x) > 2 and x in n):
                    other = n.replace(x, y, 1)
                    if other in index and other != n:
                        flip[i] = index[other]
                        break
            if flip[i] >= 0:
                break
    return flip


@dataclass
class _Run:
    """Matching of one set of predictions against the ground truth."""

    order: np.ndarray  # predictions sorted by descending score (kept ones only)
    tp: np.ndarray  # (T, R, P) bool
    act: np.ndarray  # (T, R, P) bool -- counted (not ignored)
    gt_act: np.ndarray  # (R, G) bool
    match50: np.ndarray  # (P,) gt index matched at OKS 0.5 (range "all"), -1 if none
    gt_match50: np.ndarray  # (G,) prediction index, -1 if none
    best_oks: np.ndarray  # (P,) best OKS with any ground truth in the image
    pair_oks: np.ndarray  # (P,) OKS with the matched object at 0.5 (nan if none)


@dataclass
class KeypointReport:
    """Result of :meth:`KeypointEval.fit`."""

    keypoints: list
    metrics: dict
    per_keypoint: pd.DataFrame
    errors: pd.DataFrame
    flip_pairs: pd.DataFrame
    groups: pd.DataFrame
    comparison: dict
    worst_objects: pd.DataFrame
    findings: list[str]
    diagnostics: dict

    @property
    def ap(self) -> float:
        """AP averaged over OKS 0.50:0.95."""
        return self.metrics["ap"]

    @property
    def ap50(self) -> float:
        return self.metrics["ap50"]

    def summary(self) -> str:
        m, d = self.metrics, self.diagnostics
        lines = [
            f"KeypointEval: images={d['n_images']} objects={d['n_gt']} "
            f"predictions={d['n_pred']} keypoints={len(self.keypoints)}",
            f"  AP={m['ap']:.3f} [{m['ap_lo']:.3f}, {m['ap_hi']:.3f}]  "
            f"AP50={m['ap50']:.3f} [{m['ap50_lo']:.3f}, {m['ap50_hi']:.3f}]  "
            f"AP75={m['ap75']:.3f}  AR={m['ar']:.3f}",
        ]
        sizes = [
            f"{k[3:]} {m[k]:.3f}" for k in m if k.startswith("ap_") and k[3:] in d["area_ranges"]
        ]
        if sizes:
            lines.append("  by size: " + ", ".join(sizes))
        lines.append(
            f"  PCK@{d['pck_alpha']:g}={m['pck']:.3f} [{m['pck_lo']:.3f}, {m['pck_hi']:.3f}] "
            f"on objects matched at OKS 0.5 (recall {m['recall50']:.3f})"
        )
        if len(self.errors):
            parts = [
                f"{t} {r['share']:.1%}/{r['dap'] * 100:+.1f}"
                for t, r in self.errors.iterrows()
                if t in ERROR_TYPES[1:]
            ]
            lines.append(
                "  keypoint errors (share / AP gain if fixed, points): " + ", ".join(parts)
            )
            rest = [
                f"{t} {r['dap'] * 100:+.1f}"
                for t, r in self.errors.iterrows()
                if t in ("score", "bkg", "fn")
            ]
            lines.append("  oracles: " + ", ".join(rest))
        weak = self.per_keypoint.dropna(subset=["pck"]).sort_values("pck").head(3)
        for name, r in weak.iterrows():
            lines.append(
                f"  weak keypoint {name}: PCK {r['pck']:.3f} [{r['pck_lo']:.3f}, "
                f"{r['pck_hi']:.3f}] (n={int(r['n'])})"
            )
        if self.comparison:
            c = self.comparison
            lines.append(
                f"  candidate - base: AP {c['ap_diff']:+.3f} [{c['ap_diff_lo']:+.3f}, "
                f"{c['ap_diff_hi']:+.3f}] p={c['ap_p']:.3f} -> {c['verdict']}"
            )
        if self.findings:
            lines.append("findings:")
            lines += [f"  - {f}" for f in self.findings]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return _jsonable(
            {
                "keypoints": self.keypoints,
                "metrics": self.metrics,
                "per_keypoint": self.per_keypoint,
                "errors": self.errors,
                "flip_pairs": self.flip_pairs,
                "groups": self.groups,
                "comparison": self.comparison,
                "worst_objects": self.worst_objects,
                "findings": self.findings,
                "diagnostics": self.diagnostics,
            }
        )

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def __repr__(self) -> str:
        m = self.metrics
        return (
            f"KeypointReport(AP={m['ap']:.3f}, AP50={m['ap50']:.3f}, "
            f"keypoints={len(self.keypoints)}, findings={len(self.findings)})"
        )


class KeypointEval:
    """Evaluate keypoint predictions against ground truth (COCO OKS protocol).

    Parameters
    ----------
    sigmas:
        ``{keypoint: sigma}`` per-keypoint falloff. Defaults to the COCO sigmas
        when every keypoint has a COCO name; otherwise required (or set
        ``default_sigma``).
    default_sigma:
        Sigma for keypoints missing from ``sigmas`` (``None`` = error).
    flip_pairs:
        ``[(left_name, right_name), ...]``; default inferred from
        ``left``/``right`` (or ``l_``/``r_``) names.
    oks_thresholds:
        OKS thresholds averaged for ``AP`` (default 0.50:0.05:0.95); 0.5 and 0.75
        are always included.
    max_dets:
        Top-scoring predictions kept per image (COCO keypoints: 20).
    area_ranges:
        ``{name: (lo, hi)}`` object-area ranges (default COCO medium / large).
    pck_alpha:
        PCK threshold as a fraction of the object scale.
    image_col, object_col, keypoint_col, x_col, y_col:
        Long-format columns shared by ground truth and predictions. ``object_col``
        identifies a person/instance within an image (a predicted instance id
        for predictions).
    visibility_col:
        Ground-truth visibility (0 = not labelled, 1 = labelled but occluded,
        2 = visible). Missing column = all labelled and visible; NaN
        coordinates are never labelled.
    score_col:
        Prediction instance score (the max over an instance's rows is used).
    area_col, norm_col, group_col:
        Optional per-object ground-truth columns: OKS area, PCK normaliser,
        audit group.
    n_boot, ci, random_state:
        Image bootstrap (``n_boot=0`` disables intervals).
    n_perm:
        Permutations for the group-gap test.
    min_n:
        Keypoints / groups / pairs with fewer labelled cases are not flagged.
    n_worst:
        Rows in :attr:`KeypointReport.worst_objects`.
    """

    def __init__(
        self,
        sigmas: dict | None = None,
        default_sigma: float | None = None,
        flip_pairs=None,
        oks_thresholds=None,
        max_dets: int | None = 20,
        area_ranges: dict | None = None,
        pck_alpha: float = 0.1,
        image_col: str = "image_id",
        object_col: str = "object_id",
        keypoint_col: str = "keypoint",
        x_col: str = "x",
        y_col: str = "y",
        visibility_col: str = "v",
        score_col: str = "score",
        area_col: str | None = "area",
        norm_col: str | None = None,
        group_col: str | None = None,
        n_boot: int = 200,
        ci: float = 0.95,
        random_state: int | None = 0,
        n_perm: int = 2000,
        min_n: int = 20,
        n_worst: int = 10,
    ):
        ts = _DEFAULT_OKS if oks_thresholds is None else tuple(oks_thresholds)
        ts = tuple(sorted({round(float(t), 6) for t in ts} | {0.5, 0.75}))
        if any(not 0.0 < t <= 1.0 for t in ts):
            raise ValueError("oks_thresholds must be in (0, 1]")
        if not 0.0 < ci < 1.0:
            raise ValueError("ci must be in (0, 1)")
        if not pck_alpha > 0:
            raise ValueError("pck_alpha must be > 0")
        if max_dets is not None and max_dets < 1:
            raise ValueError("max_dets must be >= 1 or None")
        if default_sigma is not None and not default_sigma > 0:
            raise ValueError("default_sigma must be > 0")
        self.sigmas = None if sigmas is None else dict(sigmas)
        if self.sigmas is not None and any(not float(s) > 0 for s in self.sigmas.values()):
            raise ValueError("sigmas must be > 0")
        self.default_sigma = default_sigma
        self.flip_pairs = None if flip_pairs is None else [tuple(p) for p in flip_pairs]
        self.oks_thresholds = ts
        self.max_dets = max_dets
        self.area_ranges = dict(_COCO_AREAS if area_ranges is None else area_ranges)
        self.pck_alpha = float(pck_alpha)
        self.image_col = image_col
        self.object_col = object_col
        self.keypoint_col = keypoint_col
        self.x_col = x_col
        self.y_col = y_col
        self.visibility_col = visibility_col
        self.score_col = score_col
        self.area_col = area_col
        self.norm_col = norm_col
        self.group_col = group_col
        self.n_boot = int(n_boot)
        self.ci = float(ci)
        self.random_state = random_state
        self.n_perm = int(n_perm)
        self.min_n = int(min_n)
        self.n_worst = int(n_worst)

    # ------------------------------------------------------------------ input
    def _frame(self, data, name: str, is_gt: bool) -> pd.DataFrame:
        df = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        need = [self.image_col, self.object_col, self.keypoint_col, self.x_col, self.y_col]
        if not is_gt:
            need.append(self.score_col)
        else:
            need += [c for c in (self.norm_col, self.group_col) if c is not None]
        missing = [c for c in need if c not in df.columns]
        if missing:
            raise ValueError(f"{name} is missing columns {missing}")
        keys = [self.image_col, self.object_col, self.keypoint_col]
        if df.duplicated(keys).any():
            raise ValueError(f"{name} has duplicate (image, object, keypoint) rows")
        return df

    def _names_sigmas(self, g: pd.DataFrame, preds: list[pd.DataFrame]):
        names = list(pd.unique(g[self.keypoint_col]))
        for p in preds:
            extra = set(pd.unique(p[self.keypoint_col])) - set(names)
            if extra:
                raise ValueError(f"pred has keypoints not in gt: {sorted(map(str, extra))}")
        if self.sigmas is None and all(n in COCO_SIGMAS for n in names):
            names = [n for n in COCO_KEYPOINTS if n in set(names)]
            src = COCO_SIGMAS
        else:
            src = self.sigmas or {}
        sig, defaulted = [], []
        for n in names:
            if n in src:
                sig.append(float(src[n]))
            elif self.default_sigma is not None:
                sig.append(float(self.default_sigma))
                defaulted.append(n)
            else:
                raise ValueError(
                    f"no sigma for keypoint {n!r}: pass sigmas={{name: sigma}} or default_sigma"
                )
        if self.flip_pairs is None:
            flip = _auto_flip([str(n) for n in names])
        else:
            index = {n: i for i, n in enumerate(names)}
            flip = np.full(len(names), -1, dtype=int)
            for a, b in self.flip_pairs:
                if a not in index or b not in index:
                    raise ValueError(f"flip pair {(a, b)} names unknown keypoints")
                flip[index[a]], flip[index[b]] = index[b], index[a]
        return names, np.array(sig), flip, defaulted

    def _arrays(self, df: pd.DataFrame, names, img_index, is_gt: bool) -> dict:
        kp_index = {n: i for i, n in enumerate(names)}
        k = len(names)
        if len(df) == 0:
            return dict(
                img=np.zeros(0, int),
                xy=np.zeros((0, k, 2)),
                vis=np.zeros((0, k), int),
                score=np.zeros(0),
                ids=[],
                df=df,
                codes=np.zeros(0, int),
            )
        mi = pd.MultiIndex.from_frame(df[[self.image_col, self.object_col]])
        codes, uniques = pd.factorize(mi)
        n = len(uniques)
        kc = np.array([kp_index[x] for x in df[self.keypoint_col]], dtype=int)
        x = pd.to_numeric(df[self.x_col], errors="coerce").to_numpy(float)
        y = pd.to_numeric(df[self.y_col], errors="coerce").to_numpy(float)
        if np.isinf(x).any() or np.isinf(y).any():
            raise ValueError("coordinates must be finite (use NaN for missing)")
        xy = np.full((n, k, 2), np.nan)
        xy[codes, kc, 0] = x
        xy[codes, kc, 1] = y
        vis = np.zeros((n, k), dtype=int)
        if is_gt:
            if self.visibility_col in df.columns:
                v = pd.to_numeric(df[self.visibility_col], errors="coerce").fillna(0)
                v = v.to_numpy().astype(int)
            else:
                v = np.full(len(df), 2)
            vis[codes, kc] = v
            vis[np.isnan(xy).any(axis=-1)] = 0
            xy[vis == 0] = np.nan
        img = np.array([img_index[i] for i in uniques.get_level_values(0)], dtype=int)
        score = np.zeros(n)
        if not is_gt:
            s = pd.to_numeric(df[self.score_col], errors="coerce").to_numpy(float)
            if not np.isfinite(s).all():
                raise ValueError("pred has non-finite scores")
            score = pd.Series(s).groupby(codes).max().reindex(range(n)).to_numpy()
        return dict(img=img, xy=xy, vis=vis, score=score, ids=list(uniques), df=df, codes=codes)

    def _first(self, a: dict, col: str) -> np.ndarray:
        return pd.Series(a["df"][col].to_numpy()).groupby(a["codes"]).first().to_numpy()

    def _prepare(self, gt, pred, candidate):
        g = self._frame(gt, "gt", is_gt=True)
        preds = [self._frame(pred, "pred", is_gt=False)]
        if candidate is not None:
            preds.append(self._frame(candidate, "candidate", is_gt=False))
        names, sig, flip, defaulted = self._names_sigmas(g, preds)
        img_codes, images = pd.factorize(
            pd.concat([g[self.image_col]] + [p[self.image_col] for p in preds], ignore_index=True)
        )
        img_index = {im: i for i, im in enumerate(images)}
        ga = self._arrays(g, names, img_index, is_gt=True)
        lab = ga["vis"] > 0
        has = lab.any(axis=1)
        n_unlabelled = int((~has).sum())
        if not has.any():
            raise ValueError("gt has no labelled keypoints")
        xs, ys = ga["xy"][..., 0], ga["xy"][..., 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            box_area = (np.nanmax(xs, 1) - np.nanmin(xs, 1)) * (np.nanmax(ys, 1) - np.nanmin(ys, 1))
        if self.area_col is not None and self.area_col in g.columns:
            area = pd.to_numeric(pd.Series(self._first(ga, self.area_col)), errors="coerce")
            area = area.to_numpy(float)
            area_source = self.area_col
            if not (np.isfinite(area[has]).all() and (area[has] > 0).all()):
                raise ValueError(f"gt '{self.area_col}' must be positive and finite")
        else:
            area = np.maximum(np.nan_to_num(box_area, nan=1.0), 1.0)
            area_source = "keypoint_box"
        if self.norm_col is not None:
            norm = pd.to_numeric(pd.Series(self._first(ga, self.norm_col)), errors="coerce")
            norm = norm.to_numpy(float)
            if not (np.isfinite(norm[has]).all() and (norm[has] > 0).all()):
                raise ValueError(f"gt '{self.norm_col}' must be positive and finite")
        else:
            norm = np.sqrt(area)
        group = self._first(ga, self.group_col) if self.group_col else None
        keep = np.flatnonzero(has)
        gt = dict(
            img=ga["img"][keep],
            xy=ga["xy"][keep],
            vis=ga["vis"][keep],
            area=area[keep],
            norm=norm[keep],
            group=None if group is None else group[keep],
            ids=[ga["ids"][i] for i in keep],
        )
        pa = []
        n_dropped = []
        for p in preds:
            a = self._arrays(p, names, img_index, is_gt=False)
            keep_p = np.ones(len(a["score"]), dtype=bool)
            if self.max_dets is not None and len(keep_p):
                order = np.lexsort((np.arange(len(keep_p)), -a["score"], a["img"]))
                si = a["img"][order]
                starts = np.r_[0, np.flatnonzero(np.diff(si)) + 1]
                counts = np.diff(np.r_[starts, len(order)])
                rank = np.empty(len(order), dtype=int)
                rank[order] = np.arange(len(order)) - np.repeat(starts, counts)
                keep_p = rank < self.max_dets
            n_dropped.append(int((~keep_p).sum()))
            px, py = a["xy"][..., 0], a["xy"][..., 1]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                parea = (np.nanmax(px, 1) - np.nanmin(px, 1)) * (
                    np.nanmax(py, 1) - np.nanmin(py, 1)
                )
            pa.append(
                dict(
                    img=a["img"][keep_p],
                    xy=a["xy"][keep_p],
                    score=a["score"][keep_p],
                    area=np.nan_to_num(parea[keep_p], nan=0.0),
                    ids=[a["ids"][i] for i in np.flatnonzero(keep_p)],
                )
            )
        return dict(
            names=names,
            sigmas=sig,
            flip=flip,
            defaulted=defaulted,
            images=list(images),
            gt=gt,
            preds=pa,
            n_unlabelled=n_unlabelled,
            n_dropped=n_dropped,
            area_source=area_source,
        )

    # --------------------------------------------------------------- matching
    def _run(self, d, p, xy=None, score=None, gt_keep=None, ranges=None) -> _Run:
        gt = d["gt"]
        xy = p["xy"] if xy is None else xy
        score = p["score"] if score is None else score
        ranges = {"all": (0.0, float("inf")), **self.area_ranges} if ranges is None else ranges
        gt_keep = np.ones(len(gt["img"]), bool) if gt_keep is None else gt_keep
        n_p, n_g = len(score), len(gt["img"])
        ths = self.oks_thresholds
        rlist = list(ranges.values())
        tp = np.zeros((len(ths), len(rlist), n_p), bool)
        act = np.zeros((len(ths), len(rlist), n_p), bool)
        gt_act = np.zeros((len(rlist), n_g), bool)
        for ri, (lo, hi) in enumerate(rlist):
            gt_act[ri] = gt_keep & (gt["area"] >= lo) & (gt["area"] < hi)
        match50 = np.full(n_p, -1, int)
        gt_match50 = np.full(n_g, -1, int)
        best = np.zeros(n_p)
        pair = np.full(n_p, np.nan)
        i50 = ths.index(0.5)
        n_img = len(d["images"])
        g_sorted = np.argsort(gt["img"], kind="mergesort")
        g_split = np.split(g_sorted, np.searchsorted(gt["img"][g_sorted], np.arange(1, n_img)))
        p_sorted = np.lexsort((np.arange(n_p), -score, p["img"]))
        p_split = np.split(p_sorted, np.searchsorted(p["img"][p_sorted], np.arange(1, n_img)))
        for im in range(n_img):
            pj, gi = p_split[im], g_split[im]
            if len(pj) == 0:
                continue
            if len(gi) == 0:
                act[:, :, pj] = True
                for ri, (lo, hi) in enumerate(rlist):
                    out = (p["area"][pj] < lo) | (p["area"][pj] >= hi)
                    act[:, ri, pj[out]] = False
                continue
            om = object_keypoint_similarity(
                xy[pj], gt["xy"][gi], gt["vis"][gi], gt["area"][gi], d["sigmas"]
            )
            ov = np.where(gt_keep[gi][None, :], om, 0.0)
            best[pj] = ov.max(axis=1)
            for ri, (lo, hi) in enumerate(rlist):
                g_ign = ~gt_act[ri, gi]
                gorder = np.argsort(g_ign, kind="mergesort")
                p_out = (p["area"][pj] < lo) | (p["area"][pj] >= hi)
                for ti, thr in enumerate(ths):
                    gtm = np.full(len(gi), -1)
                    for a in range(len(pj)):
                        bound = min(thr, 1 - 1e-10)
                        m = -1
                        for gl in gorder:
                            if gtm[gl] >= 0:
                                continue
                            if m > -1 and not g_ign[m] and g_ign[gl]:
                                break
                            if om[a, gl] < bound:
                                continue
                            bound = om[a, gl]
                            m = gl
                        if m == -1:
                            act[ti, ri, pj[a]] = not p_out[a]
                            continue
                        gtm[m] = a
                        tp[ti, ri, pj[a]] = not g_ign[m]
                        act[ti, ri, pj[a]] = not g_ign[m]
                        if ti == i50 and ri == 0 and not g_ign[m]:
                            match50[pj[a]] = gi[m]
                            gt_match50[gi[m]] = pj[a]
                            pair[pj[a]] = om[a, m]
        order = np.argsort(-score, kind="mergesort")
        return _Run(order, tp, act, gt_act, match50, gt_match50, best, pair)

    def _aps(self, run: _Run, d, p, w_img=None) -> dict:
        n_img = len(d["images"])
        w_img = np.ones(n_img) if w_img is None else w_img
        wp = w_img[p["img"]][run.order]
        wg = w_img[d["gt"]["img"]]
        ths = self.oks_thresholds
        rnames = ["all"] + list(self.area_ranges)
        out = {}
        for ri, rn in enumerate(rnames[: run.tp.shape[1]]):
            ngt = float(wg[run.gt_act[ri]].sum())
            aps, ars = [], []
            for ti in range(len(ths)):
                a = run.act[ti, ri][run.order]
                t = run.tp[ti, ri][run.order][a].astype(float)
                aps.append(_ap_sorted(t, wp[a], ngt))
                ars.append(float((t * wp[a]).sum() / ngt) if ngt > 0 else np.nan)
            mean = float(np.mean(aps)) if np.isfinite(aps).all() else float("nan")
            if rn == "all":
                out["ap"] = mean
                out["ap50"] = aps[ths.index(0.5)]
                out["ap75"] = aps[ths.index(0.75)]
                out["ar"] = float(np.mean(ars)) if np.isfinite(ars).all() else float("nan")
            else:
                out[f"ap_{rn}"] = mean
        return out

    # -------------------------------------------------------------- keypoints
    def _pairs(self, d, p, run: _Run) -> dict:
        """Per matched (pred, gt) keypoint similarity, error type and PCK."""
        gt, sig, flip = d["gt"], d["sigmas"], d["flip"]
        pj = np.flatnonzero(run.match50 >= 0)
        gi = run.match50[pj]
        k = len(sig)
        pxy, gxy = p["xy"][pj], gt["xy"][gi]
        lab = gt["vis"][gi] > 0
        ks = _keypoint_ks(pxy, np.nan_to_num(gxy), gt["area"][gi], sig)
        ks = np.where(lab, ks, np.nan)
        dist = np.sqrt(np.sum((pxy - gxy) ** 2, axis=-1))
        nerr = dist / gt["norm"][gi][:, None]
        correct = np.where(lab, np.nan_to_num(nerr, nan=np.inf) <= self.pck_alpha, False)
        has_flip = flip >= 0
        fi = np.where(has_flip, flip, 0)
        ks_inv = _keypoint_ks(pxy, np.nan_to_num(gxy[:, fi]), gt["area"][gi], sig)
        ks_inv = np.where(has_flip[None] & (gt["vis"][gi][:, fi] > 0), ks_inv, 0.0)
        ks_swap = np.zeros((len(pj), k))
        for r in range(len(pj)):
            others = np.flatnonzero(
                (gt["img"] == gt["img"][gi[r]]) & (np.arange(len(gt["img"])) != gi[r])
            )
            for o in others:
                for cand in (np.arange(k), fi):
                    s = _keypoint_ks(pxy[r], np.nan_to_num(gt["xy"][o][cand]), gt["area"][o], sig)
                    ok = gt["vis"][o][cand] > 0
                    if cand is fi:
                        ok &= has_flip
                    ks_swap[r] = np.maximum(ks_swap[r], np.where(ok, s, 0.0))
        etype = np.full((len(pj), k), -1, int)
        ksn = np.nan_to_num(ks, nan=0.0)
        etype[lab] = _MISS
        etype[lab & (ks_swap >= 0.5)] = _SWAP
        etype[lab & (ks_inv >= 0.5)] = _INV
        etype[lab & (ksn >= 0.5)] = _JITTER
        etype[lab & (ksn >= 0.85)] = _GOOD
        return dict(
            pj=pj,
            gi=gi,
            img=gt["img"][gi],
            lab=lab,
            vis=gt["vis"][gi],
            ks=ks,
            nerr=np.where(lab, nerr, np.nan),
            correct=correct,
            etype=etype,
        )

    def _kp_boot_sums(self, pr, n_img):
        k = pr["lab"].shape[1]
        S = np.zeros((n_img, k))
        N = np.zeros((n_img, k))
        KS = np.zeros((n_img, k))
        np.add.at(S, pr["img"], pr["correct"].astype(float))
        np.add.at(N, pr["img"], pr["lab"].astype(float))
        np.add.at(KS, pr["img"], np.nan_to_num(pr["ks"]))
        return S, N, KS

    def _per_keypoint(self, d, pr, W) -> pd.DataFrame:
        names, n_img = d["names"], len(d["images"])
        S, N, KS = self._kp_boot_sums(pr, n_img)
        lab, correct, vis = pr["lab"], pr["correct"], pr["vis"]
        rows = []
        if W is not None:
            with np.errstate(invalid="ignore", divide="ignore"):
                bp = (W @ S) / (W @ N)
                bk = (W @ KS) / (W @ N)
        for j, name in enumerate(names):
            n = int(lab[:, j].sum())
            row = dict(keypoint=name, sigma=float(d["sigmas"][j]), n=n)
            row["pck"] = float(correct[:, j].sum() / n) if n else np.nan
            row["pck_lo"], row["pck_hi"] = (
                _quantiles(bp[:, j], self.ci) if W is not None else (np.nan,) * 2
            )
            row["mean_ks"] = float(np.nanmean(pr["ks"][:, j])) if n else np.nan
            row["ks_lo"], row["ks_hi"] = (
                _quantiles(bk[:, j], self.ci) if W is not None else (np.nan,) * 2
            )
            row["median_error"] = float(np.nanmedian(pr["nerr"][:, j])) if n else np.nan
            for vname, vv in (("visible", 2), ("occluded", 1)):
                m = vis[:, j] == vv
                row[f"n_{vname}"] = int(m.sum())
                row[f"pck_{vname}"] = float(correct[m, j].mean()) if m.any() else np.nan
            for t, tname in enumerate(ERROR_TYPES):
                row[tname] = float((pr["etype"][:, j] == t).sum() / n) if n else np.nan
            rows.append(row)
        return pd.DataFrame(rows).set_index("keypoint")

    def _flip_table(self, d, pr) -> pd.DataFrame:
        names, flip = d["names"], d["flip"]
        rows = []
        for a in range(len(names)):
            b = flip[a]
            if b <= a:
                continue
            both = pr["lab"][:, a] & pr["lab"][:, b]
            n = int(both.sum())
            inv_a = pr["etype"][:, a] == _INV
            inv_b = pr["etype"][:, b] == _INV
            full = int((both & inv_a & inv_b).sum())
            part = int((both & (inv_a ^ inv_b)).sum())
            lo, hi = _wilson(full, n)
            rows.append(
                dict(
                    left=names[a],
                    right=names[b],
                    n=n,
                    flipped=full,
                    flip_rate=full / n if n else np.nan,
                    flip_lo=lo,
                    flip_hi=hi,
                    partial_rate=part / n if n else np.nan,
                )
            )
        cols = ["left", "right", "n", "flipped", "flip_rate", "flip_lo", "flip_hi", "partial_rate"]
        return pd.DataFrame(rows, columns=cols)

    def _errors(self, d, p, run, pr, base_ap) -> pd.DataFrame:
        gt = d["gt"]
        ranges = {"all": (0.0, float("inf"))}
        n_lab = max(int(pr["lab"].sum()), 1)
        rows = []

        def ap_of(r):
            return self._aps(r, d, p)["ap"]

        for t, tname in enumerate(ERROR_TYPES[1:], start=1):
            sel = pr["etype"] == t
            cnt = int(sel.sum())
            dap = 0.0
            if cnt:
                xy = p["xy"].copy()
                rr, kk = np.nonzero(sel)
                xy[pr["pj"][rr], kk] = gt["xy"][pr["gi"][rr], kk]
                dap = ap_of(self._run(d, p, xy=xy, ranges=ranges)) - base_ap
            rows.append(dict(error=tname, level="keypoint", count=cnt, share=cnt / n_lab, dap=dap))
        # perfect rescoring
        new_score = run.best_oks + 1e-9 * (p["score"] - p["score"].min()) / (np.ptp(p["score"]) + 1)
        dap = (
            ap_of(self._run(d, p, score=new_score, ranges=ranges)) - base_ap
            if len(new_score)
            else 0.0
        )
        rows.append(
            dict(error="score", level="ranking", count=len(new_score), share=np.nan, dap=dap)
        )
        bkg = run.best_oks < 0.1
        dap = 0.0
        if bkg.any():
            q = {
                **p,
                "img": p["img"][~bkg],
                "xy": p["xy"][~bkg],
                "score": p["score"][~bkg],
                "area": p["area"][~bkg],
            }
            dap = ap_of(self._run(d, q, ranges=ranges)) - base_ap
        n_pred = max(len(bkg), 1)
        rows.append(
            dict(
                error="bkg",
                level="prediction",
                count=int(bkg.sum()),
                share=bkg.sum() / n_pred,
                dap=dap,
            )
        )
        fn = run.gt_match50 < 0
        dap = 0.0
        if fn.any() and (~fn).any():
            dap = ap_of(self._run(d, p, gt_keep=~fn, ranges=ranges)) - base_ap
        rows.append(dict(error="fn", level="object", count=int(fn.sum()), share=fn.mean(), dap=dap))
        return pd.DataFrame(rows).set_index("error")

    def _groups(self, d, run, pr) -> pd.DataFrame:
        gt = d["gt"]
        cols = ["group", "n", "recall50", "mean_oks", "pck", "gap", "p_value", "q_value", "worse"]
        if gt["group"] is None:
            return pd.DataFrame(columns=cols).set_index("group")
        x = np.zeros(len(gt["img"]))
        m = run.gt_match50 >= 0
        x[m] = run.pair_oks[run.gt_match50[m]]
        codes, levels = pd.factorize(pd.Series(gt["group"]).astype(object).fillna("<NA>"))
        n_lv = len(levels)
        cnt = np.bincount(codes, minlength=n_lv).astype(float)
        tot, n_all = x.sum(), len(x)

        def gaps(c):
            s = np.bincount(c, weights=x, minlength=n_lv)
            with np.errstate(invalid="ignore", divide="ignore"):
                return s / cnt - (tot - s) / (n_all - cnt)

        obs = gaps(codes)
        rng = np.random.default_rng(self.random_state)
        exceed = np.zeros(n_lv)
        for _ in range(self.n_perm):
            exceed += np.abs(gaps(rng.permutation(codes))) >= np.abs(obs) - 1e-12
        pv = (1 + exceed) / (1 + self.n_perm)
        pv = np.where((cnt > 0) & (cnt < n_all), pv, np.nan)
        q = _bh(pv)
        # pck per group (matched objects' labelled keypoints)
        gcode_pair = codes[pr["gi"]]
        rows = []
        for i, lv in enumerate(levels):
            mm = gcode_pair == i
            nl = pr["lab"][mm].sum()
            rows.append(
                dict(
                    group=lv,
                    n=int(cnt[i]),
                    recall50=float(m[codes == i].mean()),
                    mean_oks=float(x[codes == i].mean()),
                    pck=float(pr["correct"][mm].sum() / nl) if nl else np.nan,
                    gap=float(obs[i]),
                    p_value=float(pv[i]),
                    q_value=float(q[i]),
                    worse=bool(q[i] < 0.05 and obs[i] < 0 and cnt[i] >= self.min_n),
                )
            )
        return pd.DataFrame(rows, columns=cols).set_index("group").sort_values("gap")

    # -------------------------------------------------------------------- fit
    def fit(self, gt, pred, candidate=None) -> KeypointReport:
        """Evaluate ``pred`` (and optionally a ``candidate``) against ``gt``."""
        d = self._prepare(gt, pred, candidate)
        p = d["preds"][0]
        n_img = len(d["images"])
        run = self._run(d, p)
        metrics = self._aps(run, d, p)
        rng = np.random.default_rng(self.random_state)
        W = None
        if self.n_boot > 0:
            W = np.stack(
                [
                    np.bincount(rng.integers(0, n_img, n_img), minlength=n_img)
                    for _ in range(self.n_boot)
                ]
            ).astype(float)
        pr = self._pairs(d, p, run)
        n_lab = pr["lab"].sum()
        metrics["pck"] = float(pr["correct"].sum() / n_lab) if n_lab else float("nan")
        metrics["mean_ks"] = float(np.nanmean(pr["ks"])) if n_lab else float("nan")
        metrics["recall50"] = float((run.gt_match50 >= 0).mean())
        boot = []
        if W is not None:
            S, N, _ = self._kp_boot_sums(pr, n_img)
            Sb, Nb = (W @ S).sum(1), (W @ N).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                pck_b = Sb / Nb
            boot = [self._aps(run, d, p, w) for w in W]
        for key in ("ap", "ap50", "ap75", "ar"):
            metrics[f"{key}_lo"], metrics[f"{key}_hi"] = (
                _quantiles([b[key] for b in boot], self.ci) if boot else (np.nan, np.nan)
            )
        metrics["pck_lo"], metrics["pck_hi"] = (
            _quantiles(pck_b, self.ci) if W is not None else (np.nan, np.nan)
        )
        per_kp = self._per_keypoint(d, pr, W)
        errors = self._errors(d, p, run, pr, metrics["ap"])
        flips = self._flip_table(d, pr)
        groups = self._groups(d, run, pr)
        comparison = {}
        if candidate is not None:
            comparison = self._compare(d, p, run, boot, pr, W)
        worst = self._worst(d, run)
        diag = dict(
            n_images=n_img,
            n_gt=len(d["gt"]["img"]),
            n_pred=len(p["score"]),
            n_gt_unlabelled_dropped=d["n_unlabelled"],
            n_pred_dropped_max_dets=d["n_dropped"][0],
            sigma_defaulted=d["defaulted"],
            area_source=d["area_source"],
            area_ranges={k: list(v) for k, v in self.area_ranges.items()},
            pck_alpha=self.pck_alpha,
            pck_norm=self.norm_col or "sqrt(area)",
            oks_thresholds=list(self.oks_thresholds),
            n_boot=self.n_boot,
            n_labelled_matched=int(n_lab),
        )
        findings = self._findings(metrics, per_kp, errors, flips, groups, comparison, diag, p)
        return KeypointReport(
            keypoints=list(d["names"]),
            metrics=metrics,
            per_keypoint=per_kp,
            errors=errors,
            flip_pairs=flips,
            groups=groups,
            comparison=comparison,
            worst_objects=worst,
            findings=findings,
            diagnostics=diag,
        )

    def _worst(self, d, run) -> pd.DataFrame:
        gt = d["gt"]
        x = np.zeros(len(gt["img"]))
        m = run.gt_match50 >= 0
        x[m] = run.pair_oks[run.gt_match50[m]]
        order = np.argsort(x, kind="mergesort")[: self.n_worst]
        return pd.DataFrame(
            dict(
                image_id=[gt["ids"][i][0] for i in order],
                object_id=[gt["ids"][i][1] for i in order],
                oks=x[order],
                matched=m[order],
                n_labelled=(gt["vis"][order] > 0).sum(axis=1),
                area=gt["area"][order],
            )
        )

    def _compare(self, d, p, run, boot, pr, W) -> dict:
        c = d["preds"][1]
        crun = self._run(d, c)
        cm = self._aps(crun, d, c)
        base = self._aps(run, d, p)
        cpr = self._pairs(d, c, crun)
        out = dict(
            ap_base=base["ap"],
            ap_candidate=cm["ap"],
            ap_diff=cm["ap"] - base["ap"],
            ap50_diff=cm["ap50"] - base["ap50"],
        )
        n_img = len(d["images"])
        if W is not None:
            cb = [self._aps(crun, d, c, w) for w in W]
            diff = np.array([a["ap"] - b["ap"] for a, b in zip(cb, boot)])
            diff50 = np.array([a["ap50"] - b["ap50"] for a, b in zip(cb, boot)])
            out["ap_diff_lo"], out["ap_diff_hi"] = _quantiles(diff, self.ci)
            out["ap50_diff_lo"], out["ap50_diff_hi"] = _quantiles(diff50, self.ci)
            f = diff[np.isfinite(diff)]
            out["ap_p"] = (
                float(min(1.0, 2 * min((f <= 0).mean(), (f >= 0).mean()))) if len(f) else np.nan
            )
            S0, N0, _ = self._kp_boot_sums(pr, n_img)
            S1, N1, _ = self._kp_boot_sums(cpr, n_img)
            with np.errstate(invalid="ignore", divide="ignore"):
                dk = (W @ S1) / (W @ N1) - (W @ S0) / (W @ N0)
                p0 = S0.sum(0) / N0.sum(0)
                p1 = S1.sum(0) / N1.sum(0)
            rows = []
            for j, name in enumerate(d["names"]):
                lo, hi = _quantiles(dk[:, j], self.ci)
                rows.append(
                    dict(
                        keypoint=name,
                        pck_base=p0[j],
                        pck_candidate=p1[j],
                        diff=p1[j] - p0[j],
                        lo=lo,
                        hi=hi,
                    )
                )
            out["per_keypoint"] = pd.DataFrame(rows).set_index("keypoint")
        else:
            out.update(ap_diff_lo=np.nan, ap_diff_hi=np.nan, ap_p=np.nan)
        lo, hi = out["ap_diff_lo"], out["ap_diff_hi"]
        if np.isfinite(lo) and lo > 0:
            out["verdict"] = "candidate_better"
        elif np.isfinite(hi) and hi < 0:
            out["verdict"] = "candidate_worse"
        else:
            out["verdict"] = "inconclusive"
        return out

    def _findings(self, metrics, per_kp, errors, flips, groups, comparison, diag, p) -> list[str]:
        out = []
        if diag["sigma_defaulted"]:
            out.append(
                f"WARN: keypoints {diag['sigma_defaulted'][:5]} use default_sigma -- "
                "OKS (and AP) depend on it; calibrate sigmas from repeated annotations"
            )
        if diag["area_source"] == "keypoint_box":
            out.append(
                "INFO: no area column -- object scale is the box around the labelled keypoints "
                "(smaller than a segment area, so OKS is stricter than COCO's)"
            )
        if diag["n_gt_unlabelled_dropped"]:
            out.append(
                f"INFO: {diag['n_gt_unlabelled_dropped']} ground-truth objects "
                "with no labelled keypoint were dropped"
            )
        if diag["n_pred_dropped_max_dets"]:
            out.append(
                f"INFO: {diag['n_pred_dropped_max_dets']} predictions beyond "
                f"the top {self.max_dets} per image were dropped"
            )
        if len(p["score"]) > 1 and np.ptp(p["score"]) == 0:
            out.append("WARN: every prediction has the same score -- AP depends on input order")
        kp_err = errors[errors["level"] == "keypoint"]
        if len(errors):
            top = errors["dap"].idxmax()
            if errors.loc[top, "dap"] > 0.01:
                hint = {
                    "jitter": "localisation precision (heatmap resolution / sub-pixel refinement)",
                    "inversion": "left/right disambiguation (flip labels, symmetric parts)",
                    "swap": "assigning joints to the right person in crowds (grouping)",
                    "miss": "keypoints that land nowhere near any joint",
                    "score": "instance scoring (scores do not rank by pose quality)",
                    "bkg": "false person detections",
                    "fn": "recall (people never detected)",
                }[top]
                out.append(
                    f"INFO: largest fixable AP loss is '{top}' "
                    f"({errors.loc[top, 'dap'] * 100:+.1f} "
                    f"points): work on {hint}"
                )
        if len(kp_err) and kp_err.loc["inversion", "share"] > 0.05:
            out.append(
                f"WARN: {kp_err.loc['inversion', 'share']:.1%} of labelled "
                "keypoints are left/right inversions"
            )
        if np.isfinite(metrics.get("pck_lo", np.nan)):
            weak = per_kp[(per_kp["n"] >= self.min_n) & (per_kp["pck_hi"] < metrics["pck_lo"])]
            for name, r in weak.sort_values("pck").head(3).iterrows():
                out.append(
                    f"WARN: keypoint {name} is significantly below the rest: PCK {r['pck']:.3f} "
                    f"[{r['pck_lo']:.3f}, {r['pck_hi']:.3f}] vs {metrics['pck']:.3f} overall"
                )
        for _, r in flips.iterrows():
            if r["n"] >= self.min_n and r["flip_lo"] > 0.02:
                out.append(
                    f"WARN: {r['left']}/{r['right']} are mirrored on {r['flip_rate']:.1%} "
                    f"[{r['flip_lo']:.1%}, {r['flip_hi']:.1%}] of matched people"
                )
        nv = per_kp["n_visible"].sum()
        no = per_kp["n_occluded"].sum()
        if nv >= self.min_n and no >= self.min_n:
            pv = (per_kp["pck_visible"] * per_kp["n_visible"]).sum() / nv
            po = (per_kp["pck_occluded"].fillna(0) * per_kp["n_occluded"]).sum() / no
            if pv - po > 0.15:
                out.append(
                    f"INFO: occluded keypoints are much harder: PCK {po:.3f} "
                    f"(occluded) vs {pv:.3f} (visible)"
                )
        for name, r in groups.iterrows():
            if r["worse"]:
                out.append(
                    f"WARN: group {name} is significantly worse: mean OKS {r['mean_oks']:.3f} "
                    f"(gap {r['gap']:+.3f}, q={r['q_value']:.3g}, n={int(r['n'])})"
                )
        a50, a75 = metrics["ap50"], metrics["ap75"]
        if np.isfinite(a50) and a50 > 0.2 and np.isfinite(a75) and a75 / a50 < 0.5:
            out.append(
                f"WARN: AP75 is {a75 / a50:.0%} of AP50 -- people are found "
                "but joints are imprecise"
            )
        if comparison:
            v = comparison["verdict"]
            sev = {"candidate_worse": "ERROR", "candidate_better": "INFO", "inconclusive": "INFO"}[
                v
            ]
            out.append(
                f"{sev}: candidate AP {comparison['ap_candidate']:.3f} "
                f"vs base {comparison['ap_base']:.3f} "
                f"(diff {comparison['ap_diff']:+.3f} [{comparison['ap_diff_lo']:+.3f}, "
                f"{comparison['ap_diff_hi']:+.3f}]) -> {v}"
            )
        return out
