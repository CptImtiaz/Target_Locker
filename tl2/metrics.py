"""Evaluation metrics.

Standard OPE (Wu et al. 2015 / LaSOT toolkit conventions as in pytracking):
    success curve over 21 IoU thresholds (overlap > t), AUC = mean of the curve;
    precision at 20 px; normalised precision at 0.2.
Long-term (Lukezic et al. 2021): tracking precision / recall / F over a grid of
    presence-confidence thresholds, per-sequence curves averaged.
Re-acquisition (this work): reappearance events from the absence labels,
    success within W seconds, delay in frames, long-absence subset; wrong
    re-acquisitions; confident wrong-object runs; absent-frame false positives.
Selective decision quality: ECE, Brier, AUROC and AURC of the top candidate's
    score in every search round, labelled by IoU with the ground truth.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

SUCCESS_T = np.linspace(0, 1, 21)
PRECISION_T = np.arange(0, 51)
NORM_PRECISION_T = np.linspace(0, 0.5, 51)
CONF_T = np.linspace(0, 1, 101)


@dataclass
class EvalParams:
    ope_frames: str = "valid"          # 'valid' (GT box present, toolkit convention) | 'visible'
    reacq_window_s: float = 5.0        # re-acquisition must happen within W seconds
    min_absence: int = 10              # frames; shorter gaps are not re-acquisition events
    long_absence: int = 100            # frames; 'long occlusion' subset
    iou_correct: float = 0.5
    iou_wrong: float = 0.1
    drift_min_run: int = 10
    drift_conf: float = 0.5
    stable_run: int = 5                # frames in a row on another object = a wrong re-acquisition
    failure_run: int = 10              # frames in a row without the visible target = a failure


# ----------------------------------------------------------------- geometry
def iou_xywh(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise IoU; rows with NaN or non-positive size give 0."""
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = iw * ih
    union = a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(union > 0, inter / union, 0.0)
    bad = ~np.isfinite(a).all(1) | ~np.isfinite(b).all(1) | (a[:, 2] <= 0) | (a[:, 3] <= 0) | (b[:, 2] <= 0) | (b[:, 3] <= 0)
    iou[bad] = 0.0
    return np.nan_to_num(iou)


def center_errors(pred, gt):
    pc = pred[:, :2] + pred[:, 2:] / 2
    gc = gt[:, :2] + gt[:, 2:] / 2
    err = np.linalg.norm(pc - gc, axis=1)
    norm = np.linalg.norm((pc - gc) / np.maximum(gt[:, 2:], 1e-6), axis=1)
    missing = ~np.isfinite(pred).all(1) | (pred[:, 2] <= 0) | (pred[:, 3] <= 0)
    err[missing] = np.inf
    norm[missing] = np.inf
    return err, norm


def _runs(mask: np.ndarray):
    """[(start, end_exclusive)] of consecutive True values."""
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i)); start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


# ------------------------------------------------------------ per sequence
def evaluate_sequence(gt, absent, pred, conf=None, state=None, searches=None, fps=30.0,
                      params: EvalParams | None = None) -> dict:
    p = params or EvalParams()
    n = min(len(gt), len(pred))
    gt, pred, absent = gt[:n].astype(float), pred[:n].astype(float), absent[:n].astype(bool)
    conf = np.ones(n) * np.isfinite(pred).all(1) if conf is None else np.asarray(conf, float)[:n]
    present = np.isfinite(pred).all(1) & (pred[:, 2] > 0) & (pred[:, 3] > 0)
    valid = (gt[:, 2] > 0) & (gt[:, 3] > 0)
    visible = valid & ~absent
    iou = iou_xywh(pred, gt)
    iou[~valid] = 0.0
    err, nerr = center_errors(pred, gt)
    frames = valid if p.ope_frames == "valid" else visible
    frames = frames.copy()
    frames[0] = False                                   # initialisation frame is not scored
    ov = np.where(present, iou, -1.0)[frames]
    success = np.array([(ov > t).mean() for t in SUCCESS_T]) if frames.any() else np.zeros(len(SUCCESS_T))
    precision = np.array([(err[frames] <= t).mean() for t in PRECISION_T]) if frames.any() else np.zeros(len(PRECISION_T))
    nprecision = np.array([(nerr[frames] <= t).mean() for t in NORM_PRECISION_T]) if frames.any() else np.zeros(len(NORM_PRECISION_T))
    res = {"frames": n, "auc": float(success.mean()), "precision": float(precision[20]),
           "norm_precision": float(nprecision[20]), "success_curve": success,
           "precision_curve": precision, "norm_precision_curve": nprecision}

    # long-term precision / recall over the confidence grid
    iou_lt = np.where(visible, iou, 0.0)
    pr, re = np.full(len(CONF_T), np.nan), np.zeros(len(CONF_T))
    ng = max(1, int(visible[1:].sum()))
    for k, t in enumerate(CONF_T):
        sel = present & (conf >= t)
        sel[0] = False
        if sel.any():
            pr[k] = iou_lt[sel].mean()
        re[k] = (iou_lt * (sel & visible)).sum() / ng
    res["lt_pr_curve"], res["lt_re_curve"] = pr, re

    # coverage and absence handling
    vis_eval = visible.copy(); vis_eval[0] = False
    res["mean_iou_visible"] = float(iou[vis_eval].mean()) if vis_eval.any() else float("nan")
    res["coverage"] = float((iou[vis_eval] >= p.iou_correct).mean()) if vis_eval.any() else float("nan")
    abs_eval = absent.copy()
    abs_eval[0] = False
    res["absent_frames"] = int(abs_eval.sum())
    res["absent_fp_rate"] = float((present & abs_eval).sum() / abs_eval.sum()) if abs_eval.any() else float("nan")

    # re-acquisition events from the absence labels
    window = int(round(p.reacq_window_s * fps))
    events, long_events = [], []
    for s, e in _runs(absent):
        if e - s < p.min_absence or e >= n or s == 0:
            continue
        leaves = np.flatnonzero(absent[e:])                # found only counts before the target disappears again
        stay = e + int(leaves[0]) if len(leaves) else n
        hits = np.nonzero(iou[e:min(stay, e + window + 1)] >= p.iou_correct)[0]
        rec = {"start": s, "reappear": e, "length": e - s, "stay": stay,
               "success": bool(len(hits)), "delay": int(hits[0]) if len(hits) else None}
        events.append(rec)
        if e - s >= p.long_absence:
            long_events.append(rec)
    res["reacq_events"] = events
    res["n_reacq_events"] = len(events)
    res["reacq_success"] = float(np.mean([ev["success"] for ev in events])) if events else float("nan")
    delays = [ev["delay"] for ev in events if ev["success"]]
    res["reacq_delay"] = float(np.median(delays)) if delays else float("nan")
    res["n_long_events"] = len(long_events)
    res["long_reacq_success"] = float(np.mean([ev["success"] for ev in long_events])) if long_events else float("nan")

    # The next numbers use only the reported boxes, so they mean the same for every method.
    # Delay: a failed event counts as the whole window; a median over successes alone would reward a tracker that
    # finds only the easy ones. Wrong: after the target is back, the tracker stays on another object first.
    off = present & (~visible | (iou < p.iou_wrong))
    for ev in events:
        end = ev["reappear"] + ev["delay"] if ev["success"] else min(ev["stay"], ev["reappear"] + window + 1)
        ev["delay_s"] = ev["delay"] / fps if ev["success"] else p.reacq_window_s
        ev["wrong"] = any(b - a >= p.stable_run for a, b in _runs(off[ev["reappear"]:end] & visible[ev["reappear"]:end]))
    res["reacq_delay_s"] = float(np.mean([ev["delay_s"] for ev in events])) if events else float("nan")
    for sec in (1, 2):
        res[f"reacq_success_{sec}s"] = (float(np.mean([ev["success"] and ev["delay_s"] <= sec for ev in events])) if events else float("nan"))
    res["wrong_reacq_events"] = float(np.mean([ev["wrong"] for ev in events])) if events else float("nan")
    # Failures while the target is visible (VisDrone-SOT and UAVDT-SOT have no absence labels)
    miss = visible & (~present | (iou < p.iou_wrong))
    miss[0] = False
    fails = []
    for a, b in _runs(miss):
        if b - a >= p.failure_run:
            hits = np.nonzero(iou[b:min(n, a + window + 1)] >= p.iou_correct)[0] if b <= a + window else []
            fails.append({"start": a, "length": b - a, "recovered": bool(len(hits)),
                          "delay_s": (b - a + int(hits[0])) / fps if len(hits) else p.reacq_window_s})
    res["failure_events"] = fails
    res["lost_frames"] = float(miss[vis_eval].mean()) if vis_eval.any() else float("nan")
    res["wrong_object_frames"] = float((off & vis_eval).sum() / max(1, vis_eval.sum())) if vis_eval.any() else float("nan")

    # tracker re-acquisitions (state 'R') and losses
    if state:
        st = np.array(list(state[:n]))
        r_idx = np.nonzero(st == "R")[0]
        wrong = sum(1 for i in r_idx if (not visible[i]) or iou[i] < p.iou_wrong)
        right = sum(1 for i in r_idx if visible[i] and iou[i] >= p.iou_correct)
        res.update(n_reacquisitions=int(len(r_idx)), wrong_reacquisitions=int(wrong),
                   correct_reacquisitions=int(right),
                   wrong_reacq_rate=float(wrong / len(r_idx)) if len(r_idx) else float("nan"),
                   n_loss_events=int(sum(1 for i in range(1, n) if st[i] == "S" and st[i - 1] != "S")),
                   searching_fraction=float((st == "S").mean()))
    # confident wrong-object runs (identity-switch proxy without distractor labels)
    wrong_out = present & (conf >= p.drift_conf) & ((~visible) | (iou < p.iou_wrong))
    wrong_out[0] = False
    runs = [r for r in _runs(wrong_out) if r[1] - r[0] >= p.drift_min_run]
    res["confident_wrong_runs"] = len(runs)
    res["confident_wrong_runs_per_1k"] = 1000.0 * len(runs) / max(1, n)
    res["confident_wrong_frames"] = float(wrong_out.mean())

    # labelled search rounds for calibration / selective prediction
    items = []
    for s in searches or []:
        if not s.get("candidates"):
            continue
        f = int(s["frame"])
        if f >= n:
            continue
        top = s["candidates"][0]
        b = np.array(top["bbox"], float)
        box = np.array([[b[0], b[1], b[2] - b[0], b[3] - b[1]]])
        ok = bool(visible[f] and iou_xywh(box, gt[f:f + 1])[0] >= p.iou_correct)
        items.append((float(top["rank"]), int(ok), bool(s.get("accepted"))))
    res["search_items"] = items
    return res


# ----------------------------------------------------------- calibration
def ece(probs, labels, bins=10):
    probs, labels = np.asarray(probs, float), np.asarray(labels, float)
    if len(probs) == 0:
        return float("nan")
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(np.clip(probs, 0, 1), edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(labels[m].mean() - np.clip(probs, 0, 1)[m].mean())
    return float(total)


def reliability_curve(probs, labels, bins=10):
    probs, labels = np.clip(np.asarray(probs, float), 0, 1), np.asarray(labels, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(probs, edges[1:-1]), 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        out.append((float(edges[b] + edges[b + 1]) / 2, float(probs[m].mean()) if m.any() else np.nan,
                    float(labels[m].mean()) if m.any() else np.nan, int(m.sum())))
    return out


def auroc(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    from scipy.stats import rankdata
    ranks = rankdata(np.concatenate([pos, neg]))
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def risk_coverage(scores, labels):
    """Selective-prediction curve: accept the k highest-scored rounds; risk = error rate."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    if len(scores) == 0:
        return np.array([]), np.array([]), float("nan")
    order = np.argsort(-scores, kind="stable")
    errors = 1 - labels[order]
    k = np.arange(1, len(scores) + 1)
    coverage = k / len(scores)
    risk = np.cumsum(errors) / k
    return coverage, risk, float(np.mean(risk))


def roc_curve(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    order = np.argsort(-scores, kind="stable")
    s, l = scores[order], labels[order]
    tp = np.cumsum(l); fp = np.cumsum(1 - l)
    P, N = max(1, l.sum()), max(1, (1 - l).sum())
    keep = np.r_[np.diff(s) != 0, True]
    return np.r_[0, fp[keep] / N], np.r_[0, tp[keep] / P], np.r_[np.inf, s[keep]]


# --------------------------------------------------------------- dataset
def aggregate(per_seq: dict[str, dict]) -> dict:
    """Mean over sequences (each sequence weighs the same, as in the LaSOT toolkit)."""
    names = list(per_seq)
    if not names:
        return {}
    stack = lambda k: np.stack([per_seq[s][k] for s in names])  # noqa: E731
    out = {"n_sequences": len(names)}
    out["success_curve"] = stack("success_curve").mean(0)
    out["precision_curve"] = stack("precision_curve").mean(0)
    out["norm_precision_curve"] = stack("norm_precision_curve").mean(0)
    out["auc"] = float(out["success_curve"].mean())
    out["precision"] = float(out["precision_curve"][20])
    out["norm_precision"] = float(out["norm_precision_curve"][20])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN columns stay NaN
        pr = np.nanmean(stack("lt_pr_curve"), 0)
    re = stack("lt_re_curve").mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(pr + re > 0, 2 * pr * re / (pr + re), 0.0)
    f = np.nan_to_num(f)
    k = int(np.argmax(f))
    out.update(lt_pr_curve=pr, lt_re_curve=re, lt_f=float(f[k]), lt_pr=float(np.nan_to_num(pr[k])),
               lt_re=float(re[k]), lt_threshold=float(CONF_T[k]))
    for key in ("coverage", "mean_iou_visible", "absent_fp_rate", "reacq_delay", "confident_wrong_runs_per_1k",
                "confident_wrong_frames", "wrong_reacq_rate", "searching_fraction", "lost_frames", "wrong_object_frames"):
        vals = [per_seq[s].get(key, np.nan) for s in names]
        out[key] = float(np.nanmean(vals)) if np.isfinite(np.asarray(vals, float)).any() else float("nan")
    ev = [e for s in names for e in per_seq[s]["reacq_events"]]
    out["n_reacq_events"] = len(ev)
    out["reacq_success"] = float(np.mean([e["success"] for e in ev])) if ev else float("nan")   # pooled over events
    d = [e["delay"] for e in ev if e["success"]]
    out["reacq_delay_pooled"] = float(np.median(d)) if d else float("nan")
    out["reacq_delay_s"] = float(np.mean([e["delay_s"] for e in ev])) if ev else float("nan")
    for sec in (1, 2):
        out[f"reacq_success_{sec}s"] = float(np.mean([e["success"] and e["delay_s"] <= sec for e in ev])) if ev else float("nan")
    out["wrong_reacq_events"] = float(np.mean([e["wrong"] for e in ev])) if ev else float("nan")
    fails = [e for s in names for e in per_seq[s]["failure_events"]]
    out["n_failures"] = len(fails)
    out["failures_per_1k"] = 1000.0 * len(fails) / max(1, sum(per_seq[s]["frames"] for s in names))
    out["failure_recovery"] = float(np.mean([e["recovered"] for e in fails])) if fails else float("nan")
    out["failure_delay_s"] = float(np.mean([e["delay_s"] for e in fails])) if fails else float("nan")
    lev = [e for e in ev if e["length"] >= EvalParams().long_absence]
    out["n_long_events"] = len(lev)
    out["long_reacq_success"] = float(np.mean([e["success"] for e in lev])) if lev else float("nan")
    for key in ("n_reacquisitions", "wrong_reacquisitions", "correct_reacquisitions", "n_loss_events"):
        out[key] = int(sum(per_seq[s].get(key, 0) for s in names))
    out["wrong_reacq_rate_pooled"] = (out["wrong_reacquisitions"] / out["n_reacquisitions"]
                                      if out["n_reacquisitions"] else float("nan"))
    items = [it for s in names for it in per_seq[s]["search_items"]]
    if items:
        sc, lab, acc = (np.array(x) for x in zip(*items))
        cov, risk, aurc = risk_coverage(sc, lab)
        out.update(n_search_rounds=len(items), search_auroc=auroc(sc, lab), aurc=aurc,
                   ece=ece(sc, lab), brier=float(np.mean((np.clip(sc, 0, 1) - lab) ** 2)),
                   accepted_rounds=int(acc.sum()),
                   selective_risk=float(1 - lab[acc].mean()) if acc.any() else float("nan"),
                   selective_coverage=float(acc.mean()))
    return out


SCALAR_METRICS = {
    # key: (label, higher_is_better, percent)
    "auc": ("AUC", True, True), "precision": ("P", True, True), "norm_precision": ("P_norm", True, True),
    "lt_f": ("F-score", True, True), "lt_pr": ("Pr", True, True), "lt_re": ("Re", True, True),
    "coverage": ("Coverage", True, True), "reacq_success": ("RSR", True, True),
    "long_reacq_success": ("RSR-long", True, True), "reacq_delay_pooled": ("Delay (fr)", False, False),
    "wrong_reacq_rate_pooled": ("WRR", False, True), "confident_wrong_runs_per_1k": ("CWR/1k", False, False),
    "absent_fp_rate": ("Abs-FP", False, True), "aurc": ("AURC", False, False), "ece": ("ECE", False, False),
    "fps": ("FPS", True, False),
}
