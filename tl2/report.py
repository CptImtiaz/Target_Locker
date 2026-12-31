"""All evaluation numbers: overall, re-acquisition, lookalikes, long-term, small targets, cost, statistics."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, metrics, stats

NAMES = {"dam4sam": "DAM4SAM-T (base)", "search": "+ search", "search_check": "+ search + check", "full": "Trained parts", "camera": "+ camera motion",
         "stack": "+ stacked pictures", "crop": "+ enlarged crop (all)",
         "v2_memory": "V2: clean lookalike memory", "v2_search": "V2: + memory search", "v2": "V2: + second look (all)"}
SIZES = {"under 16 px": (0, 16), "16-32 px": (16, 32), "over 32 px": (32, 1e9)}
HIGHER = {"AUC": True, "F-score": True, "Delay (s)": False, "Wrong object frames per 1000": False}
CACHE = {}


def switches(s, boxes, hold=5):
    """Times the tracker leaves the target for a labelled lookalike: it was on the target, and then stays on another
    object (IoU >= 0.5 with it and < 0.1 with the target) for ``hold`` frames. None without labels of the others."""
    if getattr(s, "others", None) is None:
        return None
    on, on_other = np.zeros(len(boxes), bool), np.zeros(len(boxes), bool)
    for t in range(1, len(boxes)):
        if not np.isfinite(boxes[t]).all():
            continue
        good = metrics.iou_xywh(boxes[t:t + 1], s.gt[t:t + 1])[0]
        o = s.others[s.others[:, 0] == t][:, 2:6]
        on[t] = good >= 0.5
        on_other[t] = s.gt[t, 2] > 0 and good < 0.1 and len(o) > 0 and metrics.iou_xywh(np.repeat(boxes[t:t + 1], len(o), 0), o).max() >= 0.5
    on[0] = True
    n, armed, run = 0, True, 0
    for t in range(len(boxes)):
        run = run + 1 if on_other[t] else 0
        if on[t]:
            armed = True
        if run >= hold and armed:
            n, armed = n + 1, False
    return n


def one(work, c, method, load):
    key = (str(work), method, c["dataset"], c["video"])
    if key in CACHE:
        return CACHE[key]
    p = Path(work) / "runs" / method / c["dataset"] / f"{c['video']}.npz"
    if not p.with_suffix(".json").exists():
        return None
    s, r, meta = load(c, work), np.load(p), json.loads(p.with_suffix(".json").read_text())
    n = len(r["boxes"]); gt, absent = s.gt[:n], s.absent[:n]
    e = metrics.evaluate_sequence(gt, absent, r["boxes"], r["conf"], None, None, s.fps)
    iou = metrics.iou_xywh(r["boxes"], gt)
    visible = (gt[:, 2] > 0) & (gt[:, 3] > 0) & ~absent; visible[0] = False
    labelled = visible | absent; labelled[0] = False
    e["iou"], e["size"], e["visible"] = iou, np.sqrt(np.clip(gt[:, 2] * gt[:, 3], 0, None)), visible
    e["there"], e["there_true"] = np.clip(r["there"], 0, 1)[labelled], visible[labelled]
    e["switches"], e["meta"], e["attributes"] = switches(s, r["boxes"]), meta, data.derive_attributes(s)
    has = np.isfinite(r["boxes"]).all(1)
    if len(r["log"]) == n - 1:                         # identity: similarity of the tracked box, right or wrong object
        own = np.r_[1.0, r["log"][:, 1]]
        use = has & visible & ((iou >= 0.5) | (iou < 0.1))
        e["id"], e["id_true"] = own[use], iou[use] >= 0.5
    CACHE[key] = e
    return e


def auc_of(iou):
    return float(np.mean([(iou > t).mean() for t in metrics.SUCCESS_T])) if len(iou) else np.nan


def row(evals):
    a = metrics.aggregate(evals); E = list(evals.values())
    join = lambda k: np.concatenate([e[k] for e in E if k in e]) if any(k in e for e in E) else np.zeros(0)
    ev = [x for e in E for x in e["reacq_events"]]
    delay = [x["delay"] if x["success"] else np.inf for x in ev]
    marked = [e for e in E if e["switches"] is not None]
    vis, iou, size = join("visible"), join("iou"), join("size")
    p, y = join("there"), join("there_true").astype(float)
    pooled = lambda k: float(np.mean([e["meta"][k] for e in E])) if all(e["meta"].get(k) is not None for e in E) else np.nan
    flops = [e["meta"]["gflops"] for e in E if e["meta"].get("gflops")]
    out = {
        ("1 Overall", "AUC"): 100 * a["auc"], ("1 Overall", "Precision @20 px"): 100 * a["precision"], ("1 Overall", "Normalised precision"): 100 * a["norm_precision"],
        ("2 Re-acquiring", "Returns"): len(ev), ("2 Re-acquiring", "RSR %"): 100 * a["reacq_success"], ("2 Re-acquiring", "Median frames to re-acquire*"): float(np.median(delay)) if ev else np.nan,
        ("2 Re-acquiring", "Delay (s), mean"): a["reacq_delay_s"], ("2 Re-acquiring", "Found within 2 s %"): 100 * a["reacq_success_2s"],
        ("2 Re-acquiring", "False re-acquisitions %"): 100 * a["wrong_reacq_events"],
        ("2 Re-acquiring", "Long absences (100+ frames)"): a["n_long_events"], ("2 Re-acquiring", "Long-absence RSR %"): 100 * a["long_reacq_success"],
        ("3 Lookalikes", "Switches to lookalikes (UAVDT)"): sum(e["switches"] for e in marked) if marked else np.nan,
        ("3 Lookalikes", "Wrong object frames per 1000"): 1000 * a["wrong_object_frames"],
        ("3 Lookalikes", "Identity AUROC while tracking"): metrics.auroc(join("id"), join("id_true").astype(int)) if len(join("id")) else np.nan,
        ("4 Long-term", "Precision"): 100 * a["lt_pr"], ("4 Long-term", "Recall"): 100 * a["lt_re"], ("4 Long-term", "F-score"): 100 * a["lt_f"],
        ("4 Long-term", "Box while target is gone %"): 100 * a["absent_fp_rate"], ("4 Long-term", "Presence ECE"): metrics.ece(p, y), ("4 Long-term", "Presence Brier"): float(np.mean((p - y) ** 2)) if len(p) else np.nan,
        **{("5 Size", f"AUC {k}"): 100 * auc_of(iou[vis & (size >= lo) & (size < hi)]) for k, (lo, hi) in SIZES.items()},
        ("6 Cost", "FPS"): pooled("fps"), ("6 Cost", "GPU memory (GB)"): max(e["meta"].get("gpu_gb", 0) for e in E),
        ("6 Cost", "Parameters (M)"): pooled("params_m"), ("6 Cost", "GFLOPs per frame"): float(np.mean(flops)) if flops else np.nan}
    return out


def collect(work, clips, methods, load):
    r = {m: {(c["dataset"], c["video"]): one(work, c, m, load) for c in clips} for m in methods}
    keys = [k for k in next(iter(r.values())) if all(x[k] is not None for x in r.values())]
    return {m: {k: r[m][k] for k in keys} for m in methods}


def table(res):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return pd.DataFrame({NAMES.get(m, m): row(e) for m, e in res.items()})


def attributes(res):
    """AUC on the videos with each attribute (computed from the labels, see data.derive_attributes)."""
    first = next(iter(res.values())); out = {}
    for a in ("FOC", "OV", "SV", "ARC", "FM", "LR", "LONG_ABS"):
        k = [k for k, e in first.items() if e["attributes"].get(a)]
        if k:
            out[f"{a} ({len(k)} videos)"] = {NAMES.get(m, m): 100 * float(np.mean([e[x]["auc"] for x in k])) for m, e in res.items()}
    return pd.DataFrame(out).T


def per_video(e, name):
    if name == "AUC": return 100 * e["auc"]
    if name == "F-score":
        with np.errstate(all="ignore"):
            f = 2 * e["lt_pr_curve"] * e["lt_re_curve"] / (e["lt_pr_curve"] + e["lt_re_curve"])
        return 100 * float(np.nanmax(f)) if np.isfinite(f).any() else 0.0
    if name == "Delay (s)": return e["reacq_delay_s"]
    return 1000 * e["wrong_object_frames"]


def significance(res, base="dam4sam"):
    """Wilcoxon signed-rank per video against the base, Holm corrected, with effect sizes and bootstrap intervals."""
    rows, p = {}, {}
    for m in res:
        if m == base: continue
        for name, up in HIGHER.items():
            a, b = (np.array([per_video(res[x][k], name) for k in res[base]], float) for x in (m, base))
            t = stats.paired_test(a, b, up)
            if not t["n"]: continue
            p[m, name] = t["p"]
            rows[m, name] = {"Model": NAMES.get(m, m), "Metric": name, "Videos": t["n"], "Base": t["mean_b"], "Model value": t["mean_a"], "Difference": t["mean_diff"],
                             "95% interval": "{:.2f} to {:.2f}".format(*t["ci95_diff"]), "Better/same/worse": f"{t['wins']}/{t['ties']}/{t['losses']}",
                             "Rank-biserial": t["rank_biserial"], "Cohen's d": t["cohens_dz"], "p": t["p"]}
    for name in HIGHER:                                    # one family of tests per metric
        for k, v in stats.holm({k: v for k, v in p.items() if k[1] == name}).items():
            rows[k]["p (Holm)"] = v
    return pd.DataFrame(rows.values())


def friedman(res, name="AUC"):
    s = {NAMES.get(m, m): np.array([per_video(x, name) for x in e.values()], float) for m, e in res.items()}
    return stats.friedman_nemenyi(s, HIGHER[name])


def cd_diagram(f, path, title):
    import matplotlib; import matplotlib.pyplot as plt
    if not f["avg_ranks"] or not np.isfinite(f["cd"]): return None
    r = sorted(f["avg_ranks"].items(), key=lambda x: x[1]); k = len(r)
    fig, ax = plt.subplots(figsize=(8, 1.6 + 0.35 * k)); ax.set_xlim(0.8, k + 0.2); ax.set_ylim(-0.6 * k - 0.6, 1.6); ax.axis("off")
    ax.plot([1, k], [0, 0], "k", lw=1.2)
    for i in range(1, k + 1): ax.plot([i, i], [0, 0.12], "k"); ax.text(i, 0.2, str(i), ha="center")
    for j, (n, v) in enumerate(r):
        y = -0.6 * (j + 1); ax.plot([v, v], [0, y], "0.4", lw=0.8); ax.text(v + 0.03, y, f"{n} ({v:.2f})", va="center", fontsize=9)
    for j, (_, v) in enumerate(r):                         # bars join methods that do not differ significantly
        last = [w for _, w in r if v <= w <= v + f["cd"]][-1]
        if last > v: ax.plot([v, last], [-0.12 - 0.07 * j] * 2, color="#1f5fbf", lw=3)
    ax.plot([1, 1 + f["cd"]], [1.0, 1.0], "k", lw=2); ax.text(1, 1.15, f"critical difference {f['cd']:.2f}")
    ax.set_title(title, fontsize=10); fig.savefig(path, dpi=180, bbox_inches="tight"); return fig
