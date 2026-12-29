"""Publication figures (PDF + PNG, 300 dpi). Colours: validated categorical palette, fixed order."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .metrics import NORM_PRECISION_T, PRECISION_T, SUCCESS_T

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#8a8a8a"
TEXT = "#191919"
STYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1)), (0, (5, 5))]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#b0b0b0", "axes.labelcolor": TEXT,
                         "xtick.color": "#555555", "ytick.color": "#555555", "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False,
                         "lines.linewidth": 2.0, "savefig.dpi": 300, "savefig.bbox": "tight"})
    return plt


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"))
    import matplotlib.pyplot as plt
    plt.close(fig)


def color_map(names):
    """Colour follows the entity (method name), never its rank."""
    return {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(names)}


def ope_curves(agg: dict[str, dict], out_dir, dataset: str, colors=None):
    plt = _plt()
    names = list(agg)
    colors = colors or color_map(names)
    specs = [("success", SUCCESS_T, "success_curve", "Overlap threshold", "Success rate", "auc", "AUC"),
             ("precision", PRECISION_T, "precision_curve", "Location error threshold (px)", "Precision", "precision", "P@20"),
             ("norm_precision", NORM_PRECISION_T, "norm_precision_curve", "Normalised error threshold",
              "Normalised precision", "norm_precision", "P_norm@0.2")]
    for fname, x, key, xl, yl, score_key, score_name in specs:
        fig, ax = plt.subplots(figsize=(3.6, 3.0))
        order = sorted(names, key=lambda n: -agg[n][score_key])
        for i, n in enumerate(order):
            ax.plot(x, agg[n][key], color=colors[n], linestyle=STYLES[names.index(n) % len(STYLES)],
                    label=f"{n} [{100 * agg[n][score_key]:.1f}]")
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_ylim(0, 1); ax.set_xlim(x[0], x[-1])
        ax.set_title(f"{dataset}: {score_name}", fontsize=9, color=TEXT)
        ax.legend(fontsize=7, loc="lower left" if fname == "success" else "lower right")
        _save(fig, Path(out_dir) / f"{dataset}_{fname}")


def lt_pr_re(agg: dict[str, dict], out_dir, dataset: str, colors=None):
    plt = _plt()
    names = list(agg)
    colors = colors or color_map(names)
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    for n in sorted(names, key=lambda n: -agg[n]["lt_f"]):
        pr, re = np.nan_to_num(agg[n]["lt_pr_curve"]), agg[n]["lt_re_curve"]
        ax.plot(re, pr, color=colors[n], linestyle=STYLES[names.index(n) % len(STYLES)],
                label=f"{n} [F={100 * agg[n]['lt_f']:.1f}]")
        ax.plot([agg[n]["lt_re"]], [agg[n]["lt_pr"]], "o", color=colors[n], markersize=5,
                markeredgecolor="white", markeredgewidth=1.5)
    for f in (0.2, 0.4, 0.6, 0.8):              # iso-F contours
        r = np.linspace(f / 2 + 1e-3, 1, 100)
        p = f * r / (2 * r - f)
        ok = (p > 0) & (p <= 1)
        ax.plot(r[ok], p[ok], color="#d0d0d0", linewidth=0.7, zorder=0)
    ax.set_xlabel("Tracking recall"); ax.set_ylabel("Tracking precision")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title(f"{dataset}: long-term Pr-Re", fontsize=9, color=TEXT)
    ax.legend(fontsize=7, loc="lower left")
    _save(fig, Path(out_dir) / f"{dataset}_lt_pr_re")


def attribute_bars(table: dict[str, dict[str, float]], out_dir, dataset, counts=None, colors=None):
    """table: attribute -> {method: AUC}."""
    plt = _plt()
    attrs = list(table)
    names = list(next(iter(table.values())).keys()) if table else []
    colors = colors or color_map(names)
    fig, ax = plt.subplots(figsize=(max(4.5, 0.75 * len(attrs) * max(1, len(names)) / 2), 3.0))
    width = 0.8 / max(1, len(names))
    for j, n in enumerate(names):
        vals = [100 * table[a].get(n, np.nan) for a in attrs]
        ax.bar(np.arange(len(attrs)) + j * width - 0.4 + width / 2, vals, width=width * 0.92,
               color=colors[n], label=n, edgecolor="white", linewidth=0.8)
    labels = [f"{a}\n(n={counts[a]})" if counts else a for a in attrs]
    ax.set_xticks(np.arange(len(attrs))); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("AUC (%)"); ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7, ncol=min(4, len(names)), loc="upper center", bbox_to_anchor=(0.5, 1.18))
    _save(fig, Path(out_dir) / f"{dataset}_attributes")


def reliability(curves: dict[str, list], out_dir, name, colors=None):
    plt = _plt()
    names = list(curves)
    colors = colors or color_map(names)
    fig, ax = plt.subplots(figsize=(3.2, 3.0))
    ax.plot([0, 1], [0, 1], color=GREY, linewidth=1, linestyle="--", label="perfect")
    for n in names:
        pts = [(m, a) for _, m, a, c in curves[n] if c > 0 and np.isfinite(m)]
        if pts:
            x, y = zip(*pts)
            ax.plot(x, y, "o-", color=colors[n], markersize=5, markeredgecolor="white", label=n)
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed accuracy")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(fontsize=7, loc="upper left")
    _save(fig, Path(out_dir) / name)


def risk_coverage_plot(curves: dict[str, tuple], out_dir, name, colors=None):
    plt = _plt()
    names = list(curves)
    colors = colors or color_map(names)
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for n in names:
        cov, risk, aurc = curves[n]
        ax.plot(cov, risk, color=colors[n], linestyle=STYLES[names.index(n) % len(STYLES)],
                label=f"{n} [AURC={aurc:.3f}]")
    ax.set_xlabel("Coverage (fraction of search rounds accepted)"); ax.set_ylabel("Risk (wrong-target rate)")
    ax.set_xlim(0, 1); ax.set_ylim(0, None); ax.legend(fontsize=7, loc="upper left")
    _save(fig, Path(out_dir) / name)


def roc_plot(curves: dict[str, tuple], out_dir, name, colors=None, title=None):
    plt = _plt()
    names = list(curves)
    colors = colors or color_map(names)
    fig, ax = plt.subplots(figsize=(3.2, 3.0))
    ax.plot([0, 1], [0, 1], color=GREY, linewidth=1, linestyle="--")
    for n in names:
        fpr, tpr, auc = curves[n]
        ax.plot(fpr, tpr, color=colors[n], label=f"{n} [AUROC={auc:.3f}]")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(fontsize=7, loc="lower right")
    if title:
        ax.set_title(title, fontsize=9, color=TEXT)
    _save(fig, Path(out_dir) / name)


def score_histograms(groups: dict[str, dict[str, np.ndarray]], out_dir, name):
    """groups: panel title -> {'same instance': scores, 'look-alike': scores, ...}."""
    plt = _plt()
    fig, axes = plt.subplots(1, len(groups), figsize=(3.2 * len(groups), 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (title, series) in zip(axes, groups.items()):
        bins = np.linspace(-0.2, 1.0, 61)
        for j, (lab, s) in enumerate(series.items()):
            ax.hist(s, bins=bins, density=True, histtype="stepfilled", alpha=0.35, color=PALETTE[j])
            ax.hist(s, bins=bins, density=True, histtype="step", linewidth=1.5, color=PALETTE[j], label=lab)
        ax.set_title(title, fontsize=9, color=TEXT); ax.set_xlabel("Cosine similarity")
    axes[0].set_ylabel("Density"); axes[-1].legend(fontsize=7, loc="upper left")
    _save(fig, Path(out_dir) / name)


def ablation_bars(rows: list[dict], out_dir, name, metric_label="AUC (%)", reference=None):
    """Dot-and-interval ('forest') plot: mean with bootstrap 95% CI per variant; dashed line = full model.

    Points rather than bars, because the axis does not start at zero."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.8, 0.3 * len(rows) + 0.9))
    y = np.arange(len(rows))[::-1]
    ref_val = next((r["value"] for r in rows if r["name"] == reference), None)
    if ref_val is not None:
        ax.axvline(ref_val, color=GREY, linestyle="--", linewidth=1, zorder=0)
    for yi, r in zip(y, rows):
        is_ref = r["name"] == reference
        if np.isfinite(r.get("lo", np.nan)):
            ax.plot([r["lo"], r["hi"]], [yi, yi], color=TEXT, linewidth=1.2, zorder=1)
        ax.plot(r["value"], yi, "o", markersize=7, color=PALETTE[0] if is_ref else PALETTE[1],
                markeredgecolor="white", markeredgewidth=1.5, zorder=2)
        right = max(r["value"], r.get("hi", r["value"]) if np.isfinite(r.get("hi", np.nan)) else r["value"])
        ax.text(right + 0.4, yi, f"{r['value']:.1f} {r.get('stars', '')}", va="center", fontsize=7, color=TEXT)
    ax.set_yticks(y); ax.set_yticklabels([r["name"] for r in rows], fontsize=7)
    lo = np.nanmin([r.get("lo", r["value"]) for r in rows])
    hi = np.nanmax([r.get("hi", r["value"]) for r in rows])
    ax.set_xlim(lo - 2, hi + 7)
    ax.set_xlabel(metric_label + "  (mean, 95% CI)"); ax.grid(axis="y", visible=False)
    _save(fig, Path(out_dir) / name)


def sensitivity_plot(series: dict[str, tuple], out_dir, name, ylabel="AUC (%)"):
    """series: parameter -> (values, scores, default_value); one small panel per parameter."""
    plt = _plt()
    k = len(series)
    fig, axes = plt.subplots(1, k, figsize=(2.4 * k, 2.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (param, (xs, ys, default)) in zip(axes, series.items()):
        ax.plot(xs, ys, "o-", color=PALETTE[0], markersize=6, markeredgecolor="white", markeredgewidth=1.5)
        if default is not None:
            ax.axvline(default, color=GREY, linestyle="--", linewidth=1)
        ax.set_title(param, fontsize=8, color=TEXT); ax.set_xlabel("value")
    axes[0].set_ylabel(ylabel)
    _save(fig, Path(out_dir) / name)


def cd_diagram(avg_ranks: dict[str, float], cd: float, out_dir, name, title=None):
    """Critical-difference diagram (Demsar 2006): methods closer than CD are joined by a bar."""
    plt = _plt()
    names = sorted(avg_ranks, key=avg_ranks.get)
    k = len(names)
    lo, hi = 1, max(k, int(np.ceil(max(avg_ranks.values()))))
    fig, ax = plt.subplots(figsize=(6.0, 0.35 * k + 1.2))
    ax.set_xlim(lo - 0.3, hi + 0.3); ax.set_ylim(0, k + 2)
    ax.axis("off")
    ax.plot([lo, hi], [k + 1, k + 1], color=TEXT, linewidth=1)
    for r in range(lo, hi + 1):
        ax.plot([r, r], [k + 1, k + 1.15], color=TEXT, linewidth=1)
        ax.text(r, k + 1.3, str(r), ha="center", fontsize=8, color=TEXT)
    if np.isfinite(cd):
        ax.plot([lo, lo + cd], [k + 1.75, k + 1.75], color=TEXT, linewidth=1.5)
        ax.text(lo + cd / 2, k + 1.85, f"CD = {cd:.2f}", ha="center", fontsize=8, color=TEXT)
    half = (k + 1) // 2
    for i, n in enumerate(names):
        r = avg_ranks[n]
        left = i < half
        yy = k - (i if left else (k - 1 - i)) - 0.2
        x_text = lo - 0.25 if left else hi + 0.25
        ax.plot([r, r, x_text], [k + 1, yy, yy], color=GREY, linewidth=0.8)
        ax.text(x_text, yy, f"{n} ({r:.2f})", ha="right" if left else "left", va="center", fontsize=7.5, color=TEXT)
    # cliques: maximal groups whose rank span < CD
    if np.isfinite(cd):
        sorted_r = [avg_ranks[n] for n in names]
        cliques = []
        for i in range(k):
            j = i
            while j + 1 < k and sorted_r[j + 1] - sorted_r[i] < cd:
                j += 1
            if j > i and not any(a <= i and j <= b for a, b in cliques):
                cliques.append((i, j))
        for c, (i, j) in enumerate(cliques):
            yb = k + 0.6 - 0.18 * c
            ax.plot([sorted_r[i] - 0.03, sorted_r[j] + 0.03], [yb, yb], color=TEXT, linewidth=2.5)
    if title:
        ax.set_title(title, fontsize=9, color=TEXT)
    _save(fig, Path(out_dir) / name)


def training_curves(history: list[dict], out_dir, name):
    plt = _plt()
    ep = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.5))
    a1.plot(ep, [h["loss"] for h in history], color=PALETTE[0]); a1.set_xlabel("Epoch"); a1.set_ylabel("SupCon loss")
    a2.plot(ep, [h["auroc_lookalike"] for h in history], color=PALETTE[1], label="look-alike AUROC")
    a2.plot(ep, [h["tar@far1%_lookalike"] for h in history], color=PALETTE[2], linestyle="--", label="TAR@FAR=1%")
    a2.set_xlabel("Epoch"); a2.set_ylabel("Validation"); a2.legend(fontsize=7, loc="lower right")
    _save(fig, Path(out_dir) / name)


def coefficient_bars(coef: dict[str, float], out_dir, name):
    plt = _plt()
    items = sorted(coef.items(), key=lambda kv: abs(kv[1]))
    fig, ax = plt.subplots(figsize=(4.0, 0.25 * len(items) + 0.8))
    ax.barh(range(len(items)), [v for _, v in items], color=[PALETTE[0] if v > 0 else PALETTE[1] for _, v in items],
            height=0.65, edgecolor="white")
    ax.set_yticks(range(len(items))); ax.set_yticklabels([k for k, _ in items], fontsize=7)
    ax.axvline(0, color=TEXT, linewidth=0.8); ax.set_xlabel("Standardised logistic coefficient")
    ax.grid(axis="y", visible=False)
    _save(fig, Path(out_dir) / name)


def cross_dataset_slopes(results: dict[str, dict[str, dict]], datasets, out_dir, name, colors=None,
                         metrics=(("auc", "AUC (%)"), ("lt_f", "F-score (%)"), ("reacq_success", "RSR (%)"))):
    """One panel per metric: each method is a line from dataset to dataset (shows the generalisation gap)."""
    plt = _plt()
    names = list(results)
    colors = colors or color_map(names)
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.0 * len(metrics), 2.9))
    axes = np.atleast_1d(axes)
    x = np.arange(len(datasets))
    for ax, (key, label) in zip(axes, metrics):
        for n in names:
            ys = [100 * results[n][d].get(key, np.nan) for d in datasets]
            ax.plot(x, ys, marker="o", color=colors[n], markersize=6, markeredgecolor="white", markeredgewidth=1.5,
                    linestyle=STYLES[names.index(n) % len(STYLES)], label=n)
            if np.isfinite(ys[-1]):
                ax.text(x[-1] + 0.06, ys[-1], f"{ys[-1]:.1f}", fontsize=6.5, va="center", color=TEXT)
        ax.set_xticks(x); ax.set_xticklabels(datasets, fontsize=8); ax.set_xlim(-0.25, len(datasets) - 0.55)
        ax.set_ylabel(label); ax.grid(axis="x", visible=False)
    axes[-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.12, 1.0))
    _save(fig, Path(out_dir) / name)


def cross_dataset_bars(results: dict[str, dict[str, dict]], datasets, out_dir, name, colors=None,
                       metrics=(("auc", "AUC"), ("norm_precision", "P_norm"), ("lt_f", "F-score"))):
    """Grouped bars: per metric and dataset, one bar per method (zero baseline)."""
    plt = _plt()
    names = list(results)
    colors = colors or color_map(names)
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.6 * len(datasets), 2.8), sharey=True)
    axes = np.atleast_1d(axes)
    width = 0.8 / max(1, len(names))
    for ax, d in zip(axes, datasets):
        for j, n in enumerate(names):
            vals = [100 * results[n][d].get(k, np.nan) for k, _ in metrics]
            ax.bar(np.arange(len(metrics)) + j * width - 0.4 + width / 2, vals, width=width * 0.92,
                   color=colors[n], edgecolor="white", label=n)
        ax.set_xticks(range(len(metrics))); ax.set_xticklabels([l for _, l in metrics], fontsize=8)
        ax.set_title(d, fontsize=9, color=TEXT); ax.grid(axis="x", visible=False); ax.set_ylim(0, 100)
    axes[0].set_ylabel("Score (%)")
    axes[-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    _save(fig, Path(out_dir) / name)


def gain_forest(rows: list[dict], out_dir, name, label="AUC gain of Target Locker (points)"):
    """Mean paired gain with 95% CI per (dataset, baseline); zero line = no improvement."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.8, 0.3 * len(rows) + 0.9))
    y = np.arange(len(rows))[::-1]
    ax.axvline(0, color=GREY, linestyle="--", linewidth=1, zorder=0)
    for yi, r in zip(y, rows):
        ax.plot([r["lo"], r["hi"]], [yi, yi], color=TEXT, linewidth=1.2, zorder=1)
        ax.plot(r["value"], yi, "o", markersize=7, color=PALETTE[0] if r["value"] >= 0 else PALETTE[7],
                markeredgecolor="white", markeredgewidth=1.5, zorder=2)
        ax.text(max(r["value"], r["hi"]) + 0.3, yi, f"{r['value']:+.1f} {r.get('stars', '')}", va="center",
                fontsize=7, color=TEXT)
    ax.set_yticks(y); ax.set_yticklabels([r["name"] for r in rows], fontsize=7)
    lo = min(0, np.nanmin([r["lo"] for r in rows])); hi = max(0, np.nanmax([r["hi"] for r in rows]))
    ax.set_xlim(lo - 1, hi + 0.25 * (hi - lo) + 3)
    ax.set_xlabel(label); ax.grid(axis="y", visible=False)
    _save(fig, Path(out_dir) / name)
