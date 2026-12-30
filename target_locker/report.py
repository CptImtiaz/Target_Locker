"""Evaluate stored runs and produce every table and figure for the paper.

results/runs/<dataset>/<variant>/...   (written by runner.py)
results/report/                         (written here)
    tables/*.csv, *.tex, *.md   figures/*.pdf, *.png   stats.json   summary.md
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from .metrics import SCALAR_METRICS, EvalParams, aggregate, evaluate_sequence, reliability_curve, risk_coverage
from .runner import load_result
from .stats import compare_to_reference, friedman_nemenyi, significance_stars, bootstrap_ci
from . import plots

PER_SEQ_KEYS = {  # per-sequence scores used for paired tests: key -> higher_is_better
    "auc": True, "precision": True, "norm_precision": True, "lt_f_seq": True, "coverage": True,
    "confident_wrong_runs_per_1k": False, "absent_fp_rate": False,
}
MAIN_ORDER = ["sam2_only", "external_samurai_t", "external_dam4sam_t", "target_locker"]
DISPLAY = {"sam2_only": "SAM2.1-T", "external_samurai_t": "SAMURAI-T", "external_dam4sam_t": "DAM4SAM-T",
           "target_locker": "Target Locker (ours)"}


def display(name):
    return DISPLAY.get(name, name[len("external_"):] if name.startswith("external_") else name)


def comparable(evals: dict) -> tuple[list, list]:
    """Methods for the main tables, and external trackers that are not finished yet.

    The tables use the videos that all methods have, so a tracker that is still running would shrink them."""
    ours = [m for m in ("sam2_only", "target_locker") if m in evals]
    others = [m for m in evals if m.startswith("external_")]
    need = set.intersection(*[set(evals[m]) for m in ours]) if ours else set()
    waiting = sorted(m for m in others if not need <= set(evals[m]))
    main = [m for m in MAIN_ORDER if m in evals and m not in waiting]
    return main + sorted(m for m in others if m not in main and m not in waiting), waiting


# --------------------------------------------------------------- ground truth
def gt_cache(dataset, cache_path) -> dict:
    cache_path = Path(cache_path)
    if cache_path.exists():
        return pickle.loads(cache_path.read_bytes())
    out = {}
    for name in dataset.names:
        try:
            s = dataset.load(name)
        except FileNotFoundError:
            continue
        out[name] = {"gt": s.gt, "absent": s.absent, "fps": s.fps, "category": s.category,
                     "attributes": s.attributes}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(pickle.dumps(out))
    return out


def _seq_f(res):
    pr, re = np.nan_to_num(res["lt_pr_curve"]), res["lt_re_curve"]
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(pr + re > 0, 2 * pr * re / (pr + re), 0)
    return float(np.max(f))


def evaluate_run(run_dir, gt: dict, params: EvalParams | None = None) -> dict:
    run_dir = Path(run_dir)
    cache = run_dir / "_eval.pkl"
    present = sorted(p.name[:-4] for p in run_dir.glob("*.txt")
                     if not any(p.name.endswith(x) for x in ("_conf.txt", "_identity.txt", "_state.txt", "_error.txt")))
    if cache.exists():
        data = pickle.loads(cache.read_bytes())
        if data.get("_present") == present:
            return data["per_seq"]
    per_seq = {}
    for name in present:
        if name not in gt:
            continue
        r = load_result(run_dir, name)
        g = gt[name]
        res = evaluate_sequence(g["gt"], g["absent"], r["boxes"], r["conf"], r["state"], r["searches"], g["fps"], params)
        res["lt_f_seq"] = _seq_f(res)
        res["fps"] = r["meta"].get("fps", np.nan)
        res["timer"] = r["meta"].get("timer") if r["meta"] else None
        per_seq[name] = res
    cache.write_bytes(pickle.dumps({"_present": present, "per_seq": per_seq}))
    return per_seq


# --------------------------------------------------------------------- tables
def _fmt(v, pct):
    if v is None or not np.isfinite(v):
        return "-"
    return f"{100 * v:.1f}" if pct else f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"


def write_table(rows: list[dict], columns: list[tuple], out_base, caption="", best=None):
    """columns: (key, header, higher_is_better|None, pct). Writes .csv, .md and booktabs .tex."""
    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    best_idx = {}
    for key, _, hib, _ in columns:
        vals = [r.get(key) for r in rows]
        num = [v if isinstance(v, (int, float)) and np.isfinite(v) else None for v in vals]
        if hib is not None and any(x is not None for x in num):
            pick = max if hib else min
            target = pick(x for x in num if x is not None)
            best_idx[key] = {i for i, x in enumerate(num) if x is not None and abs(x - target) < 1e-12}
    import csv
    with open(out_base.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([h for _, h, _, _ in columns])
        for r in rows:
            w.writerow([r.get(k, "") for k, _, _, _ in columns])
    md = ["| " + " | ".join(h for _, h, _, _ in columns) + " |", "|" + "---|" * len(columns)]
    tex = ["\\begin{table}[t]\\centering\\small", f"\\caption{{{caption}}}",
           "\\begin{tabular}{l" + "c" * (len(columns) - 1) + "}", "\\toprule",
           " & ".join(h.replace("%", "\\%").replace("_", "\\_") for _, h, _, _ in columns) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        cells_md, cells_tex = [], []
        for key, _, hib, pct in columns:
            v = r.get(key, "")
            s = _fmt(v, pct) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else str(v)
            bold = i in best_idx.get(key, set())
            cells_md.append(f"**{s}**" if bold else s)
            st = s.replace("_", "\\_").replace("%", "\\%")
            cells_tex.append(f"\\textbf{{{st}}}" if bold else st)
        md.append("| " + " | ".join(cells_md) + " |")
        tex.append(" & ".join(cells_tex) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    out_base.with_suffix(".md").write_text("\n".join(md) + "\n")
    out_base.with_suffix(".tex").write_text("\n".join(tex) + "\n")
    return "\n".join(md)


METRIC_COLUMNS = [("method", "Method", None, False)] + [
    (k, lab + (" (%)" if pct else ""), hib, pct) for k, (lab, hib, pct) in SCALAR_METRICS.items()]


def summary_row(name, agg, per_seq):
    row = {"method": display(name)}
    row.update({k: agg.get(k, np.nan) for k in SCALAR_METRICS})
    fps = np.asarray([per_seq[s].get("fps", np.nan) for s in per_seq], float)
    row["fps"] = float(np.nanmean(fps)) if np.isfinite(fps).any() else np.nan
    return row


# --------------------------------------------------------------------- report
def make_report(results_root, gts: dict[str, dict], out_dir, artifacts=None, params=None, n_boot=10000,
                log=print) -> dict:
    results_root, out_dir = Path(results_root), Path(out_dir)
    tdir, fdir = out_dir / "tables", out_dir / "figures"
    tdir.mkdir(parents=True, exist_ok=True); fdir.mkdir(parents=True, exist_ok=True)
    summary_md, stats_out = ["# Target Locker - results report\n"], {}
    cross = {}   # dataset -> {'aggs': {method: agg}, 'per_seq': {method: {key: array}}}
    for dataset, gt in gts.items():
        ddir = results_root / dataset
        if not ddir.exists():
            continue
        runs = sorted(p.name for p in ddir.iterdir() if p.is_dir())
        evals = {r: evaluate_run(ddir / r, gt, params) for r in runs}
        evals = {r: e for r, e in evals.items() if e}
        main, waiting = comparable(evals)
        ablation = [r for r in evals if r.startswith("abl__")]
        sens = [r for r in evals if r.startswith("sens__")]
        summary_md.append(f"\n## {dataset}\n")
        log(f"{dataset}: runs {runs}")
        if waiting:
            summary_md.append("Not finished yet, so not in the tables: " + ", ".join(display(m) for m in waiting) + "\n")

        # ---------------- main comparison (common sequences only)
        if main:
            common = sorted(set.intersection(*[set(evals[m]) for m in main]))
            aggs = {m: aggregate({s: evals[m][s] for s in common}) for m in main}
            rows = [summary_row(m, aggs[m], {s: evals[m][s] for s in common}) for m in main]
            md = write_table(rows, METRIC_COLUMNS, tdir / f"{dataset}_main",
                             f"{dataset}: comparison on {len(common)} sequences")
            summary_md += [f"### Main comparison ({len(common)} sequences)\n", md]
            disp = {display(m): aggs[m] for m in main}
            colors = plots.color_map(list(disp))
            plots.ope_curves(disp, fdir, dataset, colors)
            plots.lt_pr_re(disp, fdir, dataset, colors)
            # attributes
            attrs = sorted({a for s in common for a, v in gt[s]["attributes"].items()})
            att_table, counts = {}, {}
            for a in attrs:
                seqs = [s for s in common if gt[s]["attributes"].get(a)]
                if len(seqs) >= 3:
                    counts[a] = len(seqs)
                    att_table[a] = {display(m): float(np.mean([evals[m][s]["auc"] for s in seqs])) for m in main}
            if att_table:
                plots.attribute_bars(att_table, fdir, dataset, counts, colors)
                rows_a = [{"method": display(m), **{a: att_table[a][display(m)] for a in att_table}} for m in main]
                md = write_table(rows_a, [("method", "Method", None, False)] +
                                 [(a, f"{a} (n={counts[a]})", True, True) for a in att_table],
                                 tdir / f"{dataset}_attributes", f"{dataset}: AUC (%) per challenge attribute")
                summary_md += ["\n### AUC per attribute\n", md]
            # calibration / selective prediction
            rel, rc = {}, {}
            for m in main:
                items = [it for s in common for it in evals[m][s]["search_items"]]
                if items:
                    sc, lab, _ = (np.array(x) for x in zip(*items))
                    rel[display(m)] = reliability_curve(sc, lab)
                    rc[display(m)] = risk_coverage(sc, lab)
            if rel:
                plots.reliability(rel, fdir, f"{dataset}_reliability", colors)
                plots.risk_coverage_plot(rc, fdir, f"{dataset}_risk_coverage", colors)
            # statistics: ours vs each baseline, per metric, Holm within metric
            ref = "target_locker" if "target_locker" in main else main[-1]
            st_rows, stats_ds = [], {}
            for key, hib in PER_SEQ_KEYS.items():
                per_method = {m: np.array([evals[m][s].get(key, np.nan) for s in common]) for m in main}
                comp = compare_to_reference(per_method, ref, hib, n_boot)
                stats_ds[key] = comp
                for m, r in comp.items():
                    pct = key not in ("confident_wrong_runs_per_1k",)
                    scale = 100 if pct else 1
                    st_rows.append({"metric": key, "vs": display(m), "ours": r["mean_a"] * scale,
                                    "baseline": r["mean_b"] * scale, "delta": r["mean_diff"] * scale,
                                    "ci95": f"[{r['ci95_diff'][0] * scale:.2f}, {r['ci95_diff'][1] * scale:.2f}]",
                                    "W/T/L": f"{r['wins']}/{r['ties']}/{r['losses']}",
                                    "p": r["p"], "p_holm": r["p_holm"], "sig": significance_stars(r["p_holm"]),
                                    "effect_r": r["r"], "rank_biserial": r["rank_biserial"]})
            md = write_table(st_rows, [("metric", "Metric", None, False), ("vs", "Baseline", None, False),
                                       ("ours", "Ours", None, False), ("baseline", "Baseline value", None, False),
                                       ("delta", "Delta", None, False), ("ci95", "95% CI", None, False),
                                       ("W/T/L", "W/T/L", None, False), ("p", "p (Wilcoxon)", None, False),
                                       ("p_holm", "p (Holm)", None, False), ("sig", "", None, False),
                                       ("effect_r", "r", None, False), ("rank_biserial", "rank-biserial", None, False)],
                             tdir / f"{dataset}_stats",
                             f"{dataset}: paired Wilcoxon signed-rank tests, {display(ref)} vs baselines")
            summary_md += [f"\n### Statistical tests ({display(ref)} vs baselines)\n", md]
            if len(main) >= 3:
                fr = friedman_nemenyi({display(m): np.array([evals[m][s]["auc"] for s in common]) for m in main})
                plots.cd_diagram(fr["avg_ranks"], fr["cd"], fdir, f"{dataset}_cd_main",
                                 f"{dataset} (AUC), Friedman p={fr['p']:.2g}")
                stats_ds["friedman_auc"] = fr
                summary_md.append(f"\nFriedman (AUC): chi2={fr['chi2']:.2f}, p={fr['p']:.3g}; "
                                  f"Iman-Davenport p={fr['p_iman_davenport']:.3g}; Nemenyi CD={fr['cd']:.3f}\n")
            # mean +- CI per method
            ci_rows = []
            for m in main:
                v = np.array([evals[m][s]["auc"] for s in common])
                lo, hi = bootstrap_ci(v, n_boot)
                ci_rows.append({"method": display(m), "auc": float(v.mean()), "ci": f"[{100 * lo:.1f}, {100 * hi:.1f}]",
                                "std": float(v.std(ddof=1)) if len(v) > 1 else np.nan})
            write_table(ci_rows, [("method", "Method", None, False), ("auc", "AUC (%)", True, True),
                                  ("ci", "95% CI", None, False), ("std", "SD", None, True)],
                        tdir / f"{dataset}_auc_ci", f"{dataset}: AUC with bootstrap 95% CI")
            stats_out[dataset] = stats_ds
            cross[dataset] = {"aggs": aggs, "per_seq": {m: {k: np.array([evals[m][s].get(k, np.nan) for s in common])
                                                             for k in PER_SEQ_KEYS} for m in main},
                              "n": len(common)}

        # ---------------- ablations
        if ablation:
            ref = "abl__full" if "abl__full" in ablation else ablation[0]
            common = sorted(set.intersection(*[set(evals[a]) for a in ablation]))
            aggs = {a: aggregate({s: evals[a][s] for s in common}) for a in ablation}
            per = {a: np.array([evals[a][s]["auc"] for s in common]) for a in ablation}
            per_f = {a: np.array([evals[a][s]["lt_f_seq"] for s in common]) for a in ablation}
            comp = compare_to_reference(per, ref, True, n_boot)
            comp_f = compare_to_reference(per_f, ref, True, n_boot)
            rows, bars = [], []
            order = [ref] + sorted(a for a in ablation if a != ref)
            for a in order:
                r = {"variant": a.replace("abl__", ""), "auc": aggs[a]["auc"], "lt_f": aggs[a]["lt_f"],
                     "reacq_success": aggs[a]["reacq_success"], "wrong_reacq_rate_pooled": aggs[a]["wrong_reacq_rate_pooled"],
                     "confident_wrong_runs_per_1k": aggs[a]["confident_wrong_runs_per_1k"]}
                if a != ref:
                    r["d_auc"] = 100 * comp[a]["mean_b"] - 100 * comp[a]["mean_a"]
                    r["p_auc"] = comp[a]["p_holm"]; r["sig"] = significance_stars(comp[a]["p_holm"])
                    r["d_f"] = 100 * comp_f[a]["mean_b"] - 100 * comp_f[a]["mean_a"]
                    r["p_f"] = comp_f[a]["p_holm"]
                rows.append(r)
                lo, hi = bootstrap_ci(per[a], n_boot)
                bars.append({"name": r["variant"], "value": 100 * float(per[a].mean()), "lo": 100 * lo, "hi": 100 * hi,
                             "stars": "" if a == ref else significance_stars(comp[a]["p_holm"])})
            md = write_table(rows, [("variant", "Variant", None, False), ("auc", "AUC (%)", True, True),
                                    ("d_auc", "dAUC", None, False), ("p_auc", "p (Holm)", None, False),
                                    ("sig", "", None, False), ("lt_f", "F (%)", True, True), ("d_f", "dF", None, False),
                                    ("p_f", "p_F (Holm)", None, False), ("reacq_success", "RSR (%)", True, True),
                                    ("wrong_reacq_rate_pooled", "WRR (%)", False, True),
                                    ("confident_wrong_runs_per_1k", "CWR/1k", False, False)],
                             tdir / f"{dataset}_ablation", f"{dataset}: ablation study ({len(common)} sequences)")
            summary_md += [f"\n### Ablation ({len(common)} sequences)\n", md]
            plots.ablation_bars(bars, fdir, f"{dataset}_ablation_auc", reference=ref.replace("abl__", ""))
            fr = friedman_nemenyi({a.replace("abl__", ""): per[a] for a in order})
            if fr.get("avg_ranks"):
                plots.cd_diagram(fr["avg_ranks"], fr["cd"], fdir, f"{dataset}_cd_ablation", f"{dataset} ablations (AUC)")
            stats_out.setdefault(dataset, {})["ablation"] = {"auc": comp, "f": comp_f, "friedman": fr}

        # ---------------- sensitivity
        if sens:
            series, rows = {}, []
            for r in sens:
                key, _, val = r[len("sens__"):].partition("=")
                agg = aggregate(evals[r])
                rows.append({"parameter": key, "value": val, "auc": agg["auc"], "lt_f": agg["lt_f"],
                             "reacq_success": agg["reacq_success"], "n": agg["n_sequences"]})
            for key in sorted({r["parameter"] for r in rows}):
                pts = sorted(((float(r["value"]), 100 * r["auc"]) for r in rows if r["parameter"] == key))
                series[key] = ([p[0] for p in pts], [p[1] for p in pts], None)
            plots.sensitivity_plot(series, fdir, f"{dataset}_sensitivity")
            md = write_table(sorted(rows, key=lambda r: (r["parameter"], float(r["value"]))),
                             [("parameter", "Parameter", None, False), ("value", "Value", None, False),
                              ("auc", "AUC (%)", None, True), ("lt_f", "F (%)", None, True),
                              ("reacq_success", "RSR (%)", None, True), ("n", "N", None, False)],
                             tdir / f"{dataset}_sensitivity", f"{dataset}: parameter sensitivity")
            summary_md += ["\n### Sensitivity\n", md]

    if len(cross) >= 2:
        summary_md += cross_dataset_report(cross, tdir, fdir, n_boot)
        stats_out["cross_dataset"] = {ds: {m: {"auc": c["aggs"][m]["auc"], "lt_f": c["aggs"][m]["lt_f"]}
                                           for m in c["aggs"]} for ds, c in cross.items()}
    if artifacts:
        summary_md += training_report(Path(artifacts), tdir, fdir)
    (out_dir / "stats.json").write_text(json.dumps(stats_out, indent=1, default=lambda o: o.tolist()
                                                   if isinstance(o, np.ndarray) else float(o)))
    (out_dir / "summary.md").write_text("\n".join(summary_md) + "\n")
    return stats_out


CROSS_METRICS = [("auc", "AUC", True), ("norm_precision", "P_norm", True), ("lt_f", "F", True),
                 ("reacq_success", "RSR", True), ("wrong_reacq_rate_pooled", "WRR", False)]


def cross_dataset_report(cross: dict, tdir: Path, fdir: Path, n_boot=10000) -> list[str]:
    """Side-by-side results on every dataset, generalisation gap, and per-dataset gains with CIs."""
    datasets = list(cross)
    methods = [m for m in MAIN_ORDER if all(m in cross[d]["aggs"] for d in datasets)]
    methods += sorted(m for m in cross[datasets[0]]["aggs"]
                      if m not in methods and all(m in cross[d]["aggs"] for d in datasets))
    md = ["\n## Cross-dataset comparison\n"]
    # 1. side-by-side table
    rows, cols = [], [("method", "Method", None, False)]
    for d in datasets:
        for k, lab, hib in CROSS_METRICS:
            cols.append((f"{d}:{k}", f"{d} {lab} (%)", hib, True))
    cols += [(f"gap:{d}", f"AUC gap {d} - {datasets[0]}", None, False) for d in datasets[1:]]
    for m in methods:
        r = {"method": display(m)}
        for d in datasets:
            for k, _, _ in CROSS_METRICS:
                r[f"{d}:{k}"] = cross[d]["aggs"][m].get(k, np.nan)
        for d in datasets[1:]:
            r[f"gap:{d}"] = 100 * (cross[d]["aggs"][m]["auc"] - cross[datasets[0]]["aggs"][m]["auc"])
        rows.append(r)
    md.append(write_table(rows, cols, tdir / "cross_dataset",
                          "Results on " + " and ".join(f"{d} ({cross[d]['n']} videos)" for d in datasets)))
    # 2. average rank over datasets (AUC)
    ranks = {m: [] for m in methods}
    for d in datasets:
        order = sorted(methods, key=lambda m: -cross[d]["aggs"][m]["auc"])
        for i, m in enumerate(order):
            ranks[m].append(i + 1)
    md.append("\nMean AUC rank over datasets: " +
              ", ".join(f"{display(m)} {np.mean(r):.2f}" for m, r in sorted(ranks.items(), key=lambda kv: np.mean(kv[1]))) + "\n")
    # 3. gain of ours over each baseline on each dataset (paired, Holm within dataset)
    ref = "target_locker" if "target_locker" in methods else methods[-1]
    gain_rows, forest = [], []
    for d in datasets:
        per = {m: cross[d]["per_seq"][m]["auc"] for m in methods}
        comp = compare_to_reference(per, ref, True, n_boot)
        for m, r in comp.items():
            gain_rows.append({"dataset": d, "vs": display(m), "gain": 100 * r["mean_diff"],
                              "ci95": f"[{100 * r['ci95_diff'][0]:.2f}, {100 * r['ci95_diff'][1]:.2f}]",
                              "W/T/L": f"{r['wins']}/{r['ties']}/{r['losses']}", "p_holm": r["p_holm"],
                              "sig": significance_stars(r["p_holm"])})
            forest.append({"name": f"{d}: vs {display(m)}", "value": 100 * r["mean_diff"],
                           "lo": 100 * r["ci95_diff"][0], "hi": 100 * r["ci95_diff"][1],
                           "stars": significance_stars(r["p_holm"])})
    md += [f"\n### AUC gain of {display(ref)} on each dataset\n",
           write_table(gain_rows, [("dataset", "Dataset", None, False), ("vs", "Baseline", None, False),
                                   ("gain", "AUC gain (pts)", None, False), ("ci95", "95% CI", None, False),
                                   ("W/T/L", "W/T/L", None, False), ("p_holm", "p (Holm)", None, False),
                                   ("sig", "", None, False)],
                       tdir / "cross_dataset_gains", f"AUC gain of {display(ref)} per dataset (paired Wilcoxon)")]
    names = [display(m) for m in methods]
    plots.cross_dataset_slopes({display(m): {d: cross[d]["aggs"][m] for d in datasets} for m in methods},
                               datasets, fdir, "cross_dataset_slopes", plots.color_map(names))
    plots.cross_dataset_bars({display(m): {d: cross[d]["aggs"][m] for d in datasets} for m in methods},
                             datasets, fdir, "cross_dataset_bars", plots.color_map(names))
    plots.gain_forest(forest, fdir, "cross_dataset_gain_forest")
    return md


def training_report(art: Path, tdir: Path, fdir: Path) -> list[str]:
    md = ["\n## Training\n"]
    p = art / "identity_head_report.json"
    if p.exists():
        rep = json.loads(p.read_text())
        rows = [{"model": "SigLIP 2 (frozen)", **rep["raw"]}, {"model": "SigLIP 2 + identity head", **rep["trained"]}]
        cols = [("model", "Identity model", None, False)] + [(k, k, (not k.startswith("eer")) if k != "mean_pos" else None, False)
                                                              for k in rep["raw"] if not k.startswith("mean")]
        md += ["### Identity verification (validation sequences)\n",
               write_table(rows, cols, tdir / "identity_head", "Instance verification on held-out LaSOT-train sequences")]
        plots.training_curves(rep["history"], fdir, "identity_head_training")
        s = art / "identity_val_scores.npz"
        if s.exists():
            d = np.load(s)
            plots.score_histograms({"SigLIP 2 (frozen)": {"same instance": d["raw_pos"], "look-alike": d["raw_look"]},
                                    "with identity head": {"same instance": d["head_pos"], "look-alike": d["head_look"]}},
                                   fdir, "identity_score_histograms")
            from .metrics import auroc, roc_curve
            curves = {}
            for lab, pos, neg in (("SigLIP 2", d["raw_pos"], d["raw_look"]), ("+ identity head", d["head_pos"], d["head_look"])):
                sc = np.r_[pos, neg]; y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
                fpr, tpr, _ = roc_curve(sc, y)
                curves[lab] = (fpr, tpr, auroc(sc, y))
            plots.roc_plot(curves, fdir, "identity_roc_lookalike", title="Same instance vs look-alike")
    p = art / "fusion_report.json"
    if p.exists():
        rep = json.loads(p.read_text())
        rows = [{"scorer": "heuristic" if k.startswith("heuristic") else k, **{m: v for m, v in r.items() if m in ("auroc", "average_precision", "ece", "brier", "temperature")}}
                for k, r in rep["results"].items()]
        md += ["\n### Candidate scoring (validation re-acquisition rounds)\n",
               write_table(rows, [("scorer", "Scorer", None, False), ("auroc", "AUROC", True, False),
                                  ("average_precision", "AP", True, False), ("ece", "ECE", False, False),
                                  ("brier", "Brier", False, False), ("temperature", "T", None, False)],
                           tdir / "fusion_scoring", "Re-acquisition candidate scoring")]
        plots.coefficient_bars(rep["logistic_coefficients"], fdir, "fusion_logistic_coefficients")
        v = art / "fusion_val_predictions.npz"
        if v.exists():
            d = np.load(v)
            from .metrics import auroc, roc_curve
            curves = {}
            for lab, key in (("appearance only", "appearance"), ("rule-based fusion", "heuristic"), ("learned fusion", "learned")):
                fpr, tpr, _ = roc_curve(d[key], d["y"])
                curves[lab] = (fpr, tpr, auroc(d[key], d["y"]))
            plots.roc_plot(curves, fdir, "fusion_roc", title="Is this candidate the target?")
    knock = sorted(art.glob("fusion_no_*_report.json"))
    if knock and p.exists():
        full = json.loads(p.read_text())["results"]
        best = json.loads(p.read_text())["selected"]
        rows = [{"features": "all", "auroc": full[best]["auroc"], "ece": full[best]["ece"]}]
        for k in knock:
            r = json.loads(k.read_text())
            rows.append({"features": k.name.replace("_report.json", "").replace("fusion_", "without "),
                         "auroc": r["results"][r["selected"]]["auroc"], "ece": r["results"][r["selected"]]["ece"]})
        md += ["\n### Cue knock-out (candidate scoring)\n",
               write_table(rows, [("features", "Features", None, False), ("auroc", "AUROC", True, False),
                                  ("ece", "ECE", False, False)], tdir / "fusion_knockout", "Leave-one-cue-out")]
    p = art / "calibration.json"
    if p.exists():
        md += ["\n### Calibrated operating thresholds\n```json\n" + p.read_text() + "\n```\n"]
    c = art.parent / "complexity.json" if not (art / "complexity.json").exists() else art / "complexity.json"
    if c.exists():
        comp = json.loads(c.read_text())
        rows = [{"component": k, "params_M": v["total"] / 1e6, "trainable_M": v["trainable_in_target_locker"] / 1e6}
                for k, v in comp.get("parameters", {}).items() if v]
        md += ["\n### Model size\n", write_table(rows, [("component", "Component", None, False),
                                                        ("params_M", "Params (M)", None, False),
                                                        ("trainable_M", "Trained here (M)", None, False)],
                                                 tdir / "parameters", "Parameters per component")]
        if comp.get("gflops"):
            md += ["\nGFLOPs per call: " + json.dumps(comp["gflops"]) + "\n"]
    return md
