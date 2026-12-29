"""Statistical comparison of trackers over paired per-sequence scores.

* Wilcoxon signed-rank test (two-sided) per pair (Demsar 2006), with the
  matched-pairs rank-biserial correlation and r = Z / sqrt(N) as effect sizes;
* Holm-Bonferroni correction within a family of comparisons;
* paired bootstrap 95% CI of the mean difference, and of each method's mean;
* sign test counts (wins / ties / losses);
* Friedman test + Nemenyi critical difference over several methods, with a
  critical-difference diagram (plots.cd_diagram).
"""
from __future__ import annotations

import numpy as np
from scipy import stats as st

# Two-tailed Nemenyi critical values q_alpha (Demsar 2006, Table 5), k = 2..10
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}
NEMENYI_Q10 = {2: 1.645, 3: 2.052, 4: 2.291, 5: 2.459, 6: 2.589, 7: 2.693, 8: 2.780, 9: 2.855, 10: 2.920}


def bootstrap_ci(x, n_boot=10000, alpha=0.05, seed=0, stat=np.mean):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = stat(x[idx], axis=1)
    return (float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2)))


def paired_test(a, b, higher_is_better=True, n_boot=10000, seed=0) -> dict:
    """Compare method A against baseline B on the same sequences."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    d = a - b if higher_is_better else b - a          # positive = A better
    out = {"n": int(len(d)), "mean_a": float(np.mean(a)) if len(a) else np.nan,
           "mean_b": float(np.mean(b)) if len(b) else np.nan,
           "mean_diff": float(np.mean(a - b)) if len(d) else np.nan,
           "median_diff": float(np.median(a - b)) if len(d) else np.nan,
           "wins": int((d > 1e-12).sum()), "ties": int((np.abs(d) <= 1e-12).sum()), "losses": int((d < -1e-12).sum())}
    nz = d[np.abs(d) > 1e-12]
    if len(nz) < 2:
        out.update(W=np.nan, p=1.0 if len(d) else np.nan, z=0.0, r=0.0, rank_biserial=0.0)
    else:
        res = st.wilcoxon(nz, alternative="two-sided", zero_method="wilcox", method="approx")
        ranks = st.rankdata(np.abs(nz))
        w_plus, w_minus = ranks[nz > 0].sum(), ranks[nz < 0].sum()
        n = len(nz)
        mu, sigma = n * (n + 1) / 4, np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
        z = (w_plus - mu) / sigma
        out.update(W=float(res.statistic), p=float(res.pvalue), z=float(z), r=float(z / np.sqrt(n)),
                   rank_biserial=float((w_plus - w_minus) / (w_plus + w_minus)))
    sd = np.std(a - b, ddof=1) if len(d) > 1 else np.nan
    out["cohens_dz"] = float(np.mean(a - b) / sd) if sd and np.isfinite(sd) and sd > 0 else float("nan")
    out["ci95_diff"] = bootstrap_ci(a - b, n_boot, seed=seed)
    return out


def holm(pvalues: dict) -> dict:
    """Holm-Bonferroni adjusted p-values (monotone)."""
    keys = [k for k in pvalues if np.isfinite(pvalues[k])]
    order = sorted(keys, key=lambda k: pvalues[k])
    m, running, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        adj = min(1.0, (m - i) * pvalues[k])
        running = max(running, adj)
        out[k] = running
    for k in pvalues:
        out.setdefault(k, float("nan"))
    return out


def friedman_nemenyi(scores: dict[str, np.ndarray], higher_is_better=True, alpha=0.05) -> dict:
    """scores: method -> per-sequence array (same order). Returns ranks, Friedman p, CD."""
    names = list(scores)
    mat = np.stack([np.asarray(scores[n], float) for n in names], 1)
    mat = mat[np.isfinite(mat).all(1)]
    n, k = mat.shape
    if n < 2 or k < 2:
        return {"methods": names, "avg_ranks": {}, "p": float("nan"), "cd": float("nan"), "n": n}
    ranks = st.rankdata(-mat if higher_is_better else mat, axis=1)
    avg = ranks.mean(0)
    stat, p = st.friedmanchisquare(*[mat[:, j] for j in range(k)]) if k >= 3 else (np.nan, np.nan)
    table = NEMENYI_Q05 if alpha == 0.05 else NEMENYI_Q10
    q = table.get(k)
    cd = float(q * np.sqrt(k * (k + 1) / (6.0 * n))) if q else float("nan")
    # Iman-Davenport correction (less conservative than chi-square)
    ff = ((n - 1) * stat) / (n * (k - 1) - stat) if k >= 3 and n * (k - 1) != stat else float("nan")
    p_id = float(1 - st.f.cdf(ff, k - 1, (k - 1) * (n - 1))) if np.isfinite(ff) else float("nan")
    return {"methods": names, "avg_ranks": dict(zip(names, avg.tolist())), "chi2": float(stat), "p": float(p),
            "iman_davenport_F": float(ff), "p_iman_davenport": p_id, "cd": cd, "n": int(n), "k": int(k)}


def compare_to_reference(per_method: dict[str, np.ndarray], reference: str, higher_is_better=True,
                         n_boot=10000) -> dict:
    """All methods vs one reference (e.g. full model vs each ablation), Holm-corrected."""
    out = {m: paired_test(per_method[reference], per_method[m], higher_is_better, n_boot)
           for m in per_method if m != reference}
    adj = holm({m: r["p"] for m, r in out.items()})
    for m in out:
        out[m]["p_holm"] = adj[m]
    return out


def significance_stars(p) -> str:
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
