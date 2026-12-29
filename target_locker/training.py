"""Training the small parts of Target Locker (SAM2.1, Grounding DINO and SigLIP 2 stay frozen).

Stage 1  collect_identity_embeddings  frozen SigLIP 2 embeddings of jittered target crops
                                       from LaSOT *training* videos (no test videos).
Stage 2  train_identity_head          supervised-contrastive training: same instance = positive,
                                       every other instance (incl. look-alikes of the same
                                       category in the batch) = negative.
Stage 3  collect_fusion_data          realistic re-acquisition rounds: memory is built from
                                       trusted frames, a loss gap of g seconds is simulated, the
                                       detector proposes candidates, each gets the 15 cue features
                                       and a label from the ground truth (IoU >= 0.5 / <= 0.3).
Stage 4  train_fusion                  logistic regression and an MLP, sequence-grouped split,
                                       temperature scaling on validation sequences.
Stage 5  calibrate                     thresholds from data: loss / trust thresholds from identity
                                       ROC, acceptance probability from the risk-coverage curve.
"""
from __future__ import annotations

import copy
import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np

from .camera import CameraMotion
from .config import Config
from .distractor import DistractorMemory
from .fusion import CandidateScorer
from .geometry import iou_xyxy, xywh_to_xyxy
from .heads import FEATURE_NAMES, FusionModel, IdentityHead, features_matrix
from .identity import IdentityModel, crop_box
from .memory import ObjectMemory
from .metrics import auroc, ece, risk_coverage, roc_curve
from .policy import Candidate
from .tracker import _nms


def _seed(seed):
    import torch
    np.random.seed(seed)
    torch.manual_seed(seed)


def _scale_frame(frame, max_side):
    import cv2
    h, w = frame.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        frame = cv2.resize(frame, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return frame, s


def jitter_box(box, rng, scale=0.15, shift=0.10):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2 + rng.uniform(-shift, shift) * w, (y1 + y2) / 2 + rng.uniform(-shift, shift) * h
    sw, sh = w * math.exp(rng.uniform(-scale, scale)), h * math.exp(rng.uniform(-scale, scale))
    return (cx - sw / 2, cy - sh / 2, cx + sw / 2, cy + sh / 2)


# =====================================================================  stage 1
def collect_identity_embeddings(sequences, embedder, frames_per_seq=16, jitters=2, max_side=960, seed=0,
                                batch=32, log=print) -> dict:
    """Return {'emb','seq','cat','frame'} arrays for the given Sequence objects."""
    rng = np.random.default_rng(seed)
    embs, seq_ids, cats, frames = [], [], [], []
    seq_names, cat_names = [], []
    for seq in sequences:
        vis = np.nonzero(seq.visible)[0]
        if len(vis) < 2:
            continue
        pick = vis[np.linspace(0, len(vis) - 1, min(frames_per_seq, len(vis))).astype(int)]
        crops, meta = [], []
        for f in pick:
            frame, s = _scale_frame(seq.frames.read(int(f)), max_side)
            b = np.array(xywh_to_xyxy(seq.gt[f])) * s
            for j in range(jitters):
                box = tuple(b) if j == 0 else jitter_box(tuple(b), rng)
                try:
                    crops.append(crop_box(frame, box))
                    meta.append(int(f))
                except ValueError:
                    continue
        if not crops:
            continue
        if seq.name not in seq_names:
            seq_names.append(seq.name)
        if seq.category not in cat_names:
            cat_names.append(seq.category)
        for i in range(0, len(crops), batch):
            embs.append(np.asarray(embedder.embed(crops[i:i + batch]), np.float32))
        seq_ids += [seq_names.index(seq.name)] * len(crops)
        cats += [cat_names.index(seq.category)] * len(crops)
        frames += meta
        log(f"  embedded {seq.name}: {len(crops)} crops")
    return {"emb": np.concatenate(embs).astype(np.float16), "seq": np.array(seq_ids), "cat": np.array(cats),
            "frame": np.array(frames), "seq_names": np.array(seq_names), "cat_names": np.array(cat_names)}


def merge_embedding_files(paths, out_path):
    """Concatenate per-category .npz files (re-indexing sequences and categories)."""
    parts = [dict(np.load(p, allow_pickle=True)) for p in paths]
    seq_names, cat_names, out = [], [], {k: [] for k in ("emb", "seq", "cat", "frame")}
    for p in parts:
        so, co = len(seq_names), len(cat_names)
        seq_names += list(p["seq_names"]); cat_names += list(p["cat_names"])
        out["emb"].append(p["emb"]); out["frame"].append(p["frame"])
        out["seq"].append(p["seq"] + so); out["cat"].append(p["cat"] + co)
    merged = {k: np.concatenate(v) for k, v in out.items()}
    # categories may repeat across files -> re-map by name
    uniq = sorted(set(cat_names))
    merged["cat"] = np.array([uniq.index(cat_names[c]) for c in merged["cat"]])
    np.savez_compressed(out_path, **merged, seq_names=np.array(seq_names), cat_names=np.array(uniq))
    return out_path


# =====================================================================  stage 2
def split_sequences(seq: np.ndarray, cat: np.ndarray, val_fraction=0.15, seed=0):
    """Sequence-grouped split, stratified by category (every category keeps training sequences)."""
    rng = np.random.default_rng(seed)
    val = set()
    for c in np.unique(cat):
        s = np.unique(seq[cat == c])
        rng.shuffle(s)
        k = int(round(len(s) * val_fraction))
        if len(s) >= 3:
            val.update(s[:max(1, k)].tolist())
    val_mask = np.isin(seq, list(val))
    return ~val_mask, val_mask


def _batches(seq, cat, rng, n_cat=8, n_seq=4, n_per=4, steps=100):
    by_cat = {c: np.unique(seq[cat == c]) for c in np.unique(cat)}
    by_seq = {s: np.nonzero(seq == s)[0] for s in np.unique(seq)}
    cats = [c for c, s in by_cat.items() if len(s) >= 2] or list(by_cat)
    for _ in range(steps):
        idx = []
        for c in rng.choice(cats, size=min(n_cat, len(cats)), replace=False):
            seqs = by_cat[c]
            for s in rng.choice(seqs, size=min(n_seq, len(seqs)), replace=False):
                pool = by_seq[s]
                idx += rng.choice(pool, size=n_per, replace=len(pool) < n_per).tolist()
        yield np.array(idx)


def supcon_loss(z, labels, logit_scale):
    import torch
    sim = z @ z.T * logit_scale.exp().clamp(max=100)
    n = len(z)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    count = pos.sum(1).clamp(min=1)
    return -((log_prob * pos).sum(1) / count).mean()


def verification_pairs(seq, cat, rng, n_pos=20000, n_neg=20000):
    """Index pairs: positives (same instance), look-alike negatives (same category, other instance),
    other negatives (different category)."""
    by_seq = {s: np.nonzero(seq == s)[0] for s in np.unique(seq)}
    by_cat = {c: np.nonzero(cat == c)[0] for c in np.unique(cat)}
    pos, look, other = [], [], []
    seqs = [s for s, ix in by_seq.items() if len(ix) >= 2]
    for _ in range(n_pos):
        s = rng.choice(seqs)
        a, b = rng.choice(by_seq[s], 2, replace=False)
        pos.append((a, b))
    n = len(seq)
    tries = 0
    while len(look) < n_neg and tries < n_neg * 20:
        tries += 1
        a = rng.integers(n)
        cand = by_cat[cat[a]]
        b = rng.choice(cand)
        if seq[a] != seq[b]:
            look.append((a, b))
    while len(other) < n_neg:
        a, b = rng.integers(n), rng.integers(n)
        if cat[a] != cat[b]:
            other.append((a, b))
    return np.array(pos), np.array(look), np.array(other)


def verification_metrics(z, pairs):
    pos, look, other = pairs
    s = lambda P: (z[P[:, 0]] * z[P[:, 1]]).sum(1) if len(P) else np.zeros(0)  # noqa: E731
    sp, sl, so = s(pos), s(look), s(other)
    out = {}
    for name, sn in (("lookalike", sl), ("all", np.concatenate([sl, so]))):
        if len(sn) == 0:
            continue
        scores = np.concatenate([sp, sn]); labels = np.r_[np.ones(len(sp)), np.zeros(len(sn))]
        fpr, tpr, thr = roc_curve(scores, labels)
        out[f"auroc_{name}"] = auroc(scores, labels)
        out[f"tar@far1%_{name}"] = float(np.interp(0.01, fpr, tpr))
        out[f"tar@far0.1%_{name}"] = float(np.interp(0.001, fpr, tpr))
        fnr = 1 - tpr
        k = int(np.argmin(np.abs(fnr - fpr)))
        out[f"eer_{name}"] = float((fnr[k] + fpr[k]) / 2)
    out["mean_pos"], out["mean_lookalike"] = float(sp.mean()), float(sl.mean()) if len(sl) else float("nan")
    return out, {"pos": sp, "lookalike": sl, "other": so}


def train_identity_head(npz_path, out_dir, epochs=30, steps_per_epoch=200, lr=3e-4, weight_decay=0.05,
                        hidden=512, n_cat=8, n_seq=4, n_per=4, val_fraction=0.15, patience=6, seed=0,
                        device="cuda", log=print) -> dict:
    import torch
    _seed(seed)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(npz_path, allow_pickle=True)
    emb = data["emb"].astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    seq, cat = data["seq"], data["cat"]
    tr, va = split_sequences(seq, cat, val_fraction, seed)
    device = device if torch.cuda.is_available() or device == "cpu" else "cpu"
    rng = np.random.default_rng(seed)
    val_pairs = verification_pairs(seq[va], cat[va], np.random.default_rng(seed + 1),
                                   n_pos=min(20000, 50 * va.sum()), n_neg=min(20000, 50 * va.sum()))
    E_tr = torch.tensor(emb[tr], device=device)
    E_va = emb[va]
    y_tr = torch.tensor(seq[tr], device=device)
    head = IdentityHead(emb.shape[1], hidden).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
    raw_metrics, raw_scores = verification_metrics(E_va, val_pairs)
    log(f"raw SigLIP 2 (val): {json.dumps({k: round(v, 4) for k, v in raw_metrics.items()})}")
    history, best, best_state, bad = [], -1.0, None, 0
    seq_tr, cat_tr = seq[tr], cat[tr]
    for ep in range(epochs):
        head.train()
        losses = []
        for idx in _batches(seq_tr, cat_tr, rng, n_cat, n_seq, n_per, steps_per_epoch):
            z = head(E_tr[idx])
            loss = supcon_loss(z, y_tr[idx], head.logit_scale)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            losses.append(float(loss.detach()))
        head.eval()
        with torch.no_grad():
            Z = head(torch.tensor(E_va, device=device)).cpu().numpy()
        m, _ = verification_metrics(Z, val_pairs)
        history.append({"epoch": ep + 1, "loss": float(np.mean(losses)), **m, "alpha": float(head.alpha.detach())})
        log(f"epoch {ep + 1:3d} loss {np.mean(losses):.4f} val AUROC look-alike {m['auroc_lookalike']:.4f} "
            f"TAR@FAR1% {m['tar@far1%_lookalike']:.4f}")
        if m["auroc_lookalike"] > best + 1e-4:
            best, best_state, bad = m["auroc_lookalike"], copy.deepcopy(head.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        Z = head(torch.tensor(E_va, device=device)).cpu().numpy()
    final, trained_scores = verification_metrics(Z, val_pairs)
    head.cpu().save(out_dir / "identity_head.pt", {"val": final, "raw": raw_metrics})
    np.savez_compressed(out_dir / "identity_val_scores.npz",
                        raw_pos=raw_scores["pos"], raw_look=raw_scores["lookalike"], raw_other=raw_scores["other"],
                        head_pos=trained_scores["pos"], head_look=trained_scores["lookalike"],
                        head_other=trained_scores["other"])
    report = {"raw": raw_metrics, "trained": final, "history": history,
              "n_train_crops": int(tr.sum()), "n_val_crops": int(va.sum()),
              "n_train_sequences": int(len(np.unique(seq[tr]))), "n_val_sequences": int(len(np.unique(seq[va])))}
    (out_dir / "identity_head_report.json").write_text(json.dumps(report, indent=2))
    return report


# =====================================================================  stage 3
def collect_fusion_data(sequences, embedder, detector, cfg: Config, out_path, identity_head=None,
                        probes_per_seq=12, gaps_s=(0.0, 0.5, 1.0, 2.0, 4.0, 8.0), min_spacing=45,
                        max_side=960, seed=0, raw_out_path=None, log=print):
    """Write one CSV row per candidate per probe round (features + label + bookkeeping).

    With ``raw_out_path`` the same rounds are also scored with raw SigLIP 2 (no head),
    sharing detector calls, for the 'no identity head' ablation.
    """
    rng = np.random.default_rng(seed)
    scorer = CandidateScorer(cfg.apply({"fusion": {"mode": "heuristic"}}))
    stride = max(1, cfg.local.verify_every)
    fields = ["sequence", "category", "frame", "gap_s", "probe", "rank_in_round", "label", "iou",
              "target_visible", "heuristic_score"] + list(FEATURE_NAMES)
    outputs = [("head", identity_head, Path(out_path))]
    if raw_out_path is not None and identity_head is not None:
        outputs.append(("raw", None, Path(raw_out_path)))
    handles, writers = {}, {}
    for tag, _, path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        handles[tag] = gzip.open(path, "wt", newline="")
        writers[tag] = csv.DictWriter(handles[tag], fieldnames=fields)
        writers[tag].writeheader()
    n_rows = {tag: 0 for tag, _, _ in outputs}
    try:
        for seq in sequences:
            n = len(seq)
            if n < 60:
                continue
            frame0, s0 = _scale_frame(seq.frames.read(0), max_side)
            init_box = tuple(np.array(xywh_to_xyxy(seq.gt[0])) * s0)
            camera = CameraMotion()
            camera.update(frame0)
            ctx = {}
            for tag, head, _ in outputs:
                ident = IdentityModel(embedder, head, cfg.local.anchor_weight, cfg.local.gallery_size,
                                      cfg.local.trust_threshold)
                ident.initialize(frame0, init_box, "")
                memory = ObjectMemory(seq.fps, cfg.memory)
                memory.observe(frame0, 0, init_box, None, cam_offset=camera.offset, force=True)
                ctx[tag] = {"ident": ident, "memory": memory, "snap": {},
                            "distract": DistractorMemory(cfg.fusion.distractor_capacity)}
            cand = np.arange(60, n)
            probes = sorted(rng.choice(cand, size=min(probes_per_seq * 3, len(cand)), replace=False).tolist())
            chosen = []
            for p in probes:
                if not chosen or p - chosen[-1] >= min_spacing:
                    chosen.append(p)
            chosen = chosen[:probes_per_seq]
            gaps = {p: float(rng.choice(gaps_s)) for p in chosen}
            keep_frames = int(max(gaps_s) * seq.fps) + stride * 2
            probe_k = 0
            for i in range(1, (max(chosen) + 1) if chosen else 0):
                frame, s = _scale_frame(seq.frames.read(i), max_side)
                camera.update(frame)
                if i % stride == 0 and seq.visible[i]:
                    box = tuple(np.array(xywh_to_xyxy(seq.gt[i])) * s)
                    for c in ctx.values():
                        try:
                            sc, e = c["ident"].score(frame, [box])
                        except ValueError:
                            continue
                        c["ident"].update_trusted(e[0], float(sc[0]))
                        c["memory"].observe(frame, i, box, None, float(sc[0]), camera.offset,
                                            trust_threshold=cfg.local.trust_threshold)
                        c["snap"][i] = (copy.deepcopy(c["memory"]), list(c["ident"].gallery))
                        for k in sorted(c["snap"])[:-1]:          # always keep the latest snapshot
                            if k < i - keep_frames:
                                del c["snap"][k]
                if i not in gaps:
                    continue
                target_t = i - int(round(gaps[i] * seq.fps))
                dets = None
                gt_box = tuple(np.array(xywh_to_xyxy(seq.gt[i])) * s)
                wrote = False
                for tag, c in ctx.items():
                    keys = [k for k in c["snap"] if k <= target_t]
                    if not keys:
                        continue
                    if dets is None:
                        dets = _nms(detector.detect(frame, ctx["head"]["ident"].label),
                                    cfg.search.nms_iou, cfg.search.top_k)
                    if not dets:
                        break
                    mem_snap, gal_snap = c["snap"][max(keys)]
                    ident = c["ident"]
                    saved = ident.gallery
                    ident.gallery = gal_snap
                    boxes = [b for b, _ in dets]
                    sims, embs = ident.score(frame, boxes)
                    negs = c["distract"].similarity(embs)
                    cands = [Candidate(b, sc_, float(si), negative_score=float(ng))
                             for (b, sc_), si, ng in zip(dets, sims, negs)]
                    emb_of = {cd.bbox: e for cd, e in zip(cands, embs)}
                    ranked, _ = scorer.score(frame, cands, mem_snap, i, camera)
                    for r, cd in enumerate(ranked):
                        iou = iou_xyxy(cd.bbox, gt_box) if seq.visible[i] else 0.0
                        label = 1 if iou >= 0.5 else 0 if iou <= 0.3 else -1
                        if label < 0:
                            continue
                        row = {"sequence": seq.name, "category": seq.category, "frame": i, "gap_s": gaps[i],
                               "probe": probe_k, "rank_in_round": r, "label": label, "iou": round(iou, 4),
                               "target_visible": int(seq.visible[i]), "heuristic_score": round(cd.rank_score, 6)}
                        row.update({k: round(v, 6) for k, v in cd.features.items()})
                        writers[tag].writerow(row)
                        n_rows[tag] += 1
                        wrote = True
                        # online hard-negative mining, as the tracker does with runner-ups / failed re-inits
                        if label == 0 and cd.identity_score >= cfg.fusion.runner_up_min_similarity:
                            c["distract"].add(emb_of[cd.bbox], "runner_up")
                    ident.gallery = saved
                probe_k += int(wrote)
            log(f"  {seq.name}: {probe_k} probe rounds")
    finally:
        for h in handles.values():
            h.close()
    return {"rows": n_rows, "paths": {tag: str(p) for tag, _, p in outputs}}


def read_rows(path) -> list[dict]:
    with gzip.open(path, "rt") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            if k not in ("sequence", "category"):
                r[k] = float(v)
    return rows


# =====================================================================  stage 4
def _fit(model, X, y, Xv, yv, epochs=300, lr=1e-2, weight_decay=1e-4, device="cpu"):
    import torch
    model = model.to(device)
    X, y = torch.tensor(X, device=device), torch.tensor(y, dtype=torch.float32, device=device)
    pos_w = torch.tensor([(len(y) - y.sum().item()) / max(1.0, y.sum().item())], device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    Xv_t = torch.tensor(Xv, device=device)
    yv_t = torch.tensor(yv, dtype=torch.float32, device=device)
    best, best_state, curve = 1e9, None, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), device=device)
        for i in range(0, len(X), 1024):
            b = perm[i:i + 1024]
            loss = loss_fn(model.logits(X[b]), y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(torch.nn.functional.binary_cross_entropy_with_logits(model.logits(Xv_t), yv_t))
        curve.append(vl)
        if vl < best - 1e-5:
            best, best_state = vl, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.cpu().eval(), curve


def fit_temperature(model, Xv, yv):
    import torch
    with torch.no_grad():
        logits = model.logits(torch.tensor(Xv)).double()
    y = torch.tensor(yv, dtype=torch.float64)
    best_t, best = 1.0, 1e9
    for t in np.exp(np.linspace(np.log(0.25), np.log(8.0), 200)):
        nll = float(torch.nn.functional.binary_cross_entropy_with_logits(logits / t, y))
        if nll < best:
            best, best_t = nll, float(t)
    model.temperature.fill_(best_t)
    return best_t


def _binary_report(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    s01 = np.clip(scores, 0, 1)
    order = np.argsort(-scores)
    tp = np.cumsum(labels[order]); ap = float((tp / np.arange(1, len(labels) + 1))[labels[order] == 1].mean()) if labels.any() else float("nan")
    return {"auroc": auroc(scores, labels), "average_precision": ap, "ece": ece(s01, labels),
            "brier": float(np.mean((s01 - labels) ** 2)), "n": int(len(labels)), "positives": int(labels.sum())}


FEATURE_GROUPS = {
    "appearance": ("app_sim", "app_rel", "app_gap_next", "app_minus_neg"),
    "motion": ("motion_cue", "motion_maha", "cam_response", "cam_shift"),
    "geometry": ("geometry_cue",),
    "color": ("color_cue",),
    "distractor": ("neg_sim", "app_minus_neg"),
}


def knockout(group: str) -> tuple:
    drop = set(FEATURE_GROUPS[group])
    return tuple(f for f in FEATURE_NAMES if f not in drop)


def train_fusion(rows_path, out_dir, val_fraction=0.2, seed=0, device="cpu", log=print,
                 feature_names=FEATURE_NAMES, tag="fusion") -> dict:
    _seed(seed)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_rows(rows_path)
    seqs = sorted({r["sequence"] for r in rows})
    rng = np.random.default_rng(seed)
    rng.shuffle(seqs)
    n_val = max(1, int(round(len(seqs) * val_fraction)))
    val_seqs = set(seqs[:n_val])
    tr = [r for r in rows if r["sequence"] not in val_seqs]
    va = [r for r in rows if r["sequence"] in val_seqs]
    X, y = features_matrix(tr, feature_names), np.array([r["label"] for r in tr], np.float32)
    Xv, yv = features_matrix(va, feature_names), np.array([r["label"] for r in va], np.float32)
    mean, std = X.mean(0), X.std(0) + 1e-6
    results, models = {}, {}
    for kind in ("logistic", "mlp"):
        m = FusionModel(feature_names, kind)
        m.mean.copy_(__import__("torch").tensor(mean)); m.std.copy_(__import__("torch").tensor(std))
        m, curve = _fit(m, X, y, Xv, yv, device=device)
        t = fit_temperature(m, Xv, yv)
        p = m.predict(va)
        results[kind] = {**_binary_report(p, yv), "temperature": t, "val_loss_curve": curve}
        models[kind] = m
        log(f"{kind}: val AUROC {results[kind]['auroc']:.4f} AP {results[kind]['average_precision']:.4f} "
            f"ECE {results[kind]['ece']:.4f} (T={t:.2f})")
    results["heuristic_model5"] = _binary_report([r["heuristic_score"] for r in va], yv)
    results["appearance_only"] = _binary_report([r["app_sim"] for r in va], yv)
    best = min(("logistic", "mlp"), key=lambda k: results[k]["brier"])
    models[best].save(out_dir / f"{tag}.pt", {"val": {k: v for k, v in results[best].items() if k != "val_loss_curve"}})
    for kind, m in models.items():
        m.save(out_dir / f"{tag}_{kind}.pt")
    # coefficients of the logistic model = interpretable cue importance (standardised features)
    lin = models["logistic"].net
    coef = dict(zip(feature_names, lin.weight.detach().numpy().ravel().round(4).tolist()))
    # round-level data for calibration of the acceptance rule (val sequences only)
    rounds = {}
    pv = models[best].predict(va)
    for r, p in zip(va, pv):
        rounds.setdefault((r["sequence"], r["probe"]), []).append((p, r["label"]))
    report = {"selected": best, "results": results, "logistic_coefficients": coef,
              "n_train_rows": len(tr), "n_val_rows": len(va), "val_sequences": sorted(val_seqs)}
    report["feature_names"] = list(feature_names)
    (out_dir / f"{tag}_report.json").write_text(json.dumps(report, indent=2, default=float))
    if tag != "fusion":
        return report
    np.savez_compressed(out_dir / "fusion_val_predictions.npz", y=yv, learned=pv,
                        heuristic=np.array([r["heuristic_score"] for r in va]),
                        appearance=np.array([r["app_sim"] for r in va]))
    _save_rounds(out_dir / "fusion_val_rounds.json", rounds)
    return report


def _save_rounds(path, rounds):
    out = []
    for key, items in rounds.items():
        items = sorted(items, key=lambda x: -x[0])
        out.append({"top": float(items[0][0]), "second": float(items[1][0]) if len(items) > 1 else 0.0,
                    "top_label": int(items[0][1]), "any_positive": int(any(l for _, l in items))})
    Path(path).write_text(json.dumps(out))


# =====================================================================  stage 5
def calibrate(identity_scores_npz, fusion_rounds_json, out_path, use_head=True, target_precision=0.95,
              keep_rate=0.975, trust_fpr=0.01) -> dict:
    """Derive operating thresholds from validation data (no test data involved)."""
    d = np.load(identity_scores_npz)
    pre = "head" if use_head else "raw"
    pos, look, other = d[f"{pre}_pos"], d[f"{pre}_look"], d[f"{pre}_other"]
    neg = np.concatenate([look, other])
    loss_thr = float(np.quantile(pos, 1 - keep_rate))                    # keep 97.5% of true-target checks
    cand = np.sort(np.unique(np.concatenate([pos, neg])))
    fpr = np.array([(neg >= t).mean() for t in cand])
    ok = cand[fpr <= trust_fpr]
    trust_thr = float(max(ok.min(), loss_thr + 0.01)) if len(ok) else float(loss_thr + 0.1)
    rounds = json.loads(Path(fusion_rounds_json).read_text())
    top = np.array([r["top"] for r in rounds]); sec = np.array([r["second"] for r in rounds])
    lab = np.array([r["top_label"] for r in rounds])
    best = None
    for t in np.linspace(0.3, 0.99, 70):
        for m in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
            acc = (top >= t) & ((top - sec) >= m)
            if acc.sum() < 10:
                continue
            prec, cov = lab[acc].mean(), acc.mean()
            if prec >= target_precision and (best is None or cov > best[2]):
                best = (float(t), float(m), float(cov), float(prec))
    if best is None:  # fall back to the most precise operating point
        t = float(np.quantile(top, 0.9)); best = (t, 0.1, float((top >= t).mean()), float(lab[top >= t].mean()) if (top >= t).any() else float("nan"))
    cov_curve, risk_curve, aurc = risk_coverage(top, lab)
    cal = {"local.loss_threshold": round(loss_thr, 4), "local.trust_threshold": round(trust_thr, 4),
           "decision.min_appearance": round(loss_thr, 4), "decision.accept_probability": round(best[0], 4),
           "decision.probability_margin": round(best[1], 4),
           "_diagnostics": {"identity_space": pre, "target_precision": target_precision,
                            "selected_coverage": best[2], "selected_precision": best[3], "aurc_val": aurc,
                            "positive_scores_mean": float(pos.mean()), "lookalike_scores_mean": float(look.mean()),
                            "trust_fpr": float((neg >= trust_thr).mean()),
                            "loss_keep_rate": float((pos >= loss_thr).mean())}}
    Path(out_path).write_text(json.dumps(cal, indent=2))
    return cal


def apply_calibration(cfg: Config, calibration_path) -> Config:
    cal = json.loads(Path(calibration_path).read_text())
    return cfg.apply({k: v for k, v in cal.items() if not k.startswith("_")})
