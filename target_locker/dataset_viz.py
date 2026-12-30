"""Dataset statistics and example visualisations for the paper's 'Datasets' section.

Statistics need only the annotations (cached by report.gt_cache); the example
figure also reads a few frames.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .metrics import _runs
from . import plots

ATTRS = ("FOC", "OV", "SV", "ARC", "FM", "LR", "LONG", "LONG_ABS")


def _absence_events(absent, min_len=10):
    return [e - s for s, e in _runs(absent) if e - s >= min_len]


def dataset_stats(gt: dict) -> dict:
    """gt: name -> {'gt','absent','attributes','category',...} (report.gt_cache)."""
    lengths = np.array([len(v["gt"]) for v in gt.values()])
    absent = np.concatenate([v["absent"] for v in gt.values()])
    events = [d for v in gt.values() for d in _absence_events(v["absent"])]
    sizes = np.concatenate([np.sqrt(v["gt"][~v["absent"] & (v["gt"][:, 2] > 0), 2] *
                                    v["gt"][~v["absent"] & (v["gt"][:, 2] > 0), 3]) for v in gt.values()])
    return {
        "videos": len(gt), "categories": len({v["category"] for v in gt.values()}),
        "frames": int(lengths.sum()), "mean_length": float(lengths.mean()), "median_length": float(np.median(lengths)),
        "min_length": int(lengths.min()), "max_length": int(lengths.max()),
        "absent_frames_pct": 100.0 * float(absent.mean()),
        "videos_with_absence": int(sum(v["absent"].any() for v in gt.values())),
        "absence_events": len(events), "long_absence_events": int(sum(d >= 100 for d in events)),
        "median_absence_frames": float(np.median(events)) if events else 0.0,
        "median_box_size_px": float(np.median(sizes)) if len(sizes) else 0.0,
        "attributes": {a: int(sum(bool(v["attributes"].get(a)) for v in gt.values())) for a in ATTRS},
    }


def stats_table(stats: dict[str, dict], out_dir):
    from .report import write_table
    rows = [("videos", "Videos"), ("categories", "Categories"), ("frames", "Frames"),
            ("mean_length", "Mean length (frames)"), ("median_length", "Median length"),
            ("absent_frames_pct", "Target-absent frames (%)"), ("videos_with_absence", "Videos with absence"),
            ("absence_events", "Absence events (>=10 fr)"), ("long_absence_events", "Long absences (>=100 fr)"),
            ("median_absence_frames", "Median absence (frames)"), ("median_box_size_px", "Median box size (sqrt area, px)")]
    rows += [(f"attr_{a}", f"Videos with {a}") for a in ATTRS]
    table = []
    for key, label in rows:
        r = {"statistic": label}
        for ds, s in stats.items():
            v = s["attributes"][key[5:]] if key.startswith("attr_") else s[key]
            r[ds] = f"{v:,.1f}" if isinstance(v, float) else f"{v:,}"
        table.append(r)
    cols = [("statistic", "Statistic", None, False)] + [(ds, ds, None, False) for ds in stats]
    return write_table(table, cols, Path(out_dir) / "dataset_statistics", "Dataset statistics")


def distribution_figure(gts: dict[str, dict], out_dir):
    plt = plots._plt()
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.6))
    for j, (ds, gt) in enumerate(gts.items()):
        lengths = [len(v["gt"]) for v in gt.values()]
        events = [d for v in gt.values() for d in _absence_events(v["absent"])]
        sizes = np.concatenate([np.sqrt(np.clip(v["gt"][~v["absent"], 2] * v["gt"][~v["absent"], 3], 1, None))
                                for v in gt.values()])
        kw = dict(color=plots.PALETTE[j], linewidth=1.6, histtype="step", density=True, label=ds)
        axes[0].hist(lengths, bins=20, **kw)
        if events:
            axes[1].hist(np.log10(events), bins=20, **kw)
        axes[2].hist(sizes, bins=40, range=(0, np.percentile(sizes, 99)), **kw)
    axes[0].set_xlabel("Video length (frames)"); axes[0].set_ylabel("Density")
    axes[1].set_xlabel("Absence duration (log10 frames)")
    axes[2].set_xlabel("Target size (sqrt of box area, px)")
    axes[2].legend(fontsize=7, loc="upper right")
    plots._save(fig, Path(out_dir) / "dataset_distributions")


def attribute_figure(stats: dict[str, dict], out_dir):
    plt = plots._plt()
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    width = 0.8 / max(1, len(stats))
    for j, (ds, s) in enumerate(stats.items()):
        pct = [100 * s["attributes"][a] / s["videos"] for a in ATTRS]
        ax.bar(np.arange(len(ATTRS)) + j * width - 0.4 + width / 2, pct, width=width * 0.92,
               color=plots.PALETTE[j], edgecolor="white", label=ds)
    ax.set_xticks(range(len(ATTRS))); ax.set_xticklabels(ATTRS, fontsize=7)
    ax.set_ylabel("Videos with attribute (%)"); ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7)
    plots._save(fig, Path(out_dir) / "dataset_attributes")


def visibility_timelines(gt: dict, out_dir, name, n=12):
    """One strip per video: grey = visible, orange = target absent."""
    plt = plots._plt()
    names = sorted(gt, key=lambda k: -gt[k]["absent"].mean())[:n]
    fig, ax = plt.subplots(figsize=(6.4, 0.22 * len(names) + 0.7))
    for i, k in enumerate(names):
        a = gt[k]["absent"]
        L = len(a)
        ax.barh(i, 1.0, left=0, height=0.7, color="#d9d9d9")
        for s, e in _runs(a):
            ax.barh(i, (e - s) / L, left=s / L, height=0.7, color=plots.PALETTE[1])
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=6.5)
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("Position in video (fraction)")
    ax.grid(False)
    ax.set_title(f"{name}: target absent (orange) per video", fontsize=8)
    plots._save(fig, Path(out_dir) / f"{name}_visibility_timelines")


def example_frames(dataset, out_dir, name, n_videos=4, frames_per_video=4, max_side=360):
    """Grid of frames with the ground-truth box; prefers videos that contain an absence."""
    plt = plots._plt()
    with_abs, without = [], []
    for vname in dataset.names:
        try:
            seq = dataset.load(vname)
        except FileNotFoundError:
            continue
        (with_abs if seq.absent.any() else without).append(seq)
        if len(with_abs) >= n_videos:
            break
    chosen = (with_abs + without)[:n_videos]
    if not chosen:
        return None
    fig, axes = plt.subplots(len(chosen), frames_per_video, figsize=(2.1 * frames_per_video, 1.45 * len(chosen)))
    axes = np.atleast_2d(axes)
    for r, seq in enumerate(chosen):
        abs_idx = np.nonzero(seq.absent)[0]
        k = frames_per_video - (1 if len(abs_idx) else 0)           # reserve one slot for an absent frame
        vis = np.nonzero(seq.visible)[0]
        idx = list(vis[np.linspace(0, len(vis) - 1, k).astype(int)]) if len(vis) else list(np.linspace(0, len(seq) - 1, k).astype(int))
        if len(abs_idx):
            idx.append(int(abs_idx[len(abs_idx) // 2]))
        idx = sorted(idx)
        for c, f in enumerate(idx[:frames_per_video]):
            img = seq.frames.read(f)
            s = min(1.0, max_side / max(img.shape[:2]))
            img = cv2.resize(img, None, fx=s, fy=s)
            x, y, w, h = seq.gt[f] * s
            absent = bool(seq.absent[f])
            if not absent and w > 0:
                cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), (40, 235, 100), 2)
            ax = axes[r, c]
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(f"#{f + 1}" + ("  (absent)" if absent else ""), fontsize=6.5,
                         color=plots.PALETTE[1] if absent else plots.TEXT)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if c == 0:
                ax.set_ylabel(seq.name, fontsize=7)
    fig.suptitle(f"{name}: example frames with ground truth", fontsize=8)
    plots._save(fig, Path(out_dir) / f"{name}_examples")
    return [s.name for s in chosen]


# ------------------------------------------------------- preprocessing steps
SAM2_SIZE, SAM2_MEAN, SAM2_STD = 1024, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DINO_SHORT, DINO_LONG = 800, 1333
SIGLIP_SIZE, SIGLIP_MEAN, SIGLIP_STD = 224, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)


def _norm_range(img_rgb01, mean, std):
    x = (img_rgb01 - np.array(mean)) / np.array(std)
    return float(x.min()), float(x.max())


def preprocessing_figure(seq, out_dir, name, frame_index=None, max_side=960, pad=0.12, seed=0):
    """Every preprocessing step applied to one frame, from disk to each model's input,
    plus how the absence labels and the scored-frame mask are built."""
    from .identity import crop_box
    from .training import jitter_box
    plt = plots._plt()
    vis = np.nonzero(seq.visible)[0]
    f = int(frame_index if frame_index is not None else vis[len(vis) // 3])
    raw = seq.frames.read(f)
    H, W = raw.shape[:2]
    x, y, w, h = seq.gt[f]
    box = (x, y, x + w, y + h)

    s = min(1.0, max_side / max(H, W))
    small = cv2.resize(raw, (int(round(W * s)), int(round(H * s))), interpolation=cv2.INTER_AREA) if s < 1 else raw.copy()
    sbox = tuple(v * s for v in box)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    sam = cv2.resize(rgb, (SAM2_SIZE, SAM2_SIZE)) / 255.0
    ds = min(DINO_SHORT / min(small.shape[:2]), DINO_LONG / max(small.shape[:2]))
    dino = cv2.resize(rgb, (int(round(small.shape[1] * ds)), int(round(small.shape[0] * ds))))
    crop = crop_box(small, sbox, pad)
    sig = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (SIGLIP_SIZE, SIGLIP_SIZE), interpolation=cv2.INTER_CUBIC) / 255.0
    rng = np.random.default_rng(seed)
    jit = [crop_box(small, jitter_box(sbox, rng), pad) for _ in range(4)]

    def draw(img_bgr, b, color=(40, 235, 100), thick=2):
        out = img_bgr.copy()
        cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), color, thick)
        return out

    fig = plt.figure(figsize=(10.0, 7.4))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.5], hspace=0.62, wspace=0.12)
    panels = [
        (draw(raw, box, thick=max(2, int(3 / max(s, 0.3)))), f"1  Original frame #{f + 1}\n{W}x{H}, decoded as BGR\ngreen = ground-truth box", True),
        (draw(small, sbox), f"2  Resize: long side <= {max_side}\nscale {s:.3f} -> {small.shape[1]}x{small.shape[0]}\n(outputs scaled back for scoring)", True),
        (small, "3  BGR shown as RGB = what the prototype\nfed SAM2 (bug, colours swapped)\nfixed: now converted to RGB", False),
        ((sam * 255).astype(np.uint8), f"4  SAM2.1 input: {SAM2_SIZE}x{SAM2_SIZE}\n(stretched, not aspect-preserving)\n"
                                         f"ImageNet norm -> range [{_norm_range(sam, SAM2_MEAN, SAM2_STD)[0]:.1f}, {_norm_range(sam, SAM2_MEAN, SAM2_STD)[1]:.1f}]", False),
        (dino, f"5  Grounding DINO input\nshort side {DINO_SHORT}, long <= {DINO_LONG}\n-> {dino.shape[1]}x{dino.shape[0]}, ImageNet norm", False),
        (draw(small, sbox, (10, 180, 255), 2), f"6  Identity crop\norange = box, blue dashed =\nbox + {int(pad * 100)}% padding (the crop)", True),
        ((sig * 255).astype(np.uint8), f"7  SigLIP 2 input\n{SIGLIP_SIZE}x{SIGLIP_SIZE}, mean/std 0.5\n-> range [{_norm_range(sig, SIGLIP_MEAN, SIGLIP_STD)[0]:.1f}, {_norm_range(sig, SIGLIP_MEAN, SIGLIP_STD)[1]:.1f}]", False),
    ]
    for k, (img, title, is_bgr) in enumerate(panels):
        ax = fig.add_subplot(gs[k // 4, k % 4])
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if is_bgr else img)
        if k == 5:   # show padded crop extent
            cx1, cy1, cx2, cy2 = sbox
            dx, dy = (cx2 - cx1) * pad, (cy2 - cy1) * pad
            ax.add_patch(plt.Rectangle((cx1 - dx, cy1 - dy), cx2 - cx1 + 2 * dx, cy2 - cy1 + 2 * dy,
                                       fill=False, edgecolor=plots.PALETTE[0], linewidth=1.5, linestyle="--"))
            ax.set_xlim(max(0, cx1 - 3 * (cx2 - cx1)), min(small.shape[1], cx2 + 3 * (cx2 - cx1)))
            ax.set_ylim(min(small.shape[0], cy2 + 3 * (cy2 - cy1)), max(0, cy1 - 3 * (cy2 - cy1)))
        ax.set_title(title, fontsize=6.8, color=plots.PALETTE[7] if k == 2 else plots.TEXT)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    sub = gs[1, 3].subgridspec(2, 2, wspace=0.05, hspace=0.05)
    for j, c in enumerate(jit):
        ax = fig.add_subplot(sub[j // 2, j % 2])
        ax.imshow(cv2.cvtColor(cv2.resize(c, (96, 96)), cv2.COLOR_BGR2RGB))
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        if j == 0:
            ax.set_title("8  Training only: jitter\n+-15% scale, +-10% shift", fontsize=6.8, loc="left")
    # labels: absence merging and scored frames
    ax = fig.add_subplot(gs[2, :])
    n = len(seq)
    occ = seq.full_occlusion if seq.full_occlusion is not None else np.zeros(n, bool)
    oov = seq.out_of_view if seq.out_of_view is not None else np.zeros(n, bool)
    valid = (seq.gt[:, 2] > 0) & (seq.gt[:, 3] > 0)
    scored = valid.copy(); scored[0] = False
    rows = [("full_occlusion.txt", occ, plots.PALETTE[1]), ("out_of_view.txt", oov, plots.PALETTE[3]),
            ("absent = occlusion OR out-of-view", seq.absent, plots.PALETTE[7]),
            ("scored frames (frame 1 = init)", scored, plots.PALETTE[0])]
    for i, (lab, m, col) in enumerate(rows):
        ax.barh(i, n, color="#eeeeee", height=0.7)
        for a, b in _runs(m):
            ax.barh(i, b - a, left=a, color=col, height=0.7)
    ax.axvline(f, color=plots.TEXT, linewidth=0.8, linestyle=":")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=6.8)
    ax.invert_yaxis(); ax.set_xlim(0, n); ax.set_xlabel("Frame"); ax.grid(False)
    ax.set_title(f"9  Annotation preprocessing for {seq.name} (dotted line = frame shown above)", fontsize=7.5, loc="left")
    fig.suptitle(f"Preprocessing pipeline, {name}: {seq.name}", fontsize=9)
    plots._save(fig, Path(out_dir) / f"{name}_preprocessing_{seq.name}")


def dataset_report(datasets: dict, gts: dict[str, dict], out_dir, examples=True, log=print) -> dict:
    out_dir = Path(out_dir)
    tdir, fdir = out_dir / "tables", out_dir / "figures"
    tdir.mkdir(parents=True, exist_ok=True); fdir.mkdir(parents=True, exist_ok=True)
    stats = {ds: dataset_stats(gt) for ds, gt in gts.items() if gt}
    md = stats_table(stats, tdir)
    distribution_figure(gts, fdir)
    attribute_figure(stats, fdir)
    for ds, gt in gts.items():
        visibility_timelines(gt, fdir, ds)
        if examples and ds in datasets:
            shown = example_frames(datasets[ds], fdir, ds)
            if shown:
                preprocessing_figure(datasets[ds].load(shown[0]), fdir, ds)
    log(md)
    return stats
