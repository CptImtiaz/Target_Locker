"""Compare SAM 2 speed and boxes with and without the fast attention kernel of this GPU, on one video.

    python scripts/precision_check.py --data-root /content/tl/data/lasot --out .../attention.json

Exits with an error, before any benchmark runs, if the boxes differ or SAM 2 is slower than --min-fps.
The result is then written to <out>.failed instead, with the time spent in each part of SAM 2.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from target_locker import data  # noqa: E402
from target_locker.experiments import REPO, base_config  # noqa: E402
from target_locker.runner import _scale  # noqa: E402


def box_iou(a, b):
    if a is None or b is None:
        return float(a is None and b is None)
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, w) * max(0.0, h)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / area) if area > 0 else 0.0


def mask_box(out):
    """xyxy box of the mask returned by the segmenter (None = empty mask)."""
    mask = np.asarray(out[0] if isinstance(out, tuple) else out).squeeze() > 0
    ys, xs = np.nonzero(mask)
    return None if not len(xs) else (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)


def part_times(seg, frames):
    """Mean seconds per frame in each part of SAM 2 (GPU synchronised around every part)."""
    import torch
    p, acc = seg.predictor, {}
    parts = {"preprocess": (p, "perpare_data"), "image_encoder": (p.image_encoder, "forward"),
             "memory_attention": (p.memory_attention, "forward"), "memory_encoder": (p.memory_encoder, "forward")}

    def timed(name, fn):
        def run(*a, **kw):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out = fn(*a, **kw)
            torch.cuda.synchronize(); acc[name] = acc.get(name, 0.0) + time.perf_counter() - t0
            return out
        return run
    for name, (obj, attr) in parts.items():
        setattr(obj, attr, timed(name, getattr(obj, attr)))
    t0 = time.perf_counter()
    for f in frames:
        seg.track(f)
    acc["total"] = time.perf_counter() - t0
    for obj, attr in parts.values():
        delattr(obj, attr)                                # back to the class methods
    return {k: round(v / len(frames), 4) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="folder of the dataset")
    ap.add_argument("--dataset", default="lasot")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--min-iou", type=float, default=0.9)
    ap.add_argument("--min-fps", type=float, default=5.0)
    args = ap.parse_args()
    import torch
    from target_locker.backends import SAM2Segmenter
    cfg = base_config(str(REPO / "configs" / "default.yaml"), [])
    ds = data.get_dataset(args.dataset, args.data_root)
    seq = ds.load(data.mini_protocol(ds.names, 1)[0])
    n = min(args.frames, len(seq))
    seg = SAM2Segmenter(cfg, REPO)
    from sam2.modeling.sam import transformer as attention
    current, boxes, fps, parts = attention.MEM_EFFICIENT_ON, {}, {}, {}
    frames = [_scale(seq.frames.read(i), cfg.runtime.max_side) for i in range(n)]
    for name, mem_efficient in (("current", current), ("before", attention.OLD_GPU)):
        attention.MEM_EFFICIENT_ON = mem_efficient
        out, t0 = [], 0.0
        for i, (frame, scale) in enumerate(frames):
            if i == 10:                                   # the first frames include warm-up
                torch.cuda.synchronize(); t0 = time.perf_counter()
            if i == 0:
                x, y, w, h = seq.gt[0]
                out.append(mask_box(seg.start(frame, bbox=np.array([x, y, x + w, y + h]) * scale)))
            else:
                out.append(mask_box(seg.track(frame)))
        torch.cuda.synchronize()
        boxes[name], fps[name] = out, round((n - 10) / (time.perf_counter() - t0), 2)
        parts[name] = part_times(seg, [f for f, _ in frames[-5:]])
        seg.stop()
    attention.MEM_EFFICIENT_ON = current
    ious = [box_iou(a, b) for a, b in zip(boxes["current"], boxes["before"])]
    res = {"gpu": torch.cuda.get_device_name(0), "dtype": str(seg.dtype), "video": seq.name, "frames": n, "fps": fps,
           "mean_box_iou": round(float(np.mean(ious)), 4), "min_box_iou": round(float(np.min(ious)), 4),
           "seconds_per_frame": parts}
    text = json.dumps(res, indent=1)
    print(text)
    problem = None
    if res["mean_box_iou"] < args.min_iou:
        problem = "the two attention kernels give different boxes"
    elif fps["current"] < args.min_fps:
        problem = f"SAM 2 runs at {fps['current']} fps, below {args.min_fps}"
    if problem:
        Path(args.out + ".failed").write_text(text)
        raise SystemExit(f"STOPPED: {problem}. Do not run the benchmark; report this output.")
    Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
