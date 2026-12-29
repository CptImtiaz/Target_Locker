"""Compare SAM 2 speed and boxes in the number format chosen for this GPU with bfloat16, on one video.

    python scripts/precision_check.py --data-root /content/tl/data/lasot --out .../precision.json

Exits with an error if the chosen format gives different boxes, so no benchmark runs on a bad setting.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="LaSOT test videos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--min-iou", type=float, default=0.9)
    args = ap.parse_args()
    import torch
    from target_locker.backends import SAM2Segmenter
    cfg = base_config(str(REPO / "configs" / "default.yaml"), [])
    ds = data.get_dataset("lasot", args.data_root)
    seq = ds.load(data.mini_protocol(ds.names, 1)[0])
    n = min(args.frames, len(seq))
    seg = SAM2Segmenter(cfg, REPO)
    chosen, boxes, fps = seg.dtype, {}, {}
    for dtype in dict.fromkeys((chosen, torch.bfloat16)):
        seg.dtype = seg.predictor.memory_dtype = dtype
        out, t0 = [], 0.0
        for i in range(n):
            frame, scale = _scale(seq.frames.read(i), cfg.runtime.max_side)
            if i == 10:                                   # the first frames include warm-up
                torch.cuda.synchronize(); t0 = time.perf_counter()
            if i == 0:
                x, y, w, h = seq.gt[0]
                out.append(mask_box(seg.start(frame, bbox=np.array([x, y, x + w, y + h]) * scale)))
            else:
                out.append(mask_box(seg.track(frame)))
        torch.cuda.synchronize()
        seg.stop()
        boxes[str(dtype)], fps[str(dtype)] = out, round((n - 10) / (time.perf_counter() - t0), 2)
    ious = [box_iou(a, b) for a, b in zip(boxes[str(chosen)], boxes[str(torch.bfloat16)])]
    res = {"gpu": torch.cuda.get_device_name(0), "dtype": str(chosen), "video": seq.name, "frames": n, "fps": fps,
           "mean_box_iou": round(float(np.mean(ious)), 4), "min_box_iou": round(float(np.min(ious)), 4)}
    print(json.dumps(res, indent=1))
    if res["mean_box_iou"] < args.min_iou:
        raise SystemExit("the two number formats give different boxes: do not run the benchmark, report this output")
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
