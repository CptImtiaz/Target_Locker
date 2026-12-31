"""Run published SAM 2.1-Tiny trackers (SAMURAI, DAM4SAM) with their own code on our videos.

Same start box, same videos, same SAM 2.1-Tiny weights and the same result files as our methods. Their tracking code is
used as published, at a fixed commit. Only the following is changed, none of it alters the method:
  * frames are read one at a time, and memory entries that the tracker can no longer select are released
    (videos of 10,000+ frames do not fit in memory otherwise);
  * PyTorch may choose the fastest attention kernel (the published setting falls back to the slowest one on a T4);
  * hole filling is off, as for SAM 2.1-T here (it needs a compiled extension);
  * two rectangle/mask helpers of vot-toolkit are replaced by the equivalents below (no extra packages to install).
Each tracker ships its own ``sam2`` package, so a process can run only one of them.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import traceback
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

RELEASE_EVERY = 32                                     # frames

CODE = {   # run folder name -> repository, commit, folders for sys.path
    "samurai_t": {"repo": "https://github.com/yangchris11/samurai.git",
                  "commit": "76ba195984892b0d1e3db5d9c9f90bb62175680a", "paths": ["sam2"]},
    "dam4sam_t": {"repo": "https://github.com/jovanavidenovic/DAM4SAM.git",
                  "commit": "aad389b85c224bd408da8923e8fcb96410cf7e30", "paths": ["."]},
}


def download(name: str, code_dir) -> Path:
    """Get the published code at the fixed commit (once)."""
    src, dst = CODE[name], Path(code_dir) / name
    if not (dst / ".complete").exists():
        dst.mkdir(parents=True, exist_ok=True)
        for cmd in (["init", "-q"], ["fetch", "-q", "--depth", "1", src["repo"], src["commit"]],
                    ["checkout", "-q", "-f", "FETCH_HEAD"]):
            subprocess.run(["git", "-C", str(dst), *cmd], check=True)
        (dst / ".complete").write_text(src["commit"])
    return dst


# ------------------------------------------------------ memory entries that can still be used
def release_samurai(state, t, recent=32, valid=16, thresholds=(0.5, 0.0, 0.0)):
    """SAMURAI attends to the newest valid frames (at most 15 are looked up) and the last 15 object pointers.

    Older frames keep only their three scores, which the look-up still reads."""
    outs = state["output_dict"]["non_cond_frame_outputs"]
    n = 0
    for i in sorted((i for i, o in outs.items() if "maskmem_features" in o), reverse=True):
        o = outs[i]
        scores = {k: None if o.get(k) is None else o[k].detach().float().cpu()
                  for k in ("best_iou_score", "object_score_logits", "kf_score")}
        ok = all(s is None or s.item() > lim for s, lim in zip(scores.values(), thresholds))
        n += ok
        if i <= t - recent and (not ok or n > valid):
            outs[i] = scores
            for per in state["output_dict_per_obj"].values():
                per["non_cond_frame_outputs"].pop(i, None)


def release_dam4sam(state, t, stride, recent=32, visible=12):
    """DAM4SAM attends to the newest frame with a visible target, then to visible frames at multiples of ``stride``
    (at most 6 in total), the last 15 object pointers and its distractor memory (kept elsewhere, not touched)."""
    outs = state["output_dict"]["non_cond_frame_outputs"]
    n_any = n_stride = 0
    for i in sorted(outs, reverse=True):
        seen = outs[i]["n_pixels_pos"] >= 1
        n_any += seen
        n_stride += seen and i % stride == 0
        if i <= t - recent and not (seen and (n_any <= visible or (i % stride == 0 and n_stride <= visible))):
            del outs[i]
            for per in state["output_dict_per_obj"].values():
                per["non_cond_frame_outputs"].pop(i, None)


# ------------------------------------------------------ the two vot-toolkit helpers DAM4SAM uses (version 0.7.1)
class Mask:
    def __init__(self, mask):
        self.mask = (np.asarray(mask) > 0).astype(np.uint8)

    def convert(self, _rectangle):
        ys, xs = np.flatnonzero(self.mask.any(1)), np.flatnonzero(self.mask.any(0))
        if not len(xs):
            return (0, 0, 0, 0)
        return (int(xs[0]), int(ys[0]), int(xs[-1] - xs[0]), int(ys[-1] - ys[0]))    # without "+ 1", as in 0.7.1

    def rasterize(self, bounds):
        return self.mask[bounds[1]:bounds[3] + 1, bounds[0]:bounds[2] + 1].copy()


def calculate_overlaps(first, second):
    """Pixel overlap of integer x, y, w, h rectangles."""
    out = []
    for (ax, ay, aw, ah), (bx, by, bw, bh) in zip(first, second):
        x1, y1, x2, y2 = min(ax, bx), min(ay, by), max(ax + aw, bx + bw) - 1, max(ay + ah, by + bh) - 1
        if x1 >= x2 or y1 >= y2:                       # two boxes this small count as identical there
            out.append(1.0)
            continue
        inter = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))
        union = aw * ah + bw * bh - inter
        out.append(inter / union if union else 0.0)
    return out


def _vot_modules():
    mods = {n: types.ModuleType(n) for n in ("vot", "vot.region", "vot.region.raster", "vot.region.shapes")}
    mods["vot.region"].RegionType = types.SimpleNamespace(RECTANGLE="rectangle", SPECIAL="special")
    mods["vot.region.raster"].calculate_overlaps = calculate_overlaps
    mods["vot.region.shapes"].Mask = Mask
    sys.modules.update(mods)


# ------------------------------------------------------ frames
class Frames:
    """RGB frames in order; the next one is decoded in the background. ``waited``: seconds spent waiting for files."""

    def __init__(self, reader, n):
        self.reader, self.n, self.waited = reader, n, 0.0
        self.pool, self.next = ThreadPoolExecutor(1), {}

    def __len__(self):
        return self.n

    def _read(self, i):
        return cv2.cvtColor(self.reader.read(i), cv2.COLOR_BGR2RGB)

    def rgb(self, i):
        t0 = time.perf_counter()
        job = self.next.pop(i, None)
        img = job.result() if job else self._read(i)
        self.next = {i + 1: self.pool.submit(self._read, i + 1)} if i + 1 < self.n else {}
        self.waited += time.perf_counter() - t0
        return img

    def close(self):
        self.pool.shutdown(wait=True)


class NormalisedFrames(Frames):
    """What SAMURAI's own video loader returns for frame i: 1024 x 1024, ImageNet mean/std."""

    def __init__(self, reader, n, size, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        super().__init__(reader, n)
        self.size, self.mean, self.std = size, mean, std

    def __getitem__(self, i):
        import torch
        from PIL import Image
        img = np.array(Image.fromarray(self.rgb(i)).resize((self.size, self.size)))
        x = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return (x - torch.tensor(self.mean)[:, None, None]) / torch.tensor(self.std)[:, None, None]


# ------------------------------------------------------ trackers: yield mask logits (H, W) for frame 0, 1, 2, ...
def _prepare_import(name, code_dir):
    if "sam2" in sys.modules:
        raise RuntimeError("another sam2 package is already loaded: run each external tracker in its own process")
    root = Path(code_dir) / name
    sys.path[:0] = [str(root / p) for p in CODE[name]["paths"]]


def _fast_attention():
    import torch
    if not hasattr(torch.jit, "script"):               # removed in new PyTorch versions; only a speed-up there
        torch.jit.script = lambda module: module
    import sam2.modeling.sam.transformer as tr
    tr.ALLOW_ALL_KERNELS = True                        # a switch in the published code


class Samurai:
    box_extra = 0                                      # their boxes: width = x_max - x_min

    def __init__(self, code_dir, checkpoint, device="cuda"):
        _prepare_import("samurai_t", code_dir)
        import sam2.sam2_video_predictor as vp
        from sam2.build_sam import build_sam2_video_predictor
        _fast_attention()
        self.vp, self.release = vp, True
        self.build = lambda: build_sam2_video_predictor("configs/samurai/sam2.1_hiera_t.yaml", str(checkpoint), device=device)

    def run(self, reader, n, box):
        p = self.build()                               # a new one per video, as published (it holds the Kalman filter)
        p.fill_hole_area = 0
        limits = (p.memory_bank_iou_threshold, p.memory_bank_obj_score_threshold, p.memory_bank_kf_score_threshold)
        frames = self.frames = NormalisedFrames(reader, n, p.image_size)
        h, w = frames.rgb(0).shape[:2]
        self.vp.load_video_frames = lambda **_: (frames, h, w)
        state = p.init_state("")
        x, y, bw, bh = box
        p.add_new_points_or_box(state, box=np.array([x, y, x + bw, y + bh], np.float32), frame_idx=0, obj_id=0)
        for t, _, logits in p.propagate_in_video(state):
            if self.release and t % RELEASE_EVERY == 0:
                release_samurai(state, t, thresholds=limits)
            yield logits[0, 0]


class Dam4Sam:
    box_extra = 1                                      # their boxes: width = x_max - x_min + 1

    def __init__(self, code_dir, checkpoint, device="cuda"):
        _prepare_import("dam4sam_t", code_dir)
        _vot_modules()
        import torch
        import dam4sam_tracker as dt
        _fast_attention()
        dt.determine_tracker = lambda _name: (str(checkpoint), "sam21pp_hiera_t.yaml")
        torch.cuda.empty_cache = lambda: None          # called on every frame; costs time, does not change results
        self.dt, self.release = dt, True

    def run(self, reader, n, box):
        from PIL import Image
        trk = self.dt.DAM4SAMTracker("sam21pp-T")      # a new one per video, as published
        p = trk.predictor
        p.fill_hole_area = 0
        last, propagate = {}, p.propagate_in_video

        def keep_logits(*a, **k):
            for out in propagate(*a, **k):
                last["logits"] = out[2]
                yield out
        p.propagate_in_video = keep_logits
        frames = self.frames = Frames(reader, n)
        for t in range(n):
            img = Image.fromarray(frames.rgb(t))
            if t == 0:
                m = trk.initialize(img, None, bbox=[float(v) for v in box])["pred_mask"]
                yield m * 20.0 - 10.0                  # frame 0 is replaced by the given box
                continue
            trk.track(img)
            if self.release and t % RELEASE_EVERY == 0:
                release_dam4sam(trk.inference_state, t, p.memory_temporal_stride_for_eval)
            yield last["logits"][0, 0]


class Dam4SamSegmenter:
    """DAM4SAM-T with the interface of ``backends.SAM2Segmenter``, so Target Locker can use it as its tracker.

    The network is loaded once; every start() begins with an empty memory, as for a new video."""

    def __init__(self, code_dir, checkpoint, timer, device="cuda", module=None):
        self.module, self._second = module or Dam4Sam(code_dir, checkpoint, device).dt, None
        self.trk = self.module.DAM4SAMTracker("sam21pp-T")
        self.p, self.timer, self.device, self.logits = self.trk.predictor, timer, device, None
        self.p.fill_hole_area = 0
        self.predictor = self.p                         # same name as in SAM2Segmenter
        propagate, add_mask = self.p.propagate_in_video, self.p.add_new_mask

        def keep(*a, **k):
            for out in propagate(*a, **k):
                self.logits = out[2]
                yield out

        def keep_first(*a, **k):
            out = add_mask(*a, **k)
            self.logits = out[2]
            return out
        self.p.propagate_in_video, self.p.add_new_mask = keep, keep_first

    def features(self):
        """(feature maps, mask logits) of the last frame, for boxhead.region_features."""
        (_, out), = self.trk.inference_state["cached_features"].values()
        return out["backbone_fpn"], self.logits

    def second(self):
        """Another tracker of the same kind with its own memory."""
        if self._second is None:
            self._second = Dam4SamSegmenter(None, None, self.timer, self.device, self.module)
        return self._second

    def _call(self, key, fn, frame, *a, **k):
        import torch
        from PIL import Image
        from .backends import _decode_mask, _sync
        t0 = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            fn(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), *a, **k)
            out = _decode_mask(self.logits, frame.shape[:2])
        _sync(); self.timer.add(key, time.perf_counter() - t0)
        return out

    def start(self, frame, bbox=None, point=None):
        if bbox is None:
            raise ValueError("DAM4SAM starts from a box")
        x1, y1, x2, y2 = (float(v) for v in bbox)
        return self._call("sam2_init", self.trk.initialize, frame, None, bbox=[x1, y1, x2 - x1, y2 - y1])

    def track(self, frame):
        out = self._call("sam2_track", self.trk.track, frame)
        t = self.trk.frame_index
        if t % RELEASE_EVERY == 0:
            release_dam4sam(self.trk.inference_state, t, self.p.memory_temporal_stride_for_eval)
        return out

    def stop(self):
        self.trk.inference_state = {}


TRACKERS = {"samurai_t": Samurai, "dam4sam_t": Dam4Sam}


# ------------------------------------------------------ results
def box_and_confidence(logits, extra):
    """x, y, w, h of the mask (None if empty) and the mean mask probability inside it (as for SAM 2.1-T here)."""
    import torch
    logits = torch.as_tensor(logits).float()
    m = logits > 0
    xs, ys = torch.nonzero(m.any(0)).flatten(), torch.nonzero(m.any(1)).flatten()
    if not len(xs):
        return None, 0.0
    x1, x2, y1, y2 = (int(v) for v in (xs[0], xs[-1], ys[0], ys[-1]))
    return (x1, y1, x2 - x1 + extra, y2 - y1 + extra), float(torch.sigmoid(logits)[m].mean())


def run_sequence(tracker, seq, out_dir, info, max_frames=None):
    import torch
    n = len(seq) if max_frames is None else min(len(seq), int(max_frames))
    boxes, conf = np.full((n, 4), np.nan), np.zeros(n)
    got, t0 = 0, time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
        for i, logits in enumerate(tracker.run(seq.frames, n, seq.gt[0])):
            b, conf[i] = box_and_confidence(logits, tracker.box_extra)
            if b is not None:
                boxes[i] = b
            got += 1
    seconds = time.perf_counter() - t0 - tracker.frames.waited    # without reading files, as for our methods
    tracker.frames.close()
    if got != n:
        raise RuntimeError(f"{got} of {n} frames tracked")
    boxes[0], conf[0] = seq.gt[0], 1.0                 # protocol: frame 0 is the given initialisation
    np.savetxt(out_dir / f"{seq.name}.txt", boxes, fmt="%.2f", delimiter=",")
    np.savetxt(out_dir / f"{seq.name}_conf.txt", conf, fmt="%.5f")
    meta = {"sequence": seq.name, "category": seq.category, "frames": n, "seconds": round(seconds, 3),
            "fps": round(n / max(seconds, 1e-9), 3), **info}
    (out_dir / f"{seq.name}_meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def run_dataset(tracker, dataset, out_dir, info, max_frames=None, deadline=None, log=print):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done, failed = 0, []
    for k, name in enumerate(dataset.names):
        if (out_dir / f"{name}_meta.json").exists():
            continue
        if deadline is not None and time.time() > deadline:
            log(f"deadline reached: stopping before {name}")
            break
        error = out_dir / f"{name}_error.txt"
        try:
            meta = run_sequence(tracker, dataset.load(name), out_dir, info, max_frames)
            error.unlink(missing_ok=True)
            done += 1
            log(f"[{k + 1}/{len(dataset)}] {name}: {meta['frames']} frames, {meta['fps']:.2f} fps")
        except Exception as exc:                       # keep going; one video must not end a long run
            failed.append(name)
            error.write_text(traceback.format_exc())
            log(f"[{k + 1}/{len(dataset)}] {name}: FAILED ({exc})")
    return done, failed
