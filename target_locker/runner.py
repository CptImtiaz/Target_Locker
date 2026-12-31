"""Run a tracker variant over a dataset and store per-frame results (resumable).

Output per sequence in ``<out>/<variant>/``:
    <seq>.txt           x,y,w,h per frame (original resolution); 'nan' rows = target declared absent
    <seq>_conf.txt      presence confidence per frame
    <seq>_state.txt     L / S / R per frame (LOCKED, SEARCHING, REACQUIRED)
    <seq>_identity.txt  identity score when it was computed, else nan
    <seq>_search.jsonl.gz  one JSON line per search round (candidate features, decision)
    <seq>_meta.json     timing, fps, tracker summary, config hash
"""
from __future__ import annotations

import gzip
import hashlib
import json
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .geometry import xywh_to_xyxy, xyxy_to_xywh


# Raise this when the tracking method changes, so that older Target Locker results are run again.
# 1: first version; 2: a loss needs two signs (tracker._step_locked);
# 3: DAM4SAM-T as inner tracker, which keeps running and is reported during a search (experiments.yaml: method);
# 4: a second DAM4SAM-T on an enlarged window that follows the target (twoview.py);
# 5: one DAM4SAM-T view with a learned correction of the reported box (boxhead.py).
METHOD_VERSION = 5


def drop_outdated(runs_dir: Path) -> int:
    """Delete local results of an older method version, so they are run again. Returns the number of videos.

    SAM2-only and the published trackers do not use the changed code and are kept."""
    n = 0
    for meta in sorted(Path(runs_dir).glob("*/*/*_meta.json")):
        variant = meta.parent.name
        if variant == "sam2_only" or variant.startswith("external_"):
            continue
        if json.loads(meta.read_text()).get("method", 1) < METHOD_VERSION:
            video = meta.name[:-len("_meta.json")]
            meta.unlink()                                       # the finished marker goes first
            for end in (".txt", "_conf.txt", "_identity.txt", "_state.txt", "_search.jsonl.gz"):
                (meta.parent / f"{video}{end}").unlink(missing_ok=True)
            n += 1
    return n


def config_hash(cfg: Config) -> str:
    return hashlib.sha1(json.dumps(cfg.to_dict(), sort_keys=True, default=str).encode()).hexdigest()[:10]


def _scale(frame, max_side):
    h, w = frame.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        frame = cv2.resize(frame, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return frame, s


def _timer_snapshot(timer):
    return {k: (timer.total[k], timer.calls[k]) for k in timer.total} if timer is not None else {}


def run_sequence(tracker, seq, out_dir: Path, max_side=960, max_frames=None, overwrite=False,
                 progress=None, timer=None) -> dict | None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / f"{seq.name}_meta.json"
    if meta_path.exists() and not overwrite:
        return json.loads(meta_path.read_text())
    n = len(seq) if max_frames is None else min(len(seq), int(max_frames))
    boxes = np.full((n, 4), np.nan)
    conf = np.zeros(n)
    ident = np.full(n, np.nan)
    states = []
    searches = []
    t_total = 0.0
    scale = 1.0
    before = _timer_snapshot(timer)
    for i in range(n):
        raw = seq.frames.read(i)
        frame, scale = _scale(raw, max_side)
        if getattr(tracker, "wants_native", False):
            tracker.native = raw
        t0 = time.perf_counter()
        if i == 0:
            x1, y1, x2, y2 = xywh_to_xyxy(seq.gt[0])
            r = tracker.initialize(frame, bbox=(x1 * scale, y1 * scale, x2 * scale, y2 * scale),
                                   description="")
        else:
            r = tracker.step(frame)
        t_total += time.perf_counter() - t0
        if r.bbox is not None:
            b = np.asarray(r.bbox, float) / scale
            boxes[i] = xyxy_to_xywh(b)
        conf[i] = r.confidence
        if r.identity is not None:
            ident[i] = r.identity
        states.append(r.state[0])
        if r.search is not None:
            s = dict(r.search)
            s["candidates"] = [dict(c, bbox=[v / scale for v in c["bbox"]]) for c in s["candidates"]]
            searches.append(s)
        if progress and (i % 50 == 0 or i == n - 1):
            progress(seq.name, i + 1, n)
    gt_box = seq.gt[0]
    boxes[0] = gt_box  # protocol: frame 0 is the given initialisation
    np.savetxt(out_dir / f"{seq.name}.txt", boxes, fmt="%.2f", delimiter=",")
    np.savetxt(out_dir / f"{seq.name}_conf.txt", conf, fmt="%.5f")
    np.savetxt(out_dir / f"{seq.name}_identity.txt", ident, fmt="%.5f")
    (out_dir / f"{seq.name}_state.txt").write_text("".join(states))
    with gzip.open(out_dir / f"{seq.name}_search.jsonl.gz", "wt") as fh:
        for s in searches:
            fh.write(json.dumps(s) + "\n")
    if getattr(tracker, "trace", None):                                  # what each view saw (native pixels, xyxy)
        with gzip.open(out_dir / f"{seq.name}_views.json.gz", "wt") as fh:
            json.dump(tracker.trace, fh)
    meta = {"sequence": seq.name, "category": seq.category, "frames": n, "seconds": round(t_total, 3),
            "fps": round(n / max(t_total, 1e-9), 3), "scale": scale,
            "summary": tracker.summary(), "config_hash": config_hash(tracker.cfg), "method": METHOD_VERSION}
    if timer is not None:
        after = _timer_snapshot(timer)
        meta["timer"] = {k: {"seconds": round(after[k][0] - before.get(k, (0, 0))[0], 4),
                             "calls": after[k][1] - before.get(k, (0, 0))[1]} for k in after}
    meta_path.write_text(json.dumps(meta, indent=1, default=float))
    return meta


def run_dataset(make_tracker, dataset, out_dir: Path, cfg: Config, max_frames=None, overwrite=False,
                log=print, timer=None, deadline: float | None = None):
    """``make_tracker(fps)`` returns a fresh TargetLocker; failures are logged and skipped.

    ``deadline`` (UNIX time): no new video is started after it, so a time-limited session
    (e.g. Colab) ends cleanly and the next session resumes where this one stopped."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config.json")
    done, failed, stopped = 0, [], False
    for k, name in enumerate(dataset.names):
        if (out_dir / f"{name}_meta.json").exists() and not overwrite:
            done += 1
            continue
        if deadline is not None and time.time() > deadline:
            log(f"deadline reached: stopping before {name} ({len(dataset) - k} videos left for the next session)")
            stopped = True
            break
        try:
            seq = dataset.load(name)
            tracker = make_tracker(seq.fps)
            meta = run_sequence(tracker, seq, out_dir, cfg.runtime.max_side, max_frames, overwrite, timer=timer)
            done += 1
            log(f"[{k + 1}/{len(dataset)}] {name}: {meta['frames']} frames, {meta['fps']:.2f} fps, "
                f"reacq={meta['summary']['stats'].get('confirmed_reacquisitions', 0)}")
        except Exception as exc:  # keep going; a long benchmark must not die on one video
            failed.append(name)
            (out_dir / f"{name}_error.txt").write_text(traceback.format_exc())
            log(f"[{k + 1}/{len(dataset)}] {name}: FAILED ({exc})")
    return {"done": done, "failed": failed, "stopped_at_deadline": stopped}


# ------------------------------------------------------------------ loading
def load_result(run_dir: Path, name: str) -> dict:
    run_dir = Path(run_dir)
    boxes = np.loadtxt(run_dir / f"{name}.txt", delimiter=",", ndmin=2)
    out = {"boxes": boxes}
    for key, fname in (("conf", "_conf.txt"), ("identity", "_identity.txt")):
        p = run_dir / f"{name}{fname}"
        out[key] = np.loadtxt(p, ndmin=1) if p.exists() else None
    p = run_dir / f"{name}_state.txt"
    out["state"] = p.read_text().strip() if p.exists() else None
    p = run_dir / f"{name}_meta.json"
    out["meta"] = json.loads(p.read_text()) if p.exists() else {}
    p = run_dir / f"{name}_search.jsonl.gz"
    if p.exists():
        with gzip.open(p, "rt") as fh:
            out["searches"] = [json.loads(ln) for ln in fh if ln.strip()]
    else:
        out["searches"] = []
    if out["conf"] is None:   # external trackers: present box => confidence 1
        out["conf"] = np.isfinite(boxes).all(1).astype(float)
    return out


def import_external(src_dir: Path, dst_dir: Path, names, delimiter=None):
    """Copy raw results of a published tracker (one '<seq>.txt' of x,y,w,h per line).

    Many SAM2-based trackers release LaSOT / LaSOT_ext raw results; importing them
    lets the same metrics and statistics be computed for external baselines.
    """
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    found = 0
    for n in names:
        cand = [src_dir / f"{n}.txt", src_dir / n / f"{n}.txt", src_dir / f"{n}_001.txt"]
        p = next((c for c in cand if c.exists()), None)
        if p is None:
            continue
        rows = [ln for ln in p.read_text().splitlines() if ln.strip()]
        arr = np.array([[float(v) for v in ln.replace("\t", ",").replace(" ", ",").split(",") if v != ""][:4]
                        for ln in rows])
        np.savetxt(dst_dir / f"{n}.txt", arr, fmt="%.2f", delimiter=",")
        found += 1
    return found
