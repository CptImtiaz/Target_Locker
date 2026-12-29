"""Track one target through a folder of frames and render an annotated video (used by the Colab app)."""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .config import Config

_BACKENDS = {}


def _backends(cfg: Config, repo_root: Path):
    key = (cfg.paths.sam2_checkpoint, cfg.paths.siglip, cfg.paths.detector)
    if key not in _BACKENDS:
        from .backends import build_backends
        _BACKENDS[key] = build_backends(cfg.apply({"search": {"use_reacquisition": True}}), repo_root)
    return _BACKENDS[key]


def render(frame, result, candidates=None):
    out = frame.copy()
    if result.bbox is not None:
        x1, y1, x2, y2 = map(int, result.bbox)
        if result.mask is not None:
            overlay = out.copy()
            overlay[result.mask] = (70, 235, 100)
            out = cv2.addWeighted(out, 0.77, overlay, 0.23, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), (40, 235, 100), 2)
    elif candidates:
        for i, c in enumerate(candidates[:3]):
            x1, y1, x2, y2 = map(int, c["bbox"])
            cv2.rectangle(out, (x1, y1), (x2, y2), (10, 180, 255), 1)
            cv2.putText(out, f"candidate {i + 1} {c['rank']:.2f}", (x1, max(14, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (10, 180, 255), 1, cv2.LINE_AA)
    color = (40, 235, 100) if result.state in ("LOCKED", "REACQUIRED") else (10, 180, 255)
    cv2.putText(out, f"TARGET LOCKER | {result.state}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.74, color, 2, cv2.LINE_AA)
    return out


def track_with_reacquisition(frames_dir, target_point, fps, output_path, metrics_json, metrics_csv,
                             sam_workdir=None, checkpoint=None, target_description="", max_side=960,
                             progress=None, config: Config | None = None, artifacts=None):
    """Same signature as the Model 4/5 app entry point. Uses trained artifacts when available
    (``artifacts`` or the TL_ARTIFACTS environment variable)."""
    from .experiments import REPO, base_config, build_config, make_tracker_factory

    cfg = config or base_config()
    if checkpoint:
        cfg = cfg.apply({"paths": {"sam2_checkpoint": str(checkpoint)}})
    if sam_workdir:
        cfg = cfg.apply({"paths": {"sam2_root": str(sam_workdir)}})
    art = Path(artifacts or os.environ.get("TL_ARTIFACTS", "")) if (artifacts or os.environ.get("TL_ARTIFACTS")) else None
    if art and (art / "identity_head.pt").exists() and (art / "fusion.pt").exists():
        cfg = build_config(cfg, {"paths": {"identity_head": str(art / "identity_head.pt"),
                                            "fusion_model": str(art / "fusion.pt"),
                                            "calibration": str(art / "calibration.json") if (art / "calibration.json").exists() else None},
                                 "fusion": {"mode": "learned"}})
    seg, emb, det, timer = _backends(cfg, REPO)
    tracker = make_tracker_factory(cfg, seg, emb, det)(fps)
    tracker.keep_masks = True
    paths = sorted(Path(frames_dir).glob("frame_*.png"))
    first = cv2.imread(str(paths[0]))
    h, w = first.shape[:2]
    out_path = Path(output_path)
    raw = out_path.with_name(out_path.stem + "_raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    rows, identities, last_candidates = [], [], None
    import time
    t0 = time.perf_counter()
    try:
        for i, p in enumerate(paths):
            frame = first if i == 0 else cv2.imread(str(p))
            r = (tracker.initialize(frame, point=tuple(map(int, target_point)), description=target_description)
                 if i == 0 else tracker.step(frame))
            if r.search:
                last_candidates = r.search["candidates"]
            if r.identity is not None:
                identities.append(r.identity)
            rows.append({"frame": i, "state": r.state, "confidence": round(r.confidence, 4),
                         "identity": "" if r.identity is None else round(r.identity, 4),
                         "sam_quality": "" if r.sam_quality is None else round(r.sam_quality, 4),
                         "search_reason": r.search["reason"] if r.search else ""})
            writer.write(render(frame, r, last_candidates if r.bbox is None else None))
            if progress and (i % 4 == 0 or i == len(paths) - 1):
                progress("track", i + 1, len(paths))
    finally:
        writer.release()
    elapsed = time.perf_counter() - t0
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(raw), "-an", "-c:v", "libx264",
                        "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        str(out_path)], check=False)
    if out_path.exists():
        raw.unlink(missing_ok=True)
    else:
        shutil.move(str(raw), str(out_path))
    s = tracker.summary()
    summary = {"model": "Target Locker (Model 5): SAM2.1 + Grounding DINO + SigLIP 2 + universal memory",
               "mode": cfg.fusion.mode, "target_label": s["stats"].get("target_label"),
               "total_frames": len(rows), "loss_events": s["stats"]["loss_events"],
               "global_search_frames": sum(1 for r in rows if r["state"] == "SEARCHING"),
               "confirmed_reacquisitions": s["stats"]["confirmed_reacquisitions"],
               "rejected_reacquisitions": s["stats"]["rejected_reacquisitions"],
               "mean_vlm_similarity": round(float(np.mean(identities)), 4) if identities else None,
               "locked_frame_fraction": round(sum(1 for r in rows if r["state"] != "SEARCHING") / max(1, len(rows)), 4),
               "processing_fps": round(len(rows) / max(elapsed, 1e-9), 3), "decisions": s["decisions"],
               "ground_truth_accuracy": "not measured on a single video; see scripts/make_report.py"}
    Path(metrics_json).write_text(json.dumps(summary, indent=2, default=float))
    with open(metrics_csv, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)
    return out_path, summary
