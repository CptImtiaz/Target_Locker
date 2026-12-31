"""Run one version of the tracker on the test clips: python -m tl2.run --name full --work W --code DAM4SAM ..."""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from . import data, fetch

class Base:
    """DAM4SAM-T exactly as published (only its published code runs; the memory it can no longer use is freed)."""

    def __init__(self, module, device):
        from .tracker import Tracker
        self.trk = module.DAM4SAMTracker("sam21pp-T"); self.p = Tracker._watch(self, self.trk); self.log = []
        self.device = device

    def _cast(self):                                       # 16-bit, as in the published run scripts and in our versions
        import torch
        return torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda")

    def start(self, rgb, box):
        from PIL import Image
        self.t, self.log = 0, []
        with self._cast():
            self.trk.initialize(Image.fromarray(rgb), None, bbox=[box[0], box[1], box[2] - box[0], box[3] - box[1]])

    def track(self, rgb):
        from PIL import Image
        from .tracker import Tracker, mask_box
        self.t += 1
        with self._cast():
            self.trk.track(Image.fromarray(rgb))
        if self.t % 32 == 0:
            Tracker._release(self)
        b, c = mask_box(self.trk.logits)
        return b, c, c

    def summary(self):
        return {}


VERSIONS = {   # one part more each time
    "dam4sam": None,
    "search": {"search": True, "check": False, "lookalikes": False},
    "search_check": {"search": True, "check": True, "lookalikes": False},
    "full": {"search": True, "check": True, "lookalikes": True},
    "camera": {"camera": True},                            # the full model plus these
    "stack": {"camera": True, "stack": True},
    "crop": {"camera": True, "stack": True, "crop": True},
    # version 2, one part more each time; every one also has the parts of "full"
    "v2_memory": {"clean": True},
    "v2_search": {"clean": True, "memory_search": True, "release": True},
    "v2": {"clean": True, "memory_search": True, "release": True, "second_look": True},
}


def get_clip(c, work, zips):
    """Download only the needed pictures of a LaSOT or VisDrone clip."""
    d = Path(work) / "data" / c["dataset"] / c["video"]
    if (d / ".ok").exists():
        return
    v = c["video"]
    url = fetch.VISDRONE if c["dataset"] == "visdrone" else f"https://huggingface.co/datasets/{fetch.LASOT}/resolve/main/{v.rsplit('-', 1)[0]}.zip"
    with zips["lock"]:
        z = zips.get(url) or zips.setdefault(url, fetch.RemoteZip(url))
    (d / "img").mkdir(parents=True, exist_ok=True)
    if c["dataset"] == "visdrone":
        part = c["part"] if "part" in c else "VisDrone2019-SOT-test-dev/VisDrone2019-SOT-test-dev/"
        img = sorted(m for m in z.names if m.startswith(f"{part}sequences/{v}/") and m.endswith(".jpg"))
        text = {"groundtruth.txt": f"{part}annotations/{v}.txt"}
    else:
        mine = [m for m in z.names if f"/{v}/" in "/" + m]
        img = sorted(m for m in mine if "/img/" in "/" + m and m.lower().endswith(".jpg"))
        text = {m.rsplit("/", 1)[-1]: m for m in mine if m.endswith(".txt")}
    assert len(img) == c["length"], f"{v}: {len(img)} pictures instead of {c['length']}"
    for m in img[c["start"]:c["start"] + c["frames"]]:
        (d / "img" / m.rsplit("/", 1)[1]).write_bytes(z.member(m))
    for n, m in text.items():
        (d / n).write_bytes(z.member(m))
    (d / ".ok").touch()


UAVDT = "https://huggingface.co/datasets/vanthanh/UAVDT-Benchmark-M/resolve/main/"


def get_uavdt(c, work, zips):
    """UAVDT multi-object test videos: one vehicle is the target, the labels of all others show the lookalikes."""
    d = Path(work) / "data" / "uavdt" / c["video"]
    if (d / ".ok").exists():
        return
    with zips["lock"]:
        g, z = (zips.get(n) or zips.setdefault(n, fetch.RemoteZip(UAVDT + n)) for n in ("UAV-benchmark-MOTD_v1.0.zip", "UAV-benchmark-M.zip"))
    (d / "img").mkdir(parents=True, exist_ok=True)
    m = fetch.matrix(g.member(f"UAV-benchmark-MOTD_v1.0/GT/{c['video']}_gt_whole.txt").decode())
    m = m[(m[:, 0] > c["start"]) & (m[:, 0] <= c["start"] + c["frames"])]
    m[:, 0] -= c["start"] + 1
    gt = np.zeros((c["frames"], 4)); mine = m[:, 1] == c["target"]
    gt[m[mine, 0].astype(int)] = m[mine, 2:6]
    np.savez(d / "labels.npz", gt=gt, others=m[~mine][:, :6])
    for i in range(c["start"] + 1, c["start"] + c["frames"] + 1):
        n = f"img{i:06d}.jpg"
        (d / "img" / n).write_bytes(z.member(f"UAV-benchmark-M/{c['video']}/{n}"))
    (d / ".ok").touch()


def load_clip(c, work):
    work, a, b = Path(work), c["start"], c["start"] + c["frames"]
    if c["dataset"] == "uav20l":
        s = data.uav20l(work / "data" / "uav20l").load(c["video"])
        assert len(s) == c["length"]
        return dataclasses.replace(s, frames=data.FolderFrames(s.frames.paths[a:b]), gt=s.gt[a:b], absent=s.absent[a:b], full_occlusion=None, out_of_view=None)
    d = work / "data" / c["dataset"] / c["video"]
    if c["dataset"] == "uavdt":                        # frames without a label of the target are not scored
        l = np.load(d / "labels.npz")
        s = data.Sequence(c["video"], "vehicle", data.FolderFrames(sorted((d / "img").iterdir())), l["gt"], np.zeros(len(l["gt"]), bool))
        assert len(s.frames) == len(s.gt) == c["frames"] and s.gt[0, 2] > 0
        s.others = l["others"]
        return s
    gt = data._read_matrix((d / "groundtruth.txt").read_text()); n = len(gt)
    assert n == c["length"]
    if c["dataset"] == "lasot":
        absent = data._read_flags((d / "full_occlusion.txt").read_text(), n) | data._read_flags((d / "out_of_view.txt").read_text(), n)
    else:
        absent = (gt[:, 2] <= 0) | (gt[:, 3] <= 0)
    s = data.Sequence(c["video"], c["video"].rsplit("-", 1)[0], data.FolderFrames(sorted((d / "img").iterdir())), gt[a:b], absent[a:b])
    assert len(s.frames) == len(s.gt) == c["frames"] and not s.absent[0]
    return s


def run_clip(tracker, s, frames=None):
    """Only the first box is given to the tracker."""
    n = min(len(s.frames), frames or 10 ** 9)
    boxes, conf, there, waited = np.full((n, 4), np.nan), np.zeros(n), np.ones(n), 0.0
    t0 = time.perf_counter()
    for t in range(n):
        r0 = time.perf_counter(); rgb = cv2.cvtColor(s.frames.read(t), cv2.COLOR_BGR2RGB); waited += time.perf_counter() - r0
        if t == 0:
            x, y, w, h = s.gt[0]
            tracker.start(rgb, (x, y, x + w, y + h)); boxes[0], conf[0] = s.gt[0], 1.0
            continue
        b, conf[t], there[t] = tracker.track(rgb)
        if b is not None:
            boxes[t] = [b[0], b[1], b[2] - b[0], b[3] - b[1]]
    return boxes, conf, there, n / max(time.perf_counter() - t0 - waited, 1e-9)


def count_work(tracker, s):
    """Operations for one ordinary frame after a short warm-up (attention, convolutions, matrix products)."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        x, y, w, h = s.gt[0]
        read = lambda t: cv2.cvtColor(s.frames.read(t), cv2.COLOR_BGR2RGB)
        log, stats = tracker.log, getattr(tracker, "stats", None)
        tracker.start(read(0), (x, y, x + w, y + h))
        n = min(9, len(s.frames) - 1)
        for t in range(1, n):
            tracker.track(read(t))
        with FlopCounterMode(display=False) as f:
            tracker.track(read(n))
        tracker.log = log
        if stats is not None:
            tracker.stats = stats
        return f.get_total_flops() / 1e9
    except Exception as e:
        print(f"operations not counted: {type(e).__name__} {e}", flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    for n in ("name", "work", "code", "checkpoint", "head"):
        ap.add_argument("--" + n, required=True)
    ap.add_argument("--clips", default="clips.json"); ap.add_argument("--shard", default="0/1"); ap.add_argument("--frames", type=int)
    ap.add_argument("--change", default="{}")
    a = ap.parse_args()
    import torch
    from .base import load
    from .boxhead import BoxHead
    from .head import Head
    from .tracker import Settings, Tracker
    device, W = "cuda" if torch.cuda.is_available() else "cpu", Path(a.work)
    blob = torch.load(a.head, map_location="cpu", weights_only=False)
    module = load(a.code, a.checkpoint)
    head = Head(); head.load_state_dict({k: v.float() for k, v in blob["head"].items()})
    if VERSIONS[a.name] is None:
        tracker, extra = Base(module, device), 0
    else:
        settings = Settings(**{**blob["limits"], **VERSIONS[a.name], **json.loads(a.change)})
        box_head = BoxHead.load(Path(__file__).with_name("box_head.pt"), device)
        tracker = Tracker(module, head, settings, box_head, device)
        extra = sum(p.numel() for m in (head, box_head) for p in m.parameters())
    params = (sum(p.numel() for p in tracker.trk.predictor.parameters()) + extra) / 1e6
    i, n = map(int, a.shard.split("/"))
    clips = json.loads((W / a.clips).read_text())[i::n]
    failed = 0
    for k, c in enumerate(clips):
        out = W / "runs" / a.name / c["dataset"]; out.mkdir(parents=True, exist_ok=True)
        if (out / f"{c['video']}.json").exists():
            continue
        try:
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            s = load_clip(c, W)
            boxes, conf, there, fps = run_clip(tracker, s, a.frames)
            cost = {"params_m": params, "gpu_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else 0.0}
            if k == 0:
                cost["gflops"] = count_work(tracker, s)
            np.savez(out / f"{c['video']}.npz", boxes=boxes, conf=conf, there=there, log=np.array(tracker.log, float))
            (out / f"{c['video']}.json").write_text(json.dumps({"fps": fps, **cost, **tracker.summary()}))
            print(f"[{k + 1}/{len(clips)}] {a.name} {c['dataset']} {c['video']} {fps:.1f} fps", flush=True)
        except Exception:
            failed += 1; print(f"FAILED {a.name} {c['video']}\n{traceback.format_exc()}", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
