"""Train the head on picture pairs; SAM 2.1-T stays frozen.
    torchrun --nproc_per_node 2 -m tl2.train --data D --code DAM4SAM --checkpoint CK --out head.pt --minutes 90"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

from .head import SIZE, Head, losses

cv2.setNumThreads(1)
MEAN, STD = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def read(root):
    out = []
    for p in sorted(Path(root).glob("*/info.json")):
        i = json.loads(p.read_text())
        i["there"] = [f for f in i["frames"] if f["there"]]
        i["gone"] = [f for f in i["frames"] if not f["there"]]
        i["dir"] = str(p.parent)
        if len(i["there"]) >= 3:
            out.append(i)
    return out


def split(videos):
    """Every tenth video of each dataset is kept for checking and is never trained on."""
    held = [v for kind in ("lasot", "visdrone") for v in [x for x in videos if x["kind"] == kind][4::10]]
    names = {v["video"] for v in held}
    return [v for v in videos if v["video"] not in names], held


class Pairs(Dataset):
    def __init__(self, videos, length, seed, augment=True):
        self.v, self.length, self.seed, self.augment = videos, length, seed, augment
        self.kind = {k: [i for i, v in enumerate(videos) if v["kind"] == k] for k in ("lasot", "visdrone")}
        self.kind = {k: x for k, x in self.kind.items() if x}
        self.gone = [i for i, v in enumerate(videos) if v["gone"]]

    def __len__(self):
        return self.length

    @staticmethod
    def load(v, f):
        im = cv2.imread(f"{v['dir']}/{f['frame']:06d}.jpg")
        return im, np.array(f["box"] if f["there"] else [0, 0, 0, 0], np.float32)

    def view(self, r, im, box, there, hard):
        """1024 x 1024 input as SAM 2 gets it (the whole picture is squeezed), with zoom, shift and colour changes."""
        h, w = im.shape[:2]
        z, cx, cy = 1.0, w / 2, h / 2
        if self.augment and r.random() < 0.7:
            size = math.sqrt(max((box[2] - box[0]) * (box[3] - box[1]) / (w * h), 1e-6)) * SIZE if there else 100
            z = math.exp(r.uniform(math.log(0.45), math.log(1.8)))          # below 1: the target gets smaller
            z = min(max(z, 5.0 / size), 500 / size) if there else z
            vw, vh = w / z, h / z                                             # part of the picture that is shown
            if there:
                bx, by = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                mx, my = min(box[2] - box[0], 0.9 * vw) / 2, min(box[3] - box[1], 0.9 * vh) / 2
                cx = r.uniform(bx + mx - vw / 2, bx + vw / 2 - mx)
                cy = r.uniform(by + my - vh / 2, by + vh / 2 - my)
                if vw <= w: cx = float(np.clip(cx, vw / 2, w - vw / 2))
                if vh <= h: cy = float(np.clip(cy, vh / 2, h - vh / 2))
            else:
                cx, cy = (r.uniform(min(vw, w) / 2, w - min(vw, w) / 2), r.uniform(min(vh, h) / 2, h - min(vh, h) / 2)) if z > 1 else (cx, cy)
        sx, sy = SIZE * z / w, SIZE * z / h
        if min(sx, sy) < 0.6:
            im = cv2.GaussianBlur(im, (0, 0), 0.35 / min(sx, sy))
        m = np.array([[sx, 0, SIZE / 2 - cx * sx], [0, sy, SIZE / 2 - cy * sy]], np.float32)
        fill = tuple(int(v) for v in im[::16, ::16].reshape(-1, 3).mean(0))
        out = cv2.warpAffine(im, m, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderValue=fill)
        b = np.clip(box * [sx, sy, sx, sy] + [m[0, 2], m[1, 2]] * 2, 0, SIZE) if there else box
        if self.augment:
            if hard is not None:
                self.paste(r, out, b if there else None, hard)
            if r.random() < 0.5:
                out = out[:, ::-1].copy()
                b = np.array([SIZE - b[2], b[1], SIZE - b[0], b[3]]) if there else b
            if r.random() < 0.6:
                gain = r.uniform(0.7, 1.35) * r.uniform(0.9, 1.1, 3)
                out = np.clip(out.astype(np.float32) * gain + r.uniform(-20, 20), 0, 255).astype(np.uint8)
            if r.random() < 0.15:                                             # motion blur
                n = int(r.integers(3, 14)); k = np.zeros((n, n), np.float32)
                a = r.uniform(0, math.pi); c = (n - 1) / 2
                cv2.line(k, tuple(int(round(c - c * v)) for v in (math.cos(a), math.sin(a))), tuple(int(round(c + c * v)) for v in (math.cos(a), math.sin(a))), 1.0)
                out = cv2.filter2D(out, -1, k / k.sum())
        x = torch.from_numpy(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
        return (x - MEAN) / STD, torch.tensor(np.asarray(b, np.float32))

    @staticmethod
    def paste(r, im, box, other):
        """An object of a different video of the same class, about as large as the target, somewhere else."""
        src, sb = other
        x1, y1, x2, y2 = (int(v) for v in sb)
        x1, y1 = max(x1, 0), max(y1, 0)
        crop = src[y1:y2, x1:x2]
        if min(crop.shape[:2]) < 4:
            return
        side = math.sqrt((box[2] - box[0]) * (box[3] - box[1])) if box is not None else r.uniform(16, 160)
        k = np.clip(side * r.uniform(0.7, 1.4), 8, 300) / math.sqrt(crop.shape[0] * crop.shape[1])
        crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        ch, cw = crop.shape[:2]
        if ch >= SIZE or cw >= SIZE or min(ch, cw) < 3:
            return
        for _ in range(10):
            x, y = int(r.integers(0, SIZE - cw)), int(r.integers(0, SIZE - ch))
            if box is None or x > box[2] + 4 or x + cw < box[0] - 4 or y > box[3] + 4 or y + ch < box[1] - 4:
                yy, xx = np.ogrid[-1:1:ch * 1j, -1:1:cw * 1j]
                a = np.clip((1.15 - np.sqrt(xx ** 2 + yy ** 2)) * 4, 0, 1)[..., None]
                im[y:y + ch, x:x + cw] = (a * crop + (1 - a) * im[y:y + ch, x:x + cw]).astype(np.uint8)
                return

    def __getitem__(self, k):
        r = np.random.default_rng([self.seed, k])
        kinds = list(self.kind)
        i = int(r.choice(self.kind[kinds[int(r.random() < 0.35) % len(kinds)]]))
        what = r.random()                                  # 0-0.78 visible, then really gone, then another video
        if 0.78 <= what < 0.9 and self.gone:
            i = int(r.choice(self.gone))
        v = self.v[i]
        a, b = r.choice(len(v["there"]), 2, replace=False)
        u, f, there = v, v["there"][b], 1.0
        if 0.78 <= what < 0.9 and v["gone"]:
            f, there = v["gone"][int(r.integers(len(v["gone"])))], 0.0
        elif what >= 0.78:
            u = self.v[int(r.choice([j for j in self.kind[v["kind"]] if j != i]))] if len(self.kind[v["kind"]]) > 1 else v
            f, there = u["there"][int(r.integers(len(u["there"])))], float(u is v)
        hard = None
        if self.augment and r.random() < 0.3:
            c = v["video"].rsplit("-", 1)[0]
            pool = [j for j in self.kind[v["kind"]] if j != i and (v["kind"] == "visdrone" or self.v[j]["video"].rsplit("-", 1)[0] == c)]
            if pool:
                w = self.v[int(r.choice(pool))]
                hard = self.load(w, w["there"][int(r.integers(len(w["there"])))])
        ia, ba = self.load(v, v["there"][a]); ib, bb = self.load(u, f)
        xa, ba = self.view(r, ia, ba, True, None)
        xb, bb = self.view(r, ib, bb, there > 0, hard)
        ok = float((ba[2:] - ba[:2]).min() > 1.5 and (there == 0 or (bb[2:] - bb[:2]).min() > 1.5))
        return xa, xb, ba, bb, there, i, ok


class Step(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, *a):
        return losses(self.head, *a)


def features(net, x, device):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
        return [f.float() for f in net.forward_image(x)["backbone_fpn"][:3]]


@torch.no_grad()
def check(net, head, videos, device, pairs, workers):
    """How good the head is on held-out training videos, and the limits the tracker will use."""
    from .tracker import iou
    head.eval()
    found, score, there, pres, pos, neg, small = [], [], [], [], [], [], []
    for xa, xb, ba, bb, t, _, ok in DataLoader(Pairs(videos, pairs, 777, augment=False), 4, num_workers=workers):
        fa, fb = features(net, xa.to(device), device), features(net, xb.to(device), device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            (x, l), (y, m) = head.maps(fa), head.maps(fb)
            q = head.query(x, l, list(ba.to(device)[:, None]))
            heat, boxes, pr = head.search(y, m, q)
            for i in range(len(t)):
                if not ok[i]:
                    continue
                c, s = head.peaks(heat[i], boxes[i], 6, 0.0)
                c = c.float().clamp(0, SIZE); keep = (c[:, 2:] - c[:, :2]).min(1).values > 2; c, s = c[keep], s[keep]
                there.append(float(t[i])); pres.append(float(torch.sigmoid(pr[i].float()))); score.append(float(s[0]) if len(s) else 0.0)
                vec = head.identity(m[i:i + 1], [torch.cat([bb[i:i + 1].to(device), c.to(bb.dtype)])]).float() if t[i] else (head.identity(m[i:i + 1], [c]).float() if len(c) else None)
                sims = (vec @ q[1][i].float()).cpu().numpy() if vec is not None else np.zeros(0)
                if t[i]:
                    truth = bb[i].numpy(); o = [iou(z, truth) for z in c.cpu().numpy()]
                    found.append(bool(o) and o[0] > 0.5); small.append(float(np.sqrt(np.prod(truth[2:] - truth[:2]))))
                    pos.append(sims[0]); neg += [v for v, z in zip(sims[1:], o) if z < 0.05]
                else:
                    neg += list(sims)
    there, pres, score, pos, neg, found, small = map(np.asarray, (there, pres, score, pos, neg, found, small))
    q = lambda x, p, d: float(np.quantile(x, p)) if len(x) else d
    other = q(pos, 0.03, 0.3)
    same = float(np.clip(q(neg, 0.9, 0.5), other + 0.05, max(other + 0.05, q(pos, 0.4, 0.6))))
    grid = np.linspace(0.05, 0.95, 91)
    bal = [((pres[there > 0] >= g).mean() + (pres[there == 0] < g).mean()) / 2 if (there > 0).any() and (there == 0).any() else 0 for g in grid]
    limits = {"other": other, "same": same, "present": float(np.clip(grid[int(np.argmax(bal))], 0.1, 0.8)),
              "found_score": float(np.clip(q(score[there == 0], 0.9, 0.35), 0.1, 0.6))}
    auc = float((pos[:, None] > neg[None]).mean()) if len(pos) and len(neg) else 0.0
    report = {"pairs": len(there), "target_found_first_%": 100 * float(found.mean()) if len(found) else 0,
              "found_first_small_%": 100 * float(found[small < 32].mean()) if (small < 32).any() else None,
              "visible_or_gone_right_%": 100 * max(bal), "identity_auc_%": 100 * auc}
    head.train()
    return limits, report


def main():
    ap = argparse.ArgumentParser()
    for n in ("data", "code", "checkpoint", "out"):
        ap.add_argument("--" + n, required=True)
    ap.add_argument("--minutes", type=float, default=90); ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--steps", type=int, default=10 ** 9); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--check-pairs", type=int, default=600); ap.add_argument("--every", type=int, default=1000)
    a = ap.parse_args()
    from .base import encoder
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if world > 1:
        dist.init_process_group("nccl" if device == "cuda" else "gloo", timeout=datetime.timedelta(minutes=30))
    torch.manual_seed(0)
    net, head = encoder(a.code, a.checkpoint, device), Head().to(device)
    train, held = split(read(a.data))
    if rank == 0:
        print(f"{len(train)} videos to train on, {len(held)} held out, {sum(p.numel() for p in head.parameters()) / 1e6:.1f} M weights to train", flush=True)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    step, spent, last = 0, 0.0, Path(a.out).with_suffix(".last.pt")
    if last.exists():                                      # go on after an interruption
        c = torch.load(last, map_location="cpu", weights_only=False)
        head.load_state_dict(c["head"]); opt.load_state_dict(c["opt"]); scaler.load_state_dict(c["scaler"]); step, spent = c["step"], c["spent"]
        if rank == 0: print(f"going on at step {step}", flush=True)
    model = Step(head)
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True, device_ids=[torch.cuda.current_device()] if device == "cuda" else None)
    loader = iter(DataLoader(Pairs(train, 10 ** 8, 1000 * step + rank), a.batch, num_workers=a.workers, pin_memory=device == "cuda", persistent_workers=a.workers > 0))
    total, t0, mean, log = a.minutes * 60, time.time() - spent, None, []

    def save(limits=None, report=None):
        torch.save({"head": head.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step, "spent": time.time() - t0}, last)
        if limits:
            torch.save({"head": {k: v.half() if v.is_floating_point() else v for k, v in head.state_dict().items()}, "limits": limits, "report": report, "step": step}, a.out)

    while True:
        part = torch.tensor([max((time.time() - t0) / total, step / a.steps)], device=device)
        if world > 1:
            dist.broadcast(part, 0)                       # all processes stop at the same step
        part = float(part)
        if part >= 1:
            break
        for g in opt.param_groups:
            g["lr"] = 1e-3 * min(1.0, (step + 1) / 300) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * part)))
        xa, xb, ba, bb, there, video, ok = next(loader)
        k = ok > 0
        if k.sum() < 2:
            k = torch.ones_like(k); ba[:, 2:] = torch.maximum(ba[:, 2:], ba[:, :2] + 2); bb[:, 2:] = torch.maximum(bb[:, 2:], bb[:, :2] + 2)
        xa, xb, ba, bb, there, video = (v[k].to(device, non_blocking=True) for v in (xa, xb, ba, bb, there.float(), video))
        f = features(net, torch.cat([xa, xb]), device); n = len(xa)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            l = model([v[:n] for v in f], [v[n:] for v in f], ba, bb, there, video)
        opt.zero_grad(set_to_none=True)
        scaler.scale(l.float().sum()).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0 if step > 300 else 5.0)
        scaler.step(opt); scaler.update(); step += 1
        now = l.detach().float()
        if torch.isfinite(now).all():
            mean = now if mean is None else 0.98 * mean + 0.02 * now
        if rank == 0 and (step % 100 == 0 or step <= 3):
            s = time.time() - t0
            print(f"step {step}, {s / 60:.1f} of {a.minutes:.0f} min | find {mean[0]:.3f} box {mean[1]:.3f} visible {mean[2]:.3f} identity {mean[3]:.3f}", flush=True)
        if rank == 0 and step % a.every == 0:
            lim, rep = check(net, head, held, device, min(200, a.check_pairs), a.workers)
            print("CHECK on unseen videos: " + json.dumps({x: round(y, 1) if y is not None else None for x, y in rep.items()}), flush=True)
            save(lim, rep)
    if world > 1:
        dist.barrier()
    if rank == 0:
        lim, rep = check(net, head, held, device, a.check_pairs, a.workers)
        save(lim, rep)
        print("FINAL CHECK on unseen videos: " + json.dumps({x: round(y, 1) if y is not None else None for x, y in rep.items()}) + "\nlimits: " + json.dumps({x: round(y, 3) for x, y in lim.items()}), flush=True)
    if world > 1:
        dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
