"""The trained part: works on the image features SAM 2.1-T computes anyway (SAM 2 itself stays frozen).

* re-detector: where in the whole picture is something like the target, and its box
* identity:    a 128-d vector per box; the same target gives similar vectors, a lookalike does not
* presence:    is the target visible in this picture at all
All boxes are x1, y1, x2, y2 in the 1024 x 1024 input of SAM 2.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms, roi_align

SIZE, STRIDE, DIM = 1024, 8, 128


def block(a, b, k=3, d=1):
    return nn.Sequential(nn.Conv2d(a, b, k, padding=d * (k // 2), dilation=d), nn.GroupNorm(8, b), nn.GELU())


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.s0 = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(128, DIM, 1))
        self.s1, self.s2 = nn.Conv2d(64, DIM, 1), nn.Conv2d(256, DIM, 1)
        self.mix = nn.Sequential(nn.GroupNorm(8, DIM), block(DIM, DIM), block(DIM, DIM))
        self.look = block(DIM, DIM)                                        # separate features for identity
        self.vec = nn.Sequential(nn.Conv2d(DIM, DIM, 3), nn.GELU(), nn.Flatten(), nn.Linear(DIM * 25, 256), nn.GELU(), nn.Linear(256, DIM))
        self.ask = nn.Sequential(nn.Flatten(), nn.Linear(DIM * 9, 256), nn.GELU(), nn.Linear(256, 2 * DIM))
        self.tower = nn.Sequential(block(DIM + 2, DIM), block(DIM, DIM, d=2), block(DIM, DIM, d=4), block(DIM, DIM))
        self.heat, self.size = nn.Conv2d(DIM, 1, 1), nn.Conv2d(DIM, 4, 1)
        self.present = nn.Sequential(nn.Linear(DIM + 2, 64), nn.GELU(), nn.Linear(64, 1))
        self.scale = nn.Parameter(torch.tensor(math.log(10.0)))
        nn.init.constant_(self.heat.bias, -4.6); nn.init.zeros_(self.size.weight)

    def maps(self, fpn):
        """Shared feature maps (B, 128, 128, 128) from the three SAM 2 levels."""
        a, b, c = (f.float() for f in fpn[:3])
        x = self.s0(a) + self.s1(b) + F.interpolate(self.s2(c), scale_factor=2, mode="bilinear", align_corners=False)
        x = self.mix(x)
        return x, self.look(x)

    @staticmethod
    def cut(x, boxes, n):
        """boxes: list with one (k, 4) tensor per picture. Very small boxes are read with some surroundings."""
        out = []
        for b in boxes:
            c, wh = (b[:, :2] + b[:, 2:]) / 2, (b[:, 2:] - b[:, :2]).clamp(min=16.0)
            out.append(torch.cat([c - wh / 2, c + wh / 2], 1).to(x))
        return roi_align(x, out, n, 1 / STRIDE, sampling_ratio=2, aligned=True)

    def identity(self, look, boxes):
        return F.normalize(self.vec(self.cut(look, boxes, 7)), dim=1)

    def query(self, x, look, boxes):
        """What to search for: one box per picture."""
        return self.ask(self.cut(x, boxes, 3)), self.identity(look, boxes), F.normalize(self.cut(look, boxes, 3).mean((2, 3)), dim=1)

    def search(self, x, look, q):
        """Heat logits (B, 128, 128), boxes (B, 4, 128, 128), presence logit (B)."""
        ask, _, mean = q
        gain, bias = ask[:, :DIM, None, None], ask[:, DIM:, None, None]
        near = torch.einsum("bchw,bc->bhw", F.normalize(look, dim=1), mean)[:, None]
        corr = (F.normalize(x, dim=1) * F.normalize(gain, dim=1)).sum(1, keepdim=True)
        y = self.tower(torch.cat([x * (1 + torch.tanh(gain)) + bias, near, corr], 1))
        heat = self.heat(y)[:, 0].float()
        n = heat.shape[-1]
        g = (torch.arange(n, device=y.device) + 0.5) * STRIDE
        cy, cx = torch.meshgrid(g, g, indexing="ij")
        d = self.size(y).float()
        w, h = (torch.exp(d[:, i].clamp(-3, 4.5)) * 2 * STRIDE for i in (2, 3))
        ox, oy = cx + d[:, 0] * STRIDE, cy + d[:, 1] * STRIDE
        boxes = torch.stack([ox - w / 2, oy - h / 2, ox + w / 2, oy + h / 2], 1)
        top = heat.flatten(1).max(1)
        spot = y.flatten(2)[torch.arange(len(y)), :, top.indices]
        present = self.present(torch.cat([spot.float(), top.values[:, None], near.flatten(1).max(1).values[:, None].float()], 1))[:, 0]
        return heat, boxes, present

    @torch.no_grad()
    def peaks(self, heat, boxes, k=8, low=0.03):
        """Best separate places of one picture: boxes (m, 4) and scores (m)."""
        p = torch.sigmoid(heat)
        p = p * (F.max_pool2d(p[None, None], 3, 1, 1)[0, 0] == p)
        s, i = p.flatten().topk(4 * k)
        b = boxes.flatten(1)[:, i].T
        keep = nms(b, s, 0.5)[:k]
        keep = keep[s[keep] >= low]
        return b[keep], s[keep]


# ------------------------------------------------------ losses
def giou(a, b):
    lt, rb = torch.max(a[:, :2], b[:, :2]), torch.min(a[:, 2:], b[:, 2:])
    i = (rb - lt).clamp(min=0).prod(1)
    u = (a[:, 2:] - a[:, :2]).prod(1) + (b[:, 2:] - b[:, :2]).prod(1) - i
    c = (torch.max(a[:, 2:], b[:, 2:]) - torch.min(a[:, :2], b[:, :2])).prod(1)
    return i / u - (c - u) / c


def nwd(a, b, c=16.0):
    """Normalized Wasserstein distance: still useful when tiny boxes do not overlap."""
    ca, cb = (a[:, :2] + a[:, 2:]) / 2, (b[:, :2] + b[:, 2:]) / 2
    wa, wb = a[:, 2:] - a[:, :2], b[:, 2:] - b[:, :2]
    return torch.exp(-torch.sqrt(((ca - cb) ** 2).sum(1) + ((wa - wb) ** 2).sum(1) / 4 + 1e-6) / c)


def heat_target(boxes, there, n, device):
    g = (torch.arange(n, device=device) + 0.5) * STRIDE
    cy, cx = torch.meshgrid(g, g, indexing="ij")
    c, wh = (boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]
    s = (wh * 0.12).clamp(min=0.7 * STRIDE)
    t = torch.exp(-((cx[None] - c[:, 0, None, None]) ** 2 / (2 * s[:, 0, None, None] ** 2) + (cy[None] - c[:, 1, None, None]) ** 2 / (2 * s[:, 1, None, None] ** 2)))
    ix = (c / STRIDE).long().clamp(0, n - 1)
    t[torch.arange(len(t)), ix[:, 1], ix[:, 0]] = 1.0
    return t * there[:, None, None]


def losses(head, fpn_a, fpn_b, box_a, box_b, there, video):
    """Pictures a contain the target (box_a). In b it is at box_b if there == 1, else hidden or another video."""
    xa, la = head.maps(fpn_a)
    xb, lb = head.maps(fpn_b)
    q = head.query(xa, la, list(box_a[:, None]))
    heat, boxes, present = head.search(xb, lb, q)
    n, t = heat.shape[-1], None
    t = heat_target(box_b, there, n, heat.device)
    p = torch.sigmoid(heat).clamp(1e-5, 1 - 1e-5)
    hit = t >= 0.999
    focal = -(torch.where(hit, (1 - p) ** 2 * p.log(), (1 - t) ** 4 * p ** 2 * (1 - p).log())).sum() / hit.sum().clamp(min=1)
    b, y, x = torch.nonzero(t > 0.6, as_tuple=True)
    if len(b):
        pred, real = boxes[b, :, y, x], box_b[b]
        small = ((real[:, 2:] - real[:, :2]).prod(1).sqrt() < 48).float()
        box = ((1 - giou(pred, real)) + small * (1 - nwd(pred, real))).mean()
    else:
        box = boxes.sum() * 0
    pres = F.binary_cross_entropy_with_logits(present, there)
    # identity: the target in b against the target in a; wrong are the search's own best other places and other videos
    wrong, own = [], []
    for i in range(len(box_b)):
        for m, h, bx, ok in ((lb, heat[i], boxes[i], box_b[i] if there[i] > 0 else None),):
            c, _ = head.peaks(h.detach(), bx.detach(), 6, 0.0)
            if ok is not None and len(c):
                lt, rb = torch.max(c[:, :2], ok[:2]), torch.min(c[:, 2:], ok[2:])
                mid = (c[:, :2] + c[:, 2:]) / 2
                far = ((rb - lt).clamp(min=0).prod(1) <= 0) & ~((mid > ok[:2]) & (mid < ok[2:])).all(1)
                c = c[far]
            c = c.clamp(0, SIZE)
            c = c[(c[:, 2:] - c[:, :2]).min(1).values > 2] if len(c) else c
            wrong.append(c); own.append(torch.full((len(c),), i, device=c.device))
    va = q[1]
    vb = head.identity(lb, list(box_b[:, None]))
    vn = head.identity(lb, wrong) if sum(map(len, wrong)) else va[:0]
    own = torch.cat(own)
    s = head.scale.exp().clamp(max=50.0)
    same_video = video[:, None] == video[None]
    ids, n_ids = va.sum() * 0, 0
    for i in range(len(va)):
        if there[i] < 0.5:
            continue
        others = vb[(~same_video[i]) & (there > 0.5)]
        neg = torch.cat([vn[own == i], others])
        logits = s * torch.cat([(va[i] @ vb[i])[None], neg @ va[i]])
        ids = ids - F.log_softmax(logits, 0)[0]; n_ids += 1
    # one common scale for all videos: a fixed limit has to work later
    pos = (va * vb).sum(1)[there > 0.5]
    neg = (vn * va[own]).sum(1)
    margin = F.relu(0.75 - pos).mean() if len(pos) else ids * 0
    margin = margin + (F.relu(neg - 0.35).mean() if len(neg) else 0)
    ids = ids / max(n_ids, 1) + margin
    return torch.stack([focal, 2 * box, pres, ids])
