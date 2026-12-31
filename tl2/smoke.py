"""One minute test of every part on the real GPU before the long training: python -m tl2.smoke WORK CODE CHECKPOINT"""
import json
import sys
from pathlib import Path

import cv2
import torch

from . import run
from .base import load
from .boxhead import BoxHead
from .head import Head
from .tracker import Settings, Tracker


def main():
    work, code, ck = sys.argv[1:4]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    s = run.load_clip(json.loads((Path(work) / "clips.json").read_text())[0], work)
    read = lambda t: cv2.cvtColor(s.frames.read(t), cv2.COLOR_BGR2RGB)
    head = Head(); torch.nn.init.constant_(head.heat.bias, 0.0)
    limits = Settings(camera=True, stack=True, crop=True, small=200.0, found_score=0.0, same=-1.0, other=-1.0, margin=-3.0, present=0.0)
    t = Tracker(load(code, ck), head, limits, BoxHead.load(Path(__file__).with_name("box_head.pt"), device), device)
    x, y, w, h = s.gt[0]
    t.start(read(0), (x, y, x + w, y + h))
    for k in range(1, 7):
        t.track(read(k))
    with torch.inference_mode(), t._cast():
        a, b = t._restart(t.last_box), t._look_back(t.last_box)
        t._gate()
        t.refine, t.close_delta = True, [0.0] * 4
        z = t._look_closer(read(6), (300, 300), 3.0); c = t._close_box(z, (280, 280, 330, 330)); q = t.zoom_q is not None
        if not q: t.zoom_q = t.q; t._zoom = lambda b: 2.0
        print("enlarged look:", c, "query", q)
    t.lost = 1
    keep = t.trk.track
    def nothing(im):                                   # one picture without a target, so that the search has to restart
        keep(im); t.trk.logits = t.trk.logits * 0 - 9; t._gate()
    t.trk.track = nothing
    for k in range(7, 10):
        t.track(read(k))
    print(f"SMOKE TEST OK on {device}: restart {a}, look back {b}, {t.stats}")


if __name__ == "__main__":
    main()
