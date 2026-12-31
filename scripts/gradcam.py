"""Grad-CAM figures for identity verification (raw SigLIP 2 vs. with the trained identity head).

For each chosen test video: anchor = target in frame 0; 'same target' = the target
later in the video; 'look-alike' = the target of another video of the same
category (a different instance of the same kind of object).

    python scripts/gradcam.py --data-root /content/data/lasot --artifacts .../artifacts \
        --out .../results/report/figures --sequences airplane-1 car-2 person-1
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from target_locker import data  # noqa: E402
from target_locker.experiments import base_config  # noqa: E402
from target_locker.geometry import xywh_to_xyxy  # noqa: E402
from target_locker.identity import crop_box  # noqa: E402


def target_crop(seq, frac):
    vis = np.nonzero(seq.visible)[0]
    f = int(vis[min(len(vis) - 1, int(frac * (len(vis) - 1)))])
    return crop_box(seq.frames.read(f), xywh_to_xyxy(seq.gt[f]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--dataset", default="lasot")
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sequences", nargs="*", default=None)
    args = ap.parse_args()
    from target_locker.backends import SiglipEmbedder
    from target_locker.explain import SiglipGradCAM, gradcam_figure
    from target_locker.heads import IdentityHead

    cfg = base_config()
    emb = SiglipEmbedder(cfg)
    head = IdentityHead.load(Path(args.artifacts) / "identity_head.pt", device=cfg.runtime.device)
    cams = {"SigLIP 2": SiglipGradCAM(emb, None), "+ identity head": SiglipGradCAM(emb, head)}
    ds = data.get_dataset(args.dataset, args.data_root)
    groups = {}                                    # car-3 and car3 are both videos of a car
    for n in ds.names:
        groups.setdefault(re.sub(r"\d+$", "", n.rsplit("-", 1)[0]), []).append(n)
    names = args.sequences or [g[0] for g in groups.values() if len(g) > 1][:4]
    for name in names:
        seq = ds.load(name)
        others = [n for n in ds.names if re.sub(r"\d+$", "", n.rsplit("-", 1)[0]) == seq.category and n != name]
        rows = []
        anchor_crop = target_crop(seq, 0.0)
        raw_anchor = emb.embed([anchor_crop])[0]
        refs = {"SigLIP 2": raw_anchor, "+ identity head": head(
            __import__("torch").tensor(raw_anchor[None], device=next(head.parameters()).device)).detach().cpu().numpy()[0]}
        crops = [("same target (later)", target_crop(seq, 0.7))]
        if others:
            try:
                crops.append(("look-alike (other video)", target_crop(ds.load(others[0]), 0.5)))
            except FileNotFoundError:
                pass
        rows.append({"label": "anchor (frame 0)", "crop": anchor_crop,
                     "cams": {k: cams[k](anchor_crop, refs[k]) for k in cams}})
        for label, crop in crops:
            rows.append({"label": label, "crop": crop, "cams": {k: cams[k](crop, refs[k]) for k in cams}})
        gradcam_figure(rows, Path(args.out) / f"gradcam_{name}", f"Grad-CAM, {name}")
        print("saved", name)


if __name__ == "__main__":
    main()
