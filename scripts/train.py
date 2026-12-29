"""Train the identity head and the fusion model, then calibrate thresholds.

All training data come from the LaSOT *training* split (no test videos). Category
zips are streamed: download -> read the sampled frames straight from the zip ->
delete, so disk use stays at one zip (~5 GB).

    python scripts/train.py --stage all --lasot-root /content/data/lasot_train \
        --artifacts /content/drive/MyDrive/target_locker/artifacts \
        --seqs-identity 8 --seqs-fusion 2

Stages: embed | identity | collect | fusion | calibrate | all
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from target_locker import data, training  # noqa: E402
from target_locker.experiments import REPO, base_config  # noqa: E402


def train_names(root, per_category, offset=0):
    names = data.read_split(Path(root), "train", data.LASOT_REPO)
    by = {}
    for n in names:
        by.setdefault(n.rsplit("-", 1)[0], []).append(n)
    out = {}
    for c, ns in sorted(by.items()):
        ns = sorted(ns, key=lambda s: int(s.rsplit("-", 1)[1]))
        out[c] = ns[offset:offset + per_category]
    return out


def stream(root, zips, plan, fn, keep=False, done_marker=None):
    """For every category: make sure the zip exists, load its planned sequences, call fn(category, seqs)."""
    for k, (cat, names) in enumerate(plan.items()):
        if done_marker and done_marker(cat):
            print(f"[{k + 1}/{len(plan)}] {cat}: done already")
            continue
        zp = Path(zips) / f"{cat}.zip"
        if not zp.exists():
            print(f"[{k + 1}/{len(plan)}] {cat}: downloading", flush=True)
            zp = data.download_category(data.LASOT_REPO, cat, zips)
        seqs = []
        for n in names:
            try:
                seqs.append(data.load_sequence_zip(zp, n))
            except FileNotFoundError as e:
                print("   skip", e)
        fn(cat, seqs)
        if not keep:
            zp.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["embed", "identity", "collect", "fusion", "calibrate", "all"])
    ap.add_argument("--lasot-root", required=True, help="folder for LaSOT split files and zips")
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--config", default=str(REPO / "configs" / "default.yaml"))
    ap.add_argument("--seqs-identity", type=int, default=8, help="training videos per category for the head")
    ap.add_argument("--seqs-fusion", type=int, default=2, help="training videos per category for fusion data")
    ap.add_argument("--frames-per-seq", type=int, default=16)
    ap.add_argument("--probes-per-seq", type=int, default=12)
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--keep-zips", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    art = Path(args.artifacts); art.mkdir(parents=True, exist_ok=True)
    root = Path(args.lasot_root); root.mkdir(parents=True, exist_ok=True)
    zips = root / "_zips"
    cfg = base_config(args.config)
    stages = ["embed", "identity", "collect", "fusion", "calibrate"] if args.stage == "all" else [args.stage]
    emb_dir = art / "identity_embeddings"
    embedder = detector = None

    def need_models(det=False):
        nonlocal embedder, detector
        from target_locker.backends import GroundingDinoDetector, SiglipEmbedder
        if embedder is None:
            embedder = SiglipEmbedder(cfg)
        if det and detector is None:
            detector = GroundingDinoDetector(cfg)

    if "embed" in stages:
        need_models()
        plan = train_names(root, args.seqs_identity)
        if args.categories:
            plan = {c: v for c, v in plan.items() if c in args.categories}
        emb_dir.mkdir(exist_ok=True)

        def embed(cat, seqs):
            res = training.collect_identity_embeddings(seqs, embedder, args.frames_per_seq, 2,
                                                      cfg.runtime.max_side, args.seed)
            np.savez_compressed(emb_dir / f"{cat}.npz", **res)
        stream(root, zips, plan, embed, args.keep_zips, lambda c: (emb_dir / f"{c}.npz").exists())
        training.merge_embedding_files(sorted(emb_dir.glob("*.npz")), art / "identity_embeddings.npz")

    if "identity" in stages:
        rep = training.train_identity_head(art / "identity_embeddings.npz", art, epochs=args.epochs, seed=args.seed,
                                           device=cfg.runtime.device)
        print(json.dumps({"raw": rep["raw"], "trained": rep["trained"]}, indent=1))

    if "collect" in stages:
        need_models(det=True)
        from target_locker.heads import IdentityHead
        head = IdentityHead.load(art / "identity_head.pt", device=cfg.runtime.device)
        # fusion data: different training videos than the identity head (offset) to avoid leakage
        plan = train_names(root, args.seqs_fusion, offset=args.seqs_identity)
        if args.categories:
            plan = {c: v for c, v in plan.items() if c in args.categories}
        part = art / "fusion_parts"; part.mkdir(exist_ok=True)

        def collect(cat, seqs):
            training.collect_fusion_data(seqs, embedder, detector, cfg, part / f"{cat}.csv.gz", head,
                                         args.probes_per_seq, max_side=cfg.runtime.max_side, seed=args.seed,
                                         raw_out_path=part / f"{cat}_raw.csv.gz")
        stream(root, zips, plan, collect, args.keep_zips, lambda c: (part / f"{c}_raw.csv.gz").exists())
        _concat(sorted(p for p in part.glob("*.csv.gz") if not p.name.endswith("_raw.csv.gz")), art / "fusion_rows.csv.gz")
        _concat(sorted(part.glob("*_raw.csv.gz")), art / "fusion_rows_raw.csv.gz")

    if "fusion" in stages:
        training.train_fusion(art / "fusion_rows.csv.gz", art, seed=args.seed)
        for g in ("appearance", "motion", "geometry", "color", "distractor"):
            training.train_fusion(art / "fusion_rows.csv.gz", art, seed=args.seed,
                                  feature_names=training.knockout(g), tag=f"fusion_no_{g}")
        raw_dir = art / "raw_siglip"
        training.train_fusion(art / "fusion_rows_raw.csv.gz", raw_dir, seed=args.seed)
        (art / "fusion_rawsiglip.pt").write_bytes((raw_dir / "fusion.pt").read_bytes())

    if "calibrate" in stages:
        cal = training.calibrate(art / "identity_val_scores.npz", art / "fusion_val_rounds.json",
                                 art / "calibration.json", use_head=True)
        cal_raw = training.calibrate(art / "identity_val_scores.npz", art / "raw_siglip" / "fusion_val_rounds.json",
                                     art / "calibration_raw.json", use_head=False)
        print(json.dumps({"with_head": cal, "raw": cal_raw}, indent=1))


def _concat(parts, out):
    import gzip
    header = None
    with gzip.open(out, "wt") as fo:
        for p in parts:
            with gzip.open(p, "rt") as fi:
                h = fi.readline()
                if header is None:
                    header = h; fo.write(h)
                for line in fi:
                    fo.write(line)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
