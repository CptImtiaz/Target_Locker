"""Train the identity head and the fusion model, then calibrate thresholds.

All training data come from the LaSOT *training* split (no test videos). Category
zips are streamed: download -> read the sampled frames straight from the zip ->
delete, so disk use stays at one zip (~5 GB).

    python scripts/train.py --stage all --lasot-root /content/data/lasot_train \
        --artifacts /content/drive/MyDrive/target_locker/artifacts \
        --seqs-identity 8 --seqs-fusion 2

Stages: embed | identity | collect | merge | fusion | calibrate | all
Finished pieces are skipped, so any stage can be re-run after an interruption.
Two GPUs: run embed and collect with --shard 0/2 and --shard 1/2 (scripts/parallel.py), then merge.
"""
import argparse
import json
import sys
import time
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


def stream(root, zips, plan, fn, keep=False, done_marker=None, deadline=None, extract=None):
    """For every category: make sure the zip exists, load its planned sequences, call fn(category, seqs).

    ``extract`` = (test_root, {category: [test video names]}) also extracts those test videos from the
    same zip, so LaSOT is downloaded once for training and testing."""
    for k, (cat, names) in enumerate(plan.items()):
        if done_marker and done_marker(cat):
            print(f"[{k + 1}/{len(plan)}] {cat}: done already")
            continue
        if deadline is not None and time.time() > deadline:
            print(f"deadline reached before {cat}; re-run to continue")
            return False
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
        if extract is not None and extract[1].get(cat):
            data.extract_sequences(zp, [n for n in extract[1][cat]
                                        if not (Path(extract[0]) / cat / n / "groundtruth.txt").exists()], extract[0])
        if not keep:
            zp.unlink(missing_ok=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["embed", "identity", "collect", "merge", "fusion", "calibrate", "all"])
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
    ap.add_argument("--shard", default=None, help="i/n: this process handles every n-th category (one per GPU); "
                                                  "run --stage merge afterwards")
    ap.add_argument("--collect-category-step", type=int, default=1,
                    help="collect fusion data from every k-th category (2 halves download + time)")
    ap.add_argument("--extract-test-root", default=None,
                    help="also extract LaSOT test videos into this folder during the embed pass")
    ap.add_argument("--test-protocol", default="full", choices=["full", "mini"])
    ap.add_argument("--hours", type=float, default=None, help="stop before the next category after this many hours")
    args = ap.parse_args()
    deadline = time.time() + 3600 * args.hours if args.hours else None

    art = Path(args.artifacts); art.mkdir(parents=True, exist_ok=True)
    root = Path(args.lasot_root); root.mkdir(parents=True, exist_ok=True)
    zips = root / "_zips"
    cfg = base_config(args.config)
    stages = ["embed", "identity", "collect", "merge", "fusion", "calibrate"] if args.stage == "all" else [args.stage]
    if args.shard and args.stage == "all":
        raise SystemExit("with --shard run the stages one by one (embed / collect per shard, then merge ...)")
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
        plan = {c: plan[c] for c in data.shard(sorted(plan), args.shard)}
        emb_dir.mkdir(exist_ok=True)
        extract = None
        if args.extract_test_root:
            tests = data.read_split(root, "test", data.LASOT_REPO)
            if args.test_protocol == "mini":
                tests = data.mini_protocol(tests, 1)
            by = {}
            for n in tests:
                by.setdefault(n.rsplit("-", 1)[0], []).append(n)
            extract = (args.extract_test_root, by)

        def embed(cat, seqs):
            res = training.collect_identity_embeddings(seqs, embedder, args.frames_per_seq, 2,
                                                      cfg.runtime.max_side, args.seed)
            np.savez_compressed(emb_dir / f"{cat}.npz", **res)
        done_embed = (lambda c: (emb_dir / f"{c}.npz").exists() and
                      (extract is None or all((Path(extract[0]) / c / n / "groundtruth.txt").exists()
                                              for n in extract[1].get(c, []))))
        if not stream(root, zips, plan, embed, args.keep_zips, done_embed, deadline, extract):
            sys.exit(3)       # partial: do not train on incomplete data; re-run to continue

    if "identity" in stages and (args.stage == "identity" or not (art / "identity_head.pt").exists()):
        training.merge_embedding_files(sorted(emb_dir.glob("*.npz")), art / "identity_embeddings.npz")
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
        cats = sorted(plan)[::max(1, args.collect_category_step)]
        plan = {c: plan[c] for c in data.shard(cats, args.shard)}
        part = art / "fusion_parts"; part.mkdir(exist_ok=True)

        def collect(cat, seqs):
            training.collect_fusion_data(seqs, embedder, detector, cfg, part / f"{cat}.csv.gz", head,
                                         args.probes_per_seq, max_side=cfg.runtime.max_side, seed=args.seed,
                                         raw_out_path=part / f"{cat}_raw.csv.gz")
        if not stream(root, zips, plan, collect, args.keep_zips, lambda c: (part / f"{c}_raw.csv.gz").exists(), deadline):
            sys.exit(3)

    if "merge" in stages:
        if list(emb_dir.glob("*.npz")):
            training.merge_embedding_files(sorted(emb_dir.glob("*.npz")), art / "identity_embeddings.npz")
        part = art / "fusion_parts"
        if part.exists():
            _concat(sorted(p for p in part.glob("*.csv.gz") if not p.name.endswith("_raw.csv.gz")),
                    art / "fusion_rows.csv.gz")
            _concat(sorted(part.glob("*_raw.csv.gz")), art / "fusion_rows_raw.csv.gz")

    if "fusion" in stages and (args.stage == "fusion" or not (art / "fusion_rawsiglip.pt").exists()):
        training.train_fusion(art / "fusion_rows.csv.gz", art, seed=args.seed)
        for g in ("appearance", "motion", "geometry", "color", "distractor"):
            training.train_fusion(art / "fusion_rows.csv.gz", art, seed=args.seed,
                                  feature_names=training.knockout(g), tag=f"fusion_no_{g}")
        raw_dir = art / "raw_siglip"
        training.train_fusion(art / "fusion_rows_raw.csv.gz", raw_dir, seed=args.seed)
        (art / "fusion_rawsiglip.pt").write_bytes((raw_dir / "fusion.pt").read_bytes())

    if "calibrate" in stages and (args.stage == "calibrate" or not (art / "calibration_raw.json").exists()):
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
