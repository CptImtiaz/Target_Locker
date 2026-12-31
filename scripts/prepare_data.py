"""Download the drone test sets, or LaSOT / LaSOT_ext one category at a time, extracting only what is needed.

    python scripts/prepare_data.py --dataset lasot     --root /content/data/lasot
    python scripts/prepare_data.py --dataset lasot_ext --root /content/data/lasot_ext
    python scripts/prepare_data.py --dataset lasot --root ... --protocol mini   # 1 test video per category
    python scripts/prepare_data.py --dataset uav20l --root /content/data/uav20l --uav-zip .../Dataset_UAV123.zip
    python scripts/prepare_data.py --dataset visdrone --root /content/data/visdrone
    python scripts/prepare_data.py --dataset dtb70 --root /content/data/dtb70            # or --source DTB70.zip

LaSOT test = 280 videos (4 per category) from 70 category zips (~3-5 GB each).
With --delete-zips (default) each zip is removed after its test videos are extracted.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from target_locker import data  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["lasot", "lasot_ext", "uav20l", "visdrone", "dtb70"])
    ap.add_argument("--source", default=None, help="visdrone, dtb70: local zip (dtb70: or folder) instead of a download")
    ap.add_argument("--uav-zip", default=None, help="uav20l: path to the official Dataset_UAV123.zip")
    ap.add_argument("--root", required=True)
    ap.add_argument("--zip-dir", default=None, help="where zips are downloaded (default <root>/_zips)")
    ap.add_argument("--protocol", default="full", choices=["full", "mini"])
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--keep-zips", action="store_true")
    args = ap.parse_args()
    root = Path(args.root); root.mkdir(parents=True, exist_ok=True)
    zips = Path(args.zip_dir or root / "_zips")
    if args.dataset == "uav20l":
        if not args.uav_zip:
            raise SystemExit("UAV20L has no automatic download. Get Dataset_UAV123.zip from "
                             "https://cemse.kaust.edu.sa/ivul/uav123 (Google Drive / FTP, password uav123), "
                             "then pass --uav-zip /path/Dataset_UAV123.zip")
        names = data.extract_uav20l(args.uav_zip, root)
        (root / "prepared_full.txt").write_text("\n".join(names))
        print(f"done: {len(names)} UAV20L videos under {root}")
        return
    if args.dataset in ("visdrone", "dtb70"):
        from target_locker.fetch import fetch_visdrone, get_dtb70
        names = (fetch_visdrone(root, zips, source=args.source) if args.dataset == "visdrone"
                 else get_dtb70(root, args.source))
        if len(names) != data.DRONE_SETS[args.dataset]:
            raise SystemExit(f"{args.dataset}: {len(names)} videos instead of {data.DRONE_SETS[args.dataset]}")
        (root / "prepared_full.txt").write_text("\n".join(names))
        print(f"done: {len(names)} {args.dataset} videos under {root}")
        return
    if args.dataset == "lasot":
        names = data.read_split(root, "test", data.LASOT_REPO)
        repo = data.LASOT_REPO
    else:
        names = data.lasot_ext(root).names
        repo = data.LASOT_EXT_REPO
    if args.protocol == "mini":
        names = data.mini_protocol(names, 1)
    by_cat = {}
    for n in names:
        by_cat.setdefault(n.rsplit("-", 1)[0], []).append(n)
    cats = args.categories or sorted(by_cat)
    for k, c in enumerate(cats):
        todo = [n for n in by_cat.get(c, []) if not (root / c / n / "groundtruth.txt").exists()]
        if not todo:
            print(f"[{k + 1}/{len(cats)}] {c}: already prepared")
            continue
        print(f"[{k + 1}/{len(cats)}] {c}: downloading ...", flush=True)
        zp = data.download_category(repo, c, zips)
        data.extract_sequences(zp, todo, root)
        if not args.keep_zips:
            zp.unlink(missing_ok=True)
        print(f"    extracted {len(todo)} sequences", flush=True)
    (root / f"prepared_{args.protocol}.txt").write_text("\n".join(names))
    print(f"done: {len(names)} sequences under {root}")


if __name__ == "__main__":
    main()
