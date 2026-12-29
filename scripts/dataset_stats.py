"""Dataset statistics table + distribution, attribute, visibility-timeline and example-frame figures.

    python scripts/dataset_stats.py --out .../results/report \
        --dataset lasot=/content/data/lasot --dataset lasot_ext=/content/data/lasot_ext
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from target_locker import data  # noqa: E402
from target_locker.dataset_viz import dataset_report  # noqa: E402
from target_locker.report import gt_cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", action="append", required=True, help="name=data_root (repeatable)")
    ap.add_argument("--cache", default=None, help="folder for GT caches (default: <out>/_gt)")
    ap.add_argument("--no-examples", action="store_true")
    args = ap.parse_args()
    cache = Path(args.cache or Path(args.out) / "_gt")
    dss, gts = {}, {}
    for item in args.dataset:
        name, _, root = item.partition("=")
        dss[name] = data.get_dataset(name, root)
        gts[name] = gt_cache(dss[name], cache / f"{name}.pkl")
    dataset_report(dss, gts, args.out, examples=not args.no_examples)
    print(f"written to {args.out}/tables/dataset_statistics.* and {args.out}/figures/dataset_*")


if __name__ == "__main__":
    main()
