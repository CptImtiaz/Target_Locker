"""Print (and save as JSON) what is finished and what is left, for planning the next GPU session.

    python scripts/status.py --work /content/drive/MyDrive/target_locker_budget --data-root /content/tl/data
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from target_locker import data  # noqa: E402
from target_locker.experiments import load_experiments  # noqa: E402

DATASETS = ("lasot", "lasot_ext", "uav20l")
TRAIN_FILES = {"identity_head": "identity_head.pt", "fusion": "fusion.pt", "fusion_raw": "fusion_rawsiglip.pt",
               "calibration": "calibration.json", "calibration_raw": "calibration_raw.json"}


def expected_videos(name, root, protocol, subsample=1):
    try:
        ds = data.get_dataset(name, root)
    except Exception as exc:                        # data not prepared (or split file unreachable)
        print(f"{name}: {exc.__class__.__name__}: {exc}", file=sys.stderr)
        return None
    names = data.mini_protocol(ds.names, 1) if protocol == "mini" else ds.names
    return data.subsample(names, subsample)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="folder with artifacts/ and results/")
    ap.add_argument("--data-root", required=True, help="folder containing lasot/, lasot_ext/, uav20l/")
    ap.add_argument("--protocol", default="mini")
    ap.add_argument("--ablation-subsample", type=int, default=2)
    args = ap.parse_args()
    work, root = Path(args.work), Path(args.data_root)
    art, runs = work / "artifacts", work / "results" / "runs"
    exp = load_experiments(artifacts=str(art))
    status = {"training": {k: (art / v).exists() for k, v in TRAIN_FILES.items()}, "runs": {}, "left": []}
    for ds in DATASETS:
        for group, names, sub, prefix in (("main", list(exp["main"]), 1, ""),
                                          ("external", exp["external"], 1, "external_"),
                                          ("ablation_core", exp["ablation_core"], args.ablation_subsample, "abl__")):
            want = expected_videos(ds, root / ds, args.protocol, sub)
            if want is None:
                status["left"].append(f"{ds}: data missing under {root / ds}")
                continue
            for v in names:
                d = runs / ds / f"{prefix}{v}"
                done = sum((d / f"{n}_meta.json").exists() for n in want)
                status["runs"][f"{ds}/{prefix}{v}"] = f"{done}/{len(want)}"
                if done < len(want):
                    status["left"].append(f"{ds} {group} {v}: {len(want) - done} videos")
    status["report"] = (work / "results" / "report" / "summary.md").exists()
    status["all_done"] = all(status["training"].values()) and not status["left"] and status["report"]
    (work / "status.json").write_text(json.dumps(status, indent=1))
    print(json.dumps(status, indent=1))


if __name__ == "__main__":
    main()
