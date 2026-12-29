"""Save the extracted test videos as a private Kaggle Dataset, so later sessions attach them
instead of downloading ~200 GB of category zips again.

Needs Kaggle API credentials inside the notebook: add KAGGLE_USERNAME and KAGGLE_KEY as Kaggle
Secrets (Add-ons -> Secrets). They are read here and never printed.

    python scripts/kaggle_publish_data.py --src /kaggle/temp/data --slug target-locker-testdata
"""
import argparse
import json
import os
import subprocess
from pathlib import Path


def credentials():
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return os.environ["KAGGLE_USERNAME"]
    try:
        from kaggle_secrets import UserSecretsClient
        sc = UserSecretsClient()
        os.environ["KAGGLE_USERNAME"] = sc.get_secret("KAGGLE_USERNAME")
        os.environ["KAGGLE_KEY"] = sc.get_secret("KAGGLE_KEY")
        return os.environ["KAGGLE_USERNAME"]
    except Exception as exc:
        raise SystemExit(f"No Kaggle credentials (add KAGGLE_USERNAME / KAGGLE_KEY as Kaggle Secrets): {exc}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder holding lasot/, lasot_ext/, uav20l/")
    ap.add_argument("--slug", default="target-locker-testdata")
    ap.add_argument("--title", default="Target Locker test data (LaSOT mini, LaSOT_ext mini, UAV20L)")
    args = ap.parse_args()
    user = credentials()
    src = Path(args.src)
    for junk in src.glob("*/_zips"):
        subprocess.run(["rm", "-rf", str(junk)], check=False)
    meta = {"title": args.title, "id": f"{user}/{args.slug}", "licenses": [{"name": "other"}]}
    (src / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    exists = subprocess.run(["kaggle", "datasets", "status", f"{user}/{args.slug}"],
                            capture_output=True, text=True).returncode == 0
    cmd = (["kaggle", "datasets", "version", "-p", str(src), "-m", "update", "-r", "tar", "-q"] if exists else
           ["kaggle", "datasets", "create", "-p", str(src), "-r", "tar", "-q"])   # private by default
    print("running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f"published {user}/{args.slug} (private). Attach it to the kernel as a dataset source.")


if __name__ == "__main__":
    main()
