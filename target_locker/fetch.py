"""Download only the test videos that are needed, out of the online LaSOT / LaSOT_ext category zips."""
from __future__ import annotations

import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import data


def fetch_only_needed(name, root, tmp, protocol="mini", limit=None, workers=4, tries=3) -> list[str]:
    """Read the wanted videos out of the remote zips (about 5% of the bytes of the full zips).

    Every file is checked against the zip's CRC, and a video is moved into place only when it is complete.
    Returns the categories that failed; scripts/prepare_data.py then downloads those zips in full."""
    from huggingface_hub import HfFileSystem
    root, repo = Path(root), {"lasot": data.LASOT_REPO, "lasot_ext": data.LASOT_EXT_REPO}[name]
    root.mkdir(parents=True, exist_ok=True)
    names = data.read_split(root, "test", repo) if name == "lasot" else data.lasot_ext(root).names
    if protocol == "mini":
        names = data.mini_protocol(names, 1)
    by: dict[str, list[str]] = {}
    for n in names[:limit]:
        cat = n.rsplit("-", 1)[0]
        if not (root / cat / n / "groundtruth.txt").exists():
            by.setdefault(cat, []).append(n)

    def one(cat):
        part = Path(tmp) / "fetch" / name / cat
        for k in range(tries):
            shutil.rmtree(part, ignore_errors=True)
            try:
                with HfFileSystem().open(f"datasets/{repo}/{cat}.zip", "rb", block_size=16 << 20) as fh:
                    data.extract_sequences(fh, by[cat], part)
                for n in by[cat]:
                    if not (part / cat / n / "groundtruth.txt").exists():
                        raise FileNotFoundError(f"{n} not in {cat}.zip")
                    (root / cat).mkdir(exist_ok=True)
                    shutil.rmtree(root / cat / n, ignore_errors=True)
                    shutil.move(str(part / cat / n), str(root / cat / n))
                return None
            except Exception as exc:
                err = f"{type(exc).__name__}: {str(exc)[:150]}"
                if k + 1 < tries:
                    time.sleep(5 * (k + 1))
            finally:
                shutil.rmtree(part, ignore_errors=True)
        print(f"  {cat}: {err}", flush=True)
        return cat
    t0 = time.time()
    with ThreadPoolExecutor(workers) as pool:
        failed = [c for c in pool.map(one, sorted(by)) if c]
    print(f"{name}: {len(by) - len(failed)}/{len(by)} categories fetched in {(time.time() - t0) / 60:.1f} min", flush=True)
    return failed
