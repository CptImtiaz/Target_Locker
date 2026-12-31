"""Download only the test videos that are needed, out of the online zips (VisDrone-SOT, DTB70, LaSOT, LaSOT_ext)."""
from __future__ import annotations

import shutil
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import data

VISDRONE_ZIP = "datasets/huseyincavus/visdrone2019-sot@b1186c35734691ce3af2a14e4d1701f5d8ad078b/visdrone2019-sot.zip"
VISDRONE_PART = "VisDrone2019-SOT-test-dev/VisDrone2019-SOT-test-dev/"
DTB70_KAGGLE = "galaxythereal/dtb70-sot"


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


def fetch_visdrone(root, tmp, limit=None, workers=6, tries=3, source=None) -> list[str]:
    """Read only the 35 test-dev videos (12 GB) out of the 73 GB zip of VisDrone-SOT2019.

    Every file is checked against the zip's CRC and every video against its number of boxes. A finished video
    is kept, so an interrupted download continues. ``source`` is a local copy of the zip (default: Hugging Face)."""
    root, part, local = Path(root), Path(tmp) / "fetch" / "visdrone", threading.local()
    for d in ("annotations", "sequences"):
        (root / d).mkdir(parents=True, exist_ok=True)

    def archive():                                      # one connection per thread
        if getattr(local, "zf", None) is None:
            if source is None:
                from huggingface_hub import HfFileSystem
                local.zf = zipfile.ZipFile(HfFileSystem().open(VISDRONE_ZIP, "rb", block_size=16 << 20))
            else:
                local.zf = zipfile.ZipFile(source)
        return local.zf
    frames: dict[str, list[str]] = {}
    names = []
    for m in archive().namelist():
        if m.startswith(VISDRONE_PART + "annotations/") and m.endswith(".txt"):
            names.append(Path(m).stem)
        elif m.startswith(VISDRONE_PART + "sequences/") and m.endswith(".jpg"):
            frames.setdefault(m.split("/")[3], []).append(m)
    names = sorted(names)
    if source is None and len(names) != data.DRONE_SETS["visdrone"]:
        raise RuntimeError(f"expected 35 VisDrone-SOT test-dev videos, found {len(names)}")

    def one(name):
        gt = root / "annotations" / f"{name}.txt"       # written last: marks a complete video
        if gt.exists():
            return
        for k in range(tries):
            tmp_dir = part / name
            shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True)
            try:
                zf = archive()
                boxes = zf.read(f"{VISDRONE_PART}annotations/{name}.txt").decode()
                if len(boxes.split()) != len(frames.get(name, [])):
                    raise RuntimeError(f"{name}: {len(boxes.split())} boxes, {len(frames.get(name, []))} frames")
                for m in sorted(frames[name]):
                    (tmp_dir / Path(m).name).write_bytes(zf.read(m))
                shutil.rmtree(root / "sequences" / name, ignore_errors=True)
                shutil.move(str(tmp_dir), str(root / "sequences" / name))
                gt.write_text(boxes)
                return
            except Exception:
                local.zf = None                         # open a new connection for the next try
                if k + 1 == tries:
                    raise
                time.sleep(5 * (k + 1))
    t0 = time.time()
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, names[:limit]))
    print(f"visdrone: {len(names[:limit])} videos ready in {(time.time() - t0) / 60:.1f} min", flush=True)
    return names[:limit]


def get_dtb70(root, source=None) -> list[str]:
    """DTB70 from ``source`` (zip or folder), an attached Kaggle dataset, or a download with kagglehub."""
    root = Path(root)
    base = root / "DTB70"
    if source is None and Path("/kaggle/input").exists():
        source = next((p for p in sorted(Path("/kaggle/input").glob("**/DTB70")) if p.is_dir()), None)
    if source is None:
        import kagglehub
        source = kagglehub.dataset_download(DTB70_KAGGLE)
    source = Path(source)
    root.mkdir(parents=True, exist_ok=True)
    if source.is_file():
        part = root / "_part"
        shutil.rmtree(part, ignore_errors=True)
        with zipfile.ZipFile(source) as zf:             # also checks every CRC
            zf.extractall(part)
        shutil.rmtree(base, ignore_errors=True)
        shutil.move(str(part / "DTB70"), str(base))
        shutil.rmtree(part, ignore_errors=True)
    else:
        folder = source if source.name == "DTB70" else source / "DTB70"
        if base.is_symlink():
            base.unlink()
        if not base.exists():
            base.symlink_to(folder.resolve(), target_is_directory=True)
    ds = data.dtb70(root)
    for n in ds.names:
        rows = len([ln for ln in (base / n / "groundtruth_rect.txt").read_text().splitlines() if ln.strip()])
        images = len(list((base / n / "img").glob("*.jpg")))
        if rows != images:
            raise RuntimeError(f"DTB70 {n}: {rows} boxes, {images} frames")
    print(f"dtb70: {len(ds.names)} videos ready", flush=True)
    return ds.names
