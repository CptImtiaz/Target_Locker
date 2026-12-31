"""Datasets: LaSOT (training; test split 280 videos), LaSOT_ext (150 videos), the drone test sets UAV20L
(20 long videos), VisDrone-SOT test-dev (35) and DTB70 (70), and a generic folder format.

Expected layout after download (one folder per category, as on Hugging Face):

    <root>/airplane/airplane-1/img/00000001.jpg
                               groundtruth.txt      x,y,w,h per line
                               full_occlusion.txt   0/1 per frame (comma separated)
                               out_of_view.txt      0/1 per frame
                               nlp.txt              language description
    <root>/testing_set.txt  (LaSOT only)

Category zips can be downloaded and only the needed sequences extracted, so the
full 230 GB training set never has to sit on disk.
"""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

LASOT_REPO = "l-lt/LaSOT"
LASOT_EXT_REPO = "l-lt/LaSOT-ext"
DRONE_SETS = {"uav20l": 20, "visdrone": 35, "uavdt": 50}      # the test benchmarks and their number of videos
VIDEOS = {**DRONE_SETS, "dtb70": 70}                          # dtb70: loader kept, no longer in the test
LASOT_EXT_CATEGORIES = ("atv", "badminton", "cosplay", "dancingshoe", "footbag", "frisbee", "jianzi",
                        "lantern", "misc", "opossum", "paddle", "raccoon", "rhino", "skatingshoe", "wingsuit")


# ------------------------------------------------------------------ frames
class FolderFrames:
    def __init__(self, paths):
        self.paths = [str(p) for p in paths]

    def __len__(self):
        return len(self.paths)

    def read(self, i):
        img = cv2.imread(self.paths[i])
        if img is None:
            raise IOError(f"Unreadable frame {self.paths[i]}")
        return img


class ZipFrames:
    def __init__(self, zip_path, members):
        self.zip_path, self.members = str(zip_path), list(members)
        self._zf = None

    def __len__(self):
        return len(self.members)

    def read(self, i):
        if self._zf is None:
            self._zf = zipfile.ZipFile(self.zip_path)
        data = np.frombuffer(self._zf.read(self.members[i]), np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Unreadable frame {self.members[i]} in {self.zip_path}")
        return img


@dataclass
class Sequence:
    name: str
    category: str
    frames: object
    gt: np.ndarray                     # (N, 4) x, y, w, h
    absent: np.ndarray                 # (N,) True where fully occluded or out of view
    description: str = ""
    fps: float = 30.0
    attributes: dict = field(default_factory=dict)
    full_occlusion: np.ndarray | None = None
    out_of_view: np.ndarray | None = None

    def __len__(self):
        return len(self.gt)

    @property
    def visible(self):
        valid = (self.gt[:, 2] > 0) & (self.gt[:, 3] > 0)
        return valid & ~self.absent


# ------------------------------------------------------------- file parsing
def _read_matrix(text: str) -> np.ndarray:
    rows = [re.split(r"[,\s\t]+", ln.strip()) for ln in text.strip().splitlines() if ln.strip()]
    return np.array([[float(v) for v in r[:4]] for r in rows], dtype=np.float64)


def _read_flags(text: str, n: int) -> np.ndarray:
    vals = [v for v in re.split(r"[,\s]+", text.strip()) if v != ""]
    flags = np.zeros(n, bool)
    if vals:
        arr = np.array([int(float(v)) for v in vals[:n]], bool)
        flags[: len(arr)] = arr
    return flags


def _build_sequence(name, category, frames, gt_text, occ_text=None, oov_text=None, nlp_text=""):
    gt = _read_matrix(gt_text)
    n = min(len(gt), len(frames))
    gt = gt[:n]
    occ = _read_flags(occ_text, n) if occ_text else np.zeros(n, bool)
    oov = _read_flags(oov_text, n) if oov_text else np.zeros(n, bool)
    missing = ~np.isfinite(gt).all(1)                 # UAV123/UAV20L: NaN rows = target out of view
    if missing.any():
        oov = oov | missing
        gt = np.where(np.isfinite(gt), gt, 0.0)
    if hasattr(frames, "members"):
        frames.members = frames.members[:n]
    if hasattr(frames, "paths"):
        frames.paths = frames.paths[:n]
    seq = Sequence(name, category, frames, gt, occ | oov, (nlp_text or "").strip(),
                   full_occlusion=occ, out_of_view=oov)
    seq.attributes = derive_attributes(seq)
    return seq


def load_sequence_folder(seq_dir: Path, category: str | None = None) -> Sequence:
    seq_dir = Path(seq_dir)
    name = seq_dir.name
    category = category or name.rsplit("-", 1)[0]
    img_dir = seq_dir / "img" if (seq_dir / "img").is_dir() else seq_dir
    paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    gt_file = next((seq_dir / f for f in ("groundtruth.txt", "groundtruth_rect.txt") if (seq_dir / f).exists()), None)
    if gt_file is None:
        raise FileNotFoundError(f"No groundtruth in {seq_dir}")
    read = lambda f: (seq_dir / f).read_text() if (seq_dir / f).exists() else None  # noqa: E731
    return _build_sequence(name, category, FolderFrames(paths), gt_file.read_text(),
                           read("full_occlusion.txt"), read("out_of_view.txt"), read("nlp.txt") or "")


def load_sequence_zip(zip_path: Path, name: str) -> Sequence:
    category = name.rsplit("-", 1)[0]
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        pat = re.compile(rf"(^|.*/){re.escape(name)}/")
        mine = [m for m in names if pat.match(m)]
        if not mine:
            raise FileNotFoundError(f"{name} not in {zip_path}")
        prefix = pat.match(mine[0]).group(0)
        imgs = sorted(m for m in mine if re.search(r"/img/[^/]+\.(jpg|jpeg|png)$", m, re.I))
        read = lambda f: zf.read(prefix + f).decode() if prefix + f in names else None  # noqa: E731
        gt = read("groundtruth.txt")
        return _build_sequence(name, category, ZipFrames(zip_path, imgs), gt,
                               read("full_occlusion.txt"), read("out_of_view.txt"), read("nlp.txt") or "")


# ------------------------------------------------------------- attributes
def derive_attributes(seq: Sequence) -> dict:
    """Challenge attributes computed from the annotations (documented in the README).

    FOC full occlusion, OV out of view, SV scale variation (area ratio > 4),
    ARC aspect-ratio change (ratio range > 2), FM fast motion (centre moves more
    than the box size between consecutive visible frames), LR low resolution
    (some visible box smaller than 1000 px^2), LONG (> 3000 frames),
    LONG_ABS (an absence of at least 100 consecutive frames).
    """
    gt, vis = seq.gt, seq.visible
    attrs = {"FOC": False, "OV": False, "SV": False, "ARC": False, "FM": False, "LR": False,
             "LONG": len(gt) > 3000, "LONG_ABS": False}
    attrs["FOC"] = bool(seq.full_occlusion.any()) if seq.full_occlusion is not None else bool(seq.absent.any())
    attrs["OV"] = bool(seq.out_of_view.any()) if seq.out_of_view is not None else False
    if seq.full_occlusion is None and seq.out_of_view is not None:   # single absence label (UAV20L)
        attrs["FOC"] = False
    if vis.sum() >= 2:
        g = gt[vis]
        area = g[:, 2] * g[:, 3]
        ar = g[:, 2] / np.maximum(g[:, 3], 1e-6)
        attrs["SV"] = bool(area.max() / max(area.min(), 1e-6) > 4)
        attrs["ARC"] = bool(ar.max() / max(ar.min(), 1e-6) > 2)
        attrs["LR"] = bool(area.min() < 1000)
        c = g[:, :2] + g[:, 2:] / 2
        idx = np.nonzero(vis)[0]
        consecutive = np.diff(idx) == 1
        step = np.linalg.norm(np.diff(c, axis=0), axis=1)[consecutive]
        size = np.sqrt(area[:-1][consecutive])
        attrs["FM"] = bool((step > size).any()) if len(step) else False
    # absence segments
    runs, run = [], 0
    for a in seq.absent:
        run = run + 1 if a else 0
        runs.append(run)
    attrs["LONG_ABS"] = bool(max(runs, default=0) >= 100)
    return attrs


# ---------------------------------------------------------------- datasets
class Dataset:
    def __init__(self, name: str, sequences: list[str], loader):
        self.name = name
        self.names = list(sequences)
        self._loader = loader

    def __len__(self):
        return len(self.names)

    def __iter__(self):
        for n in self.names:
            yield self._loader(n)

    def load(self, name) -> Sequence:
        return self._loader(name)

    def subset(self, names) -> "Dataset":
        keep = [n for n in self.names if n in set(names)]
        return Dataset(self.name, keep, self._loader)


def _resolver(root: Path, zip_dir: Path | None):
    def load(name):
        category = name.rsplit("-", 1)[0]
        folder = root / category / name
        if folder.is_dir():
            return load_sequence_folder(folder, category)
        if (root / name).is_dir():
            return load_sequence_folder(root / name, category)
        if zip_dir is not None and (zip_dir / f"{category}.zip").exists():
            return load_sequence_zip(zip_dir / f"{category}.zip", name)
        raise FileNotFoundError(f"Sequence {name} not found under {root} or {zip_dir}")
    return load


def read_split(root: Path, split: str, repo_id: str = LASOT_REPO) -> list[str]:
    fname = {"test": "testing_set.txt", "train": "training_set.txt"}[split]
    path = Path(root) / fname
    if not path.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download(repo_id, fname, repo_type="dataset", local_dir=str(root))
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def lasot(root, split="test", zip_dir=None) -> Dataset:
    root = Path(root)
    return Dataset(f"LaSOT-{split}", read_split(root, split), _resolver(root, Path(zip_dir) if zip_dir else None))


def lasot_ext(root, zip_dir=None, categories=LASOT_EXT_CATEGORIES) -> Dataset:
    root = Path(root)
    names = []
    for c in categories:
        names += [f"{c}-{i}" for i in range(1, 11)]
    return Dataset("LaSOT_ext", names, _resolver(root, Path(zip_dir) if zip_dir else None))


def folder_dataset(root, name="custom") -> Dataset:
    root = Path(root)
    seqs = sorted(p.name for p in root.iterdir() if p.is_dir())
    return Dataset(name, seqs, lambda n: load_sequence_folder(root / n))


# ------------------------------------------------------------------ UAV20L
def _find_dir(root: Path, pattern: str):
    hits = sorted(p for p in Path(root).glob(pattern) if p.is_dir())
    return hits[0] if hits else None


def uav20l(root) -> Dataset:
    """UAV20L (Mueller et al., ECCV 2016): 20 long aerial videos from the UAV123 release.

    Layout inside the official Dataset_UAV123.zip (extracted under <root>):
        .../anno/UAV20L/<name>.txt         x,y,w,h per frame, NaN rows = target out of view
        .../data_seq/UAV123/<name>/000001.jpg
    """
    root = Path(root)
    anno = _find_dir(root, "**/anno/UAV20L")
    frames_root = _find_dir(root, "**/data_seq/UAV123")
    if anno is None or frames_root is None:
        raise FileNotFoundError(f"UAV20L not found under {root} (need anno/UAV20L and data_seq/UAV123)")
    names = sorted(p.stem for p in anno.glob("*.txt"))

    def load(name):
        img_dir = frames_root / name
        paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        seq = _build_sequence(name, re.sub(r"\d+$", "", name) or name, FolderFrames(paths),
                              (anno / f"{name}.txt").read_text())
        seq.full_occlusion = None                     # UAV20L has one absence label (NaN rows)
        seq.attributes = derive_attributes(seq)
        return seq
    return Dataset("UAV20L", names, load)


# ------------------------------------------------------------ VisDrone-SOT, DTB70
def visdrone(root) -> Dataset:
    """VisDrone-SOT2019 test-dev: annotations/<name>.txt (x,y,w,h) and sequences/<name>/img0000001.jpg.

    Every frame has a box, also when the target is hidden: there is no absence label."""
    root = Path(root)
    names = sorted(p.stem for p in (root / "annotations").glob("*.txt"))
    if not names:
        raise FileNotFoundError(f"VisDrone-SOT not found under {root} (need annotations/ and sequences/)")

    def load(name):
        paths = sorted((root / "sequences" / name).glob("*.jpg"))
        return _build_sequence(name, "drone", FolderFrames(paths), (root / "annotations" / f"{name}.txt").read_text())
    return Dataset("VisDrone-SOT", names, load)


def uavdt(root) -> Dataset:
    """UAVDT-SOT (Du et al., ECCV 2018), 50 videos: anno/<name>_gt.txt (x,y,w,h) and sequences/<name>/img000001.jpg.

    Every frame has a box: there is no absence label."""
    root = Path(root)
    names = sorted(p.name[:-7] for p in (root / "anno").glob("*_gt.txt"))
    if not names:
        raise FileNotFoundError(f"UAVDT-SOT not found under {root} (need anno/ and sequences/)")

    def load(name):
        paths = sorted((root / "sequences" / name).glob("*.jpg"))
        return _build_sequence(name, "vehicle", FolderFrames(paths), (root / "anno" / f"{name}_gt.txt").read_text())
    return Dataset("UAVDT-SOT", names, load)


def dtb70(root) -> Dataset:
    """DTB70 (Li and Yeung, AAAI 2017): DTB70/<name>/groundtruth_rect.txt and img/00001.jpg.

    A row 0,0,0,0 means that the target is not in the picture."""
    base = Path(root) / "DTB70"
    names = sorted(p.parent.name for p in base.glob("*/groundtruth_rect.txt"))
    if not names:
        raise FileNotFoundError(f"DTB70 not found under {root} (need DTB70/<name>/groundtruth_rect.txt)")

    def load(name):
        seq = load_sequence_folder(base / name, re.sub(r"\d+$", "", name) or name)
        seq.out_of_view = seq.out_of_view | (seq.gt[:, 2] <= 0) | (seq.gt[:, 3] <= 0)
        seq.absent, seq.full_occlusion = seq.out_of_view.copy(), None        # one absence label
        seq.attributes = derive_attributes(seq)
        return seq
    return Dataset("DTB70", names, load)


def get_dataset(name: str, root, zip_dir=None) -> Dataset:
    key = name.lower().replace("-", "_")
    if key in ("lasot", "lasot_test"):
        return lasot(root, "test", zip_dir)
    if key == "lasot_train":
        return lasot(root, "train", zip_dir)
    if key in ("lasot_ext", "lasotext"):
        return lasot_ext(root, zip_dir)
    if key == "uav20l":
        return uav20l(root)
    if key == "visdrone":
        return visdrone(root)
    if key in ("uavdt", "uavdt_sot"):
        return uavdt(root)
    if key == "dtb70":
        return dtb70(root)
    return folder_dataset(root, name)


# ------------------------------------------------------------- downloading
def download_category(repo_id: str, category: str, dest: Path) -> Path:
    from huggingface_hub import hf_hub_download
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(repo_id, f"{category}.zip", repo_type="dataset", local_dir=str(dest)))


def extract_sequences(zip_path: Path, names, root: Path) -> list[Path]:
    """Extract only the listed sequences from a category zip into <root>/<category>/<name>/."""
    root = Path(root)
    out = []
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.namelist()
        for name in names:
            category = name.rsplit("-", 1)[0]
            pat = re.compile(rf"(^|.*/){re.escape(name)}/(.*)$")
            target = root / category / name
            for m in members:
                mt = pat.match(m)
                if not mt or m.endswith("/"):
                    continue
                dst = target / mt.group(2)
                if dst.exists():
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(m) as src, open(dst, "wb") as fh:
                    fh.write(src.read())
            out.append(target)
    return out


def extract_uav20l(zip_path: Path, root: Path) -> list[str]:
    """Extract only the UAV20L annotations and their frame folders from Dataset_UAV123.zip."""
    root = Path(root)
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.namelist()
        annos = [m for m in members if re.search(r"anno/UAV20L/[^/]+\.txt$", m)]
        names = sorted(Path(m).stem for m in annos)
        want = re.compile(r"data_seq/UAV123/(" + "|".join(map(re.escape, names)) + r")/[^/]+$") if names else None
        for m in members:
            if m.endswith("/") or not (m in annos or (want and want.search(m))):
                continue
            dst = root / m
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, open(dst, "wb") as fh:
                fh.write(src.read())
    return names


def mini_protocol(names: list[str], per_category: int = 1) -> list[str]:
    """Deterministic stratified subset: the first ``per_category`` sequences of every category.

    Names without a "-<number>" ending (all drone sets: bird1, uav0000011_00000_s, ...) are all kept."""
    by_cat: dict[str, list[str]] = {}
    for n in names:
        by_cat.setdefault(n.rsplit("-", 1)[0], []).append(n)
    keep = []
    for c in sorted(by_cat):
        numbered = [n for n in by_cat[c] if re.fullmatch(r"-\d+", n[len(c):])]
        keep += [n for n in by_cat[c] if n not in numbered]
        keep += sorted(numbered, key=lambda s: int(s.rsplit("-", 1)[1]))[:per_category]
    return keep


def shard(names: list[str], spec: str | None) -> list[str]:
    """'0/2' -> every 2nd name starting at 0 (balanced split for parallel GPUs)."""
    if not spec:
        return list(names)
    i, n = (int(v) for v in spec.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"bad shard {spec}")
    return list(names)[i::n]


def subsample(names: list[str], every: int = 1) -> list[str]:
    return list(names)[::max(1, int(every))]
