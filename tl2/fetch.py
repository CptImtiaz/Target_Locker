"""Get single pictures out of the very large dataset zips on Hugging Face, without downloading the zips."""
from __future__ import annotations

import io
import json
import struct
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests

LASOT = "l-lt/LaSOT"
VISDRONE = "https://huggingface.co/datasets/huseyincavus/visdrone2019-sot/resolve/b1186c35734691ce3af2a14e4d1701f5d8ad078b/visdrone2019-sot.zip"
SLOTS = threading.Semaphore(16)


class RemoteZip(io.RawIOBase):
    """Reads byte ranges. The address of the file is looked up once and again only when it has expired."""

    def __init__(self, url):
        self.url, self.pos, self.lock, self.direct, self.local = url, 0, threading.Lock(), None, threading.local()
        self.size = None
        self.head = (0, b"")
        self.size = int(self._get(0, 1)[1].headers["Content-Range"].rsplit("/", 1)[1])
        tail = max(0, self.size - (4 << 20))
        self.head = (tail, self._get(tail, self.size)[0])          # the table of contents is at the end
        self.names = {i.filename: i for i in zipfile.ZipFile(self).infolist()}

    def _session(self):
        if not hasattr(self.local, "s"):
            self.local.s = requests.Session()
        return self.local.s

    def _get(self, a, b):
        for k in range(9):
            try:
                with self.lock:
                    if self.direct is None:
                        r = self._session().get(self.url, headers={"Range": "bytes=0-0"}, timeout=60, stream=True)
                        r.raise_for_status(); self.direct = r.url; r.close()
                    url = self.direct
                with SLOTS:
                    r = self._session().get(url, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=60)
                r.raise_for_status()
                if r.status_code != 206 or len(r.content) != b - a:
                    raise IOError(f"got {len(r.content)} of {b - a} bytes (status {r.status_code})")
                return r.content, r
            except (requests.RequestException, IOError) as e:
                self.direct = None
                if k == 8:
                    raise IOError(f"download failed: {type(e).__name__}") from None
                time.sleep(min(60, 2 ** k))

    # what zipfile needs to read the table of contents
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, o, w=0):
        self.pos = o if w == 0 else self.pos + o if w == 1 else self.size + o
        return self.pos
    def read(self, n=-1):
        a, b = self.pos, self.size if n is None or n < 0 else min(self.size, self.pos + n)
        self.pos = b
        if b <= a:
            return b""
        s, data = self.head
        return data[a - s:b - s] if a >= s else self._get(a, b)[0]

    def member(self, name):
        i = self.names[name]
        a, n = i.header_offset, 30 + len(name.encode()) + 300 + i.compress_size
        raw = self._get(a, min(self.size, a + n))[0]
        nl, xl = struct.unpack("<HH", raw[26:30])
        start = 30 + nl + xl
        raw = raw[start:start + i.compress_size] if len(raw) >= start + i.compress_size else self._get(a + start, a + start + i.compress_size)[0]
        out = raw if i.compress_type == 0 else zlib.decompress(raw, -15)
        if zlib.crc32(out) != i.CRC:
            raise IOError(f"{name}: damaged")
        return out


def matrix(text):
    return np.array([[float(v) for v in l.replace("\t", ",").split(",")] for l in text.strip().splitlines()])


def flags(text, n):
    f = np.array([int(float(v)) for v in text.replace("\n", ",").split(",") if v.strip()], bool)
    assert len(f) == n
    return f


def choose_frames(absent, box, count, rng):
    """Spread over the video; some while the target is gone and some right after it came back."""
    n = len(absent)
    ok = ~absent & (box[:, 2] > 2) & (box[:, 3] > 2)
    seen, gone = np.flatnonzero(ok), np.flatnonzero(absent)
    if len(seen) < 4:
        return []
    back = np.flatnonzero(ok[1:] & absent[:-1]) + 1
    pick = set(rng.choice(back, min(len(back), 2), replace=False)) | set(rng.choice(gone, min(len(gone), count // 5), replace=False))
    parts = np.array_split(seen, count - len(pick))
    return sorted(int(v) for v in pick | {int(rng.choice(p)) for p in parts if len(p)})


def small(data, limit=1280):
    """JPEG with at most ``limit`` pixels on the long side, and the scale."""
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise IOError("not a picture")
    k = limit / max(im.shape[:2])
    if k >= 1:
        return data, 1.0
    im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes(), k


def one_video(z, name, kind, files, texts, out, count):
    d = Path(out) / f"{kind}_{name}"
    if (d / "info.json").exists():
        return True
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    box = matrix(z.member(texts[0]).decode())
    n = len(box)
    absent = (box[:, 2] <= 0) | (box[:, 3] <= 0)
    for t in texts[1:]:
        absent |= flags(z.member(t).decode(), n)
    if len(files) != n:
        raise IOError(f"{name}: {len(files)} pictures, {n} boxes")
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in choose_frames(absent, box, count, rng):
        data, k = small(z.member(files[i]))
        (d / f"{i:06d}.jpg").write_bytes(data)
        x, y, w, h = (box[i] * k).tolist()
        rows.append({"frame": i, "there": bool(not absent[i]), "box": [x, y, x + w, y + h]})
    (d / "info.json").write_text(json.dumps({"video": name, "kind": kind, "frames": rows}))
    return True


def get_training(out, exclude, lasot_train, per_category=10, lasot_frames=12, vis_frames=36, threads=8, only=None, log=print):
    """``exclude``: videos that are used for testing. Only official training videos are read."""
    jobs, t0 = [], time.time()
    train = [v for v in sorted(lasot_train) if v not in exclude]
    cats = sorted({v.rsplit("-", 1)[0] for v in train})[:only]

    def category(c):
        names = [v for v in train if v.rsplit("-", 1)[0] == c]
        names = [names[i] for i in np.random.default_rng(zlib.crc32(c.encode())).permutation(len(names))[:per_category]]
        if all((Path(out) / f"lasot_{v}" / "info.json").exists() for v in names):
            return 0
        z = RemoteZip(f"https://huggingface.co/datasets/{LASOT}/resolve/main/{c}.zip")
        good = 0
        for v in names:
            mine = [m for m in z.names if f"/{v}/" in "/" + m]
            img = sorted(m for m in mine if "/img/" in "/" + m and m.lower().endswith(".jpg"))
            text = [next(m for m in mine if m.endswith(e)) for e in ("groundtruth.txt", "full_occlusion.txt", "out_of_view.txt")]
            good += guarded(z, v, "lasot", img, text, lasot_frames)
        return good

    def guarded(z, v, kind, img, text, count):
        try:
            return one_video(z, v, kind, img, text, out, count)
        except Exception as e:
            log(f"left out {v}: {type(e).__name__} {str(e)[:100]}")
            return False

    def visdrone(pool):
        z = RemoteZip(VISDRONE)
        table = {}
        for m in z.names:
            if "-train" in m and m.endswith(".jpg") and "/sequences/" in m:
                table.setdefault(m.split("/sequences/")[1].split("/")[0], []).append(m)
        notes = {m.rsplit("/", 1)[1][:-4]: m for m in z.names if "-train" in m and "/annotations/" in m and m.endswith(".txt")}
        names = sorted(v for v in table if v in notes and v not in exclude)[:only]
        return [pool.submit(guarded, z, v, "visdrone", sorted(table[v]), [notes[v]], vis_frames) for v in names]

    with ThreadPoolExecutor(threads) as pool:
        jobs = visdrone(pool) + [pool.submit(category, c) for c in cats]
        for k, j in enumerate(jobs):
            try:
                j.result()
            except Exception as e:
                log(f"left out: {type(e).__name__} {str(e)[:100]}")
            if k % 20 == 19:
                log(f"{k + 1} of {len(jobs)} parts, {(time.time() - t0) / 60:.1f} min")
    info = [json.loads(p.read_text()) for p in sorted(Path(out).glob("*/info.json"))]
    bad = {i["video"] for i in info} & set(exclude)
    assert not bad, f"test videos in the training set: {bad}"
    return info
