"""Keep a local results folder in step with a Google Drive folder, for machines that cannot mount Drive (Kaggle).

    drive = Drive(client_id, client_secret, refresh_token)      # OAuth scope: https://www.googleapis.com/auth/drive
    sync = Sync(drive, drive.find_folder("target_locker_budget"), "/kaggle/temp/work")
    sync.pull()             # trained models and finished videos
    sync.start()            # uploads new results in the background
    ...
    sync.stop()             # last upload; raises if something could not be saved

Nothing is ever deleted on Drive. A video's ``_meta.json`` marks it as finished, so it is uploaded last.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

FOLDER = "application/vnd.google-apps.folder"
SKIP = ("artifacts/identity_embeddings", "artifacts/identity_embeddings.npz", "artifacts/fusion_parts")  # only for training
RUNS = "results/runs/"
SIDE_FILES = ("_conf.txt", "_identity.txt", "_state.txt", "_search.jsonl.gz", "_meta.json", ".txt")


class DriveError(RuntimeError):
    pass


class Drive:
    def __init__(self, client_id, client_secret, refresh_token, api="https://www.googleapis.com",
                 token_url="https://oauth2.googleapis.com/token", tries=6, wait=2.0):
        self._auth = {"client_id": client_id.strip(), "client_secret": client_secret.strip(),
                      "refresh_token": refresh_token.strip(), "grant_type": "refresh_token"}
        self.api, self.token_url, self.tries, self.wait = api, token_url, tries, wait
        self._token, self._expires, self._lock, self._local = None, 0.0, threading.Lock(), threading.local()

    def _session(self):
        if not hasattr(self._local, "s"):
            self._local.s = requests.Session()
        return self._local.s

    def _access_token(self, refresh=False):
        with self._lock:
            if refresh or time.time() > self._expires - 120:
                for k in range(self.tries):
                    try:
                        r = self._session().post(self.token_url, data=self._auth, timeout=60)
                    except requests.RequestException as exc:
                        err = type(exc).__name__
                    else:
                        if r.status_code == 200:
                            body = r.json()
                            self._token = body["access_token"]
                            self._expires = time.time() + float(body.get("expires_in", 3600))
                            break
                        err = r.json().get("error", r.status_code) if "json" in r.headers.get("content-type", "") else r.status_code
                        if r.status_code in (400, 401, 403):
                            raise DriveError(f"Google refused the Drive key ({err}). Make a new refresh token and update the "
                                             "secrets. Keys of an app in 'Testing' mode expire after 7 days.")
                    time.sleep(self.wait * 2 ** k)
                else:
                    raise DriveError(f"could not reach Google to sign in ({err})")
            return self._token

    def call(self, method, path, ok=(200,), **kw):
        err, refresh = "", False
        for k in range(self.tries):
            headers = dict(kw.pop("headers", {}) or {})
            token = self._access_token(refresh)
            refresh = False
            try:
                r = self._session().request(method, self.api + path, timeout=300,
                                            headers={**headers, "Authorization": f"Bearer {token}"}, **kw)
            except requests.RequestException as exc:
                err = type(exc).__name__
            else:
                if r.status_code in ok:
                    return r
                err = f"HTTP {r.status_code}"
                limited = r.status_code == 403 and "ateLimitExceeded" in r.text
                if r.status_code == 401:
                    refresh = True
                elif not (limited or r.status_code == 429 or r.status_code >= 500):
                    break
            kw["headers"] = headers
            if k + 1 < self.tries:
                time.sleep(0 if refresh else self.wait * 2 ** k)
        exc = DriveError(f"Drive {method} failed: {err}")
        exc.status = err
        raise exc

    def query(self, q, fields="id,name,mimeType,md5Checksum,modifiedTime"):
        out, page = [], None
        while True:
            params = {"q": q, "pageSize": 1000, "fields": f"nextPageToken,files({fields})",
                      "supportsAllDrives": "true", "includeItemsFromAllDrives": "true"}
            if page:
                params["pageToken"] = page
            body = self.call("GET", "/drive/v3/files", params=params).json()
            out += body.get("files", [])
            page = body.get("nextPageToken")
            if not page:
                return out

    def children(self, folder):
        return self.query(f"'{folder}' in parents and trashed=false")

    def find_folder(self, name):
        safe = name.replace("\\", "\\\\").replace("'", "\\'")
        found = self.query(f"name='{safe}' and mimeType='{FOLDER}' and trashed=false")
        if not found:
            raise DriveError(f"no folder called {name} is visible. The key must belong to the Google account that has it "
                             "and allow the scope https://www.googleapis.com/auth/drive (not drive.file).")
        full = [f for f in found if any(c["name"] == "artifacts" for c in self.children(f["id"]))]
        if len(full) != 1:
            raise DriveError(f"{len(full)} of the {len(found)} folders called {name} contain an 'artifacts' folder; "
                             "exactly one is needed. Set DRIVE_FOLDER_ID to the right one.")
        return full[0]["id"]

    def download(self, file_id):
        return self.call("GET", f"/drive/v3/files/{file_id}", params={"alt": "media", "supportsAllDrives": "true"}).content

    def make_folder(self, name, parent):
        return self.call("POST", "/drive/v3/files", params={"fields": "id", "supportsAllDrives": "true"},
                         json={"name": name, "mimeType": FOLDER, "parents": [parent]}).json()["id"]

    def create(self, name, parent, body):
        edge = "tl" + hashlib.md5(body).hexdigest()
        meta = json.dumps({"name": name, "parents": [parent]})
        data = (f"--{edge}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n{meta}\r\n"
                f"--{edge}\r\nContent-Type: application/octet-stream\r\n\r\n").encode() + body + f"\r\n--{edge}--".encode()
        return self.call("POST", "/upload/drive/v3/files", data=data,
                         params={"uploadType": "multipart", "fields": "id,md5Checksum", "supportsAllDrives": "true"},
                         headers={"Content-Type": f"multipart/related; boundary={edge}"}).json()

    def update(self, file_id, body):
        return self.call("PATCH", f"/upload/drive/v3/files/{file_id}", data=body,
                         params={"uploadType": "media", "fields": "id,md5Checksum", "supportsAllDrives": "true"},
                         headers={"Content-Type": "application/octet-stream"}).json()


def _video_of(rel):
    """'results/runs/lasot/x/cat-1_conf.txt' -> 'results/runs/lasot/x/cat-1'; None for any other file."""
    if rel.startswith(RUNS) and not rel.endswith("_error.txt"):
        for end in SIDE_FILES:
            if rel.endswith(end):
                return rel[: -len(end)]
    return None


class Sync:
    def __init__(self, drive, root_id, local, log=print):
        self.drive, self.local, self.log = drive, Path(local), log
        self.folders, self.files, self.seen = {"": root_id}, {}, {}
        self.newest_result = ""
        self._lock, self._stop, self._thread = threading.Lock(), threading.Event(), None

    # ------------------------------------------------------------- Drive -> local
    def _skip(self, rel):
        top = rel.split("/")
        return rel in SKIP or any("_before_fix_" in p for p in top) or top[0] == "speedcheck"

    def _walk(self):
        """Files by relative path. Folders of the same name are merged; the newest copy of a file wins."""
        level = [("", self.folders[""])]
        while level:
            with ThreadPoolExecutor(8) as pool:
                found = list(pool.map(lambda x: self.drive.children(x[1]), level))
            nxt = []
            for (base, _), items in zip(level, found):
                for f in items:
                    rel = f"{base}/{f['name']}" if base else f["name"]
                    if self._skip(rel):
                        continue
                    if f["mimeType"] == FOLDER:
                        self.folders.setdefault(rel, f["id"])
                        nxt.append((rel, f["id"]))
                    elif "md5Checksum" in f:                              # a real file, not a Google document
                        old = self.files.get(rel)
                        if old is None or f["modifiedTime"] > old["modifiedTime"]:
                            self.files[rel] = f
            level = nxt

    def pull(self):
        self._walk()
        finished = {_video_of(r) for r in self.files if r.endswith("_meta.json")}
        want = [r for r in self.files if _video_of(r) is None or _video_of(r) in finished]
        self.newest_result = max((f["modifiedTime"] for r, f in self.files.items() if r.startswith(RUNS)), default="")

        def get(rel):
            dst, md5 = self.local / rel, self.files[rel]["md5Checksum"]
            if not (dst.exists() and hashlib.md5(dst.read_bytes()).hexdigest() == md5):
                body = self.drive.download(self.files[rel]["id"])
                if hashlib.md5(body).hexdigest() != md5:
                    raise DriveError(f"download of {rel} is damaged")
                dst.parent.mkdir(parents=True, exist_ok=True)
                part = dst.with_name(dst.name + ".part")
                part.write_bytes(body)
                part.replace(dst)
            st = dst.stat()
            self.seen[rel] = (st.st_size, st.st_mtime_ns)
        # finished markers last, so an interrupted pull never leaves a video that only looks finished
        for last in (False, True):
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(get, [r for r in want if r.endswith("_meta.json") == last]))
        n = sum(r.startswith(RUNS) and r.endswith("_meta.json") for r in want)
        self.log(f"from Drive: {len(want)} files, {n} finished video runs")
        return n

    # ------------------------------------------------------------- local -> Drive
    def _folder(self, rel):
        if rel not in self.folders:
            base, _, name = rel.rpartition("/")
            self.folders[rel] = self.drive.make_folder(name, self._folder(base))
        return self.folders[rel]

    def _put(self, rel, body):
        md5, old = hashlib.md5(body).hexdigest(), self.files.get(rel)
        if old and old["md5Checksum"] == md5:
            return False
        res = None
        if old:
            try:
                res = self.drive.update(old["id"], body)
            except DriveError as exc:                    # owned by another account or gone: write a new copy
                if getattr(exc, "status", "") not in ("HTTP 403", "HTTP 404"):
                    raise
        if res is None:
            base, _, name = rel.rpartition("/")
            res = self.drive.create(name, self._folder(base), body)
        if res.get("md5Checksum") != md5:
            raise DriveError(f"upload of {rel} is damaged")
        self.files[rel] = {"id": res["id"], "md5Checksum": md5, "modifiedTime": ""}
        return True

    def push(self):
        """Upload new and changed files; returns how many. Unfinished videos are left out."""
        with self._lock:
            todo, sent = [], 0
            for p in self.local.rglob("*"):
                rel = p.relative_to(self.local).as_posix()
                if not p.is_file() or p.suffix in (".part", ".pkl") or any(
                        self._skip("/".join(rel.split("/")[:k])) for k in range(1, rel.count("/") + 2)):
                    continue
                video = _video_of(rel)
                if video and not (self.local / f"{video}_meta.json").exists():
                    continue
                st = p.stat()
                if self.seen.get(rel) != (st.st_size, st.st_mtime_ns):
                    todo.append((rel.endswith("_meta.json"), rel, p, (st.st_size, st.st_mtime_ns)))
            for is_meta, rel, p, stamp in sorted(todo, key=lambda x: x[:2]):
                body = p.read_bytes()
                if p.suffix == ".json":
                    try:
                        json.loads(body)
                    except ValueError:                   # still being written: next round
                        continue
                sent += self._put(rel, body)
                self.seen[rel] = stamp
            return sent

    def start(self, every=60):
        def loop():
            while not self._stop.wait(every):
                try:
                    self.push()
                except Exception as exc:                 # try again next round; stop() reports a lasting problem
                    self.log(f"Drive upload problem, will try again: {exc}")
        self._stop.clear()
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join()
            self._thread = None
        return self.push()
