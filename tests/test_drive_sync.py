"""Google Drive sync against a small fake Drive server, and the multi-GPU plan runner with a stand-in tracker."""
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from target_locker.drive_sync import FOLDER, Drive, DriveError, Sync

REPO = Path(__file__).resolve().parents[1]


class FakeDrive:
    """Just enough of the Drive v3 REST API. files: id -> dict(name, parent, body|None, t, locked)."""

    def __init__(self):
        self.files, self.n, self.fail, self.order, self.tokens, self.good = {}, 0, [], [], 0, True
        outer, lock = self, threading.RLock()

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def reply(self, code, body):
                raw = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def handle_any(self):
                u = urlparse(self.path)
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                with lock:
                    if u.path == "/token":
                        outer.tokens += 1
                        return self.reply(200, {"access_token": f"t{outer.tokens}", "expires_in": 3600}) if outer.good \
                            else self.reply(400, {"error": "invalid_grant"})
                    if self.headers.get("Authorization") != f"Bearer t{outer.tokens}":
                        return self.reply(401, {})
                    if outer.fail:
                        return self.reply(outer.fail.pop(0), {"error": "x"})
                    fid = u.path.rsplit("/", 1)[1]
                    if self.command == "GET" and u.path == "/drive/v3/files":
                        hits = [f for f in outer.files.values() if outer.match(f, q["q"])]
                        i = int(q.get("pageToken", 0))
                        out = {"files": [outer.meta(f) for f in hits[i:i + 3]]}          # small pages
                        if i + 3 < len(hits):
                            out["nextPageToken"] = str(i + 3)
                        return self.reply(200, out)
                    if self.command == "GET":
                        return self.reply(200, outer.files[fid]["body"])
                    if self.command == "PATCH":
                        if outer.files[fid]["locked"]:
                            return self.reply(403, {})
                        outer.files[fid]["body"] = body
                        outer.order.append(outer.files[fid]["name"])
                        return self.reply(200, outer.meta(outer.files[fid]))
                    if u.path.startswith("/upload"):
                        edge = re.search("boundary=(.+)", self.headers["Content-Type"])[1].encode()
                        meta, data = body.split(b"--" + edge)[1:3]
                        m = json.loads(meta.split(b"\r\n\r\n", 1)[1])
                        f = outer.add(m["name"], m["parents"][0], data.split(b"\r\n\r\n", 1)[1][:-2])
                    else:
                        m = json.loads(body)
                        f = outer.add(m["name"], m["parents"][0])
                    outer.order.append(m["name"])
                    self.reply(200, outer.meta(outer.files[f]))
            do_GET = do_POST = do_PATCH = handle_any

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def match(self, f, q):
        m = re.match(r"'(\w+)' in parents", q)
        return f["parent"] == m[1] if m else f["body"] is None and f["name"] == re.match(r"name='(.+?)'", q)[1]

    def meta(self, f):
        out = {"id": f["id"], "name": f["name"], "mimeType": FOLDER if f["body"] is None else "text/plain",
               "modifiedTime": f"{f['t']:06d}"}
        return out if f["body"] is None else {**out, "md5Checksum": hashlib.md5(f["body"]).hexdigest()}

    def add(self, name, parent="root", body=None, locked=False):
        self.n += 1
        self.files[f"f{self.n}"] = dict(id=f"f{self.n}", name=name, parent=parent, body=body, t=self.n, locked=locked)
        return f"f{self.n}"

    def path(self, rel, body, root, locked=False):
        *dirs, name = rel.split("/")
        for d in dirs:
            root = next((f["id"] for f in self.files.values() if f["parent"] == root and f["name"] == d and f["body"] is None),
                        None) or self.add(d, root)
        return self.add(name, root, body, locked)

    def tree(self, root, base=""):
        out = {}
        for f in self.files.values():
            if f["parent"] == root:
                rel = base + f["name"]
                out.update({rel: f["body"]} if f["body"] is not None else self.tree(f["id"], rel + "/"))
        return out


class TestDriveSync(unittest.TestCase):
    def setUp(self):
        self.fake = FakeDrive()
        self.addCleanup(self.fake.server.shutdown)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = self.fake.add("work")
        for rel in ("artifacts/fusion.pt", "artifacts/identity_embeddings/big.npz", "speedcheck/lasot/a/x-1_meta.json",
                    "results/runs_before_fix_1/uav20l/a/old_meta.json", "attention.json"):
            self.fake.path(rel, b"{}" + rel.encode(), self.root)
        for end in (".txt", "_conf.txt", "_meta.json"):
            self.fake.path(f"results/runs/uav20l/sam2_only/bike1{end}", b"{}", self.root)
        self.fake.path("results/runs/uav20l/sam2_only/cut1.txt", b"half", self.root)

    def sync(self, name="local"):
        self.logs = []
        d = Drive(" id ", "secret", "refresh\n", self.fake.url, self.fake.url + "/token", wait=0)
        return Sync(d, d.find_folder("work"), self.tmp / name, self.logs.append)

    def write(self, sync, rel, text="{}"):
        p = sync.local / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def test_pull_takes_models_and_finished_videos_only(self):
        s = self.sync()
        self.assertEqual(s.pull(), 1)
        got = sorted(p.relative_to(s.local).as_posix() for p in s.local.rglob("*") if p.is_file())
        self.assertEqual(got, ["artifacts/fusion.pt", "attention.json"] + [
            f"results/runs/uav20l/sam2_only/bike1{e}" for e in (".txt", "_conf.txt", "_meta.json")])
        self.assertEqual(s.push(), 0)                      # nothing changed, nothing sent

    def test_push_keeps_folders_and_sends_the_marker_last(self):
        s = self.sync()
        s.pull()
        self.fake.order.clear()
        for m in ("sam2_only", "target_locker"):
            for end in ("_meta.json", ".txt", "_state.txt"):
                self.write(s, f"results/runs/lasot/{m}/cat-1{end}", '{"m": "%s"}' % m)
            self.write(s, f"results/runs/lasot/{m}/dog-1.txt", "not finished")
        self.assertEqual(s.push(), 6)
        tree = self.fake.tree(self.root)
        self.assertEqual(tree["results/runs/lasot/target_locker/cat-1.txt"], b'{"m": "target_locker"}')
        self.assertEqual(tree["results/runs/lasot/sam2_only/cat-1.txt"], b'{"m": "sam2_only"}')
        self.assertNotIn("results/runs/lasot/sam2_only/dog-1.txt", tree)
        sent = [n for n in self.fake.order if n.startswith("cat-1")]
        self.assertEqual(sent[-2:], ["cat-1_meta.json"] * 2)
        other = self.sync("second_session")
        self.assertEqual(other.pull(), 3)                  # the next session continues from here

    def test_changed_file_is_replaced_and_foreign_file_is_copied(self):
        self.fake.path("status.json", b"{}", self.root)
        self.fake.path("gpus_used.txt", b"a", self.root, locked=True)
        s = self.sync()
        s.pull()
        self.write(s, "status.json", '{"new": 1}')
        self.write(s, "gpus_used.txt", "ab")
        self.assertEqual(s.push(), 2)
        self.assertEqual([f["body"] for f in self.fake.files.values() if f["name"] == "status.json"], [b'{"new": 1}'])
        self.assertEqual([f["body"] for f in self.fake.files.values() if f["name"] == "gpus_used.txt"], [b"a", b"ab"])
        t = self.sync("next")
        t.pull()
        self.assertEqual((t.local / "gpus_used.txt").read_text(), "ab")            # the newest copy wins

    def test_two_folders_with_the_same_name_are_merged(self):
        res = next(f["id"] for f in self.fake.files.values() if f["name"] == "results")
        for end in (".txt", "_meta.json"):
            self.fake.path(f"uav20l/sam2_only/bird1{end}", b"{}", self.fake.add("runs", res))
        self.assertEqual(self.sync().pull(), 2)

    def test_short_problems_are_retried_and_lasting_ones_raise(self):
        s = self.sync()
        self.fake.fail = [500, 429, 503]
        s.pull()
        self.write(s, "status.json")
        self.fake.fail = [500] * 50
        s.start(every=0.05)
        with self.assertRaises(DriveError):
            s.stop()
        self.fake.fail = []
        self.assertEqual(s.stop(), 1)
        self.fake.tokens += 1                                                       # the access token became invalid
        self.write(s, "status.json", '{"b": 2}')
        self.assertEqual(s.push(), 1)

    def test_problems_with_the_key_are_explained_without_showing_it(self):
        self.fake.good = False
        with self.assertRaises(DriveError) as cm:
            self.sync()
        self.assertIn("invalid_grant", str(cm.exception))
        self.assertNotIn("secret", str(cm.exception).replace("secrets", ""))
        self.fake.good = True
        d = Drive("id", "s", "r", self.fake.url, self.fake.url + "/token", wait=0)
        with self.assertRaises(DriveError):
            d.find_folder("missing")


RUNNER = '''
import json, sys
from pathlib import Path
if sys.argv[1] == "--download": sys.exit(0)
a = dict(zip(sys.argv[1::2], sys.argv[2::2])); i, n = map(int, a["--shard"].split("/"))
a.setdefault("--group", "external_" + a.get("--tracker", ""))
if a["--dataset"] == "bad": sys.exit(5)
main = Path(a["--results"])/a["--dataset"]/"target_locker"
if a["--group"] != "main": assert len(list(main.glob("*_meta.json"))) == 4, "main not finished"
import os; assert os.environ["CUDA_VISIBLE_DEVICES"] == str(i)
out = Path(a["--results"])/a["--dataset"]/{"main": "target_locker", "ablation_core": "abl__full"}.get(a["--group"], a["--group"]); out.mkdir(parents=True, exist_ok=True)
import time; time.sleep(0.3 * i)
for v in range(4)[i::n]: (out/f"v-{v}_meta.json").write_text("{}")
print("=== done")
if (Path(a["--results"])/"fail_external").exists() and a["--group"] == "external_samurai_t": print("tracker broke"); sys.exit(1)
if (Path(a["--results"])/"fail").exists() and i == 1: print("the reason"); sys.exit(5)
'''


class TestPlanRunner(unittest.TestCase):
    def run_plan(self, *extra, prepare=None):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "runner.py").write_text(RUNNER)
            (tmp / "res").mkdir()
            if prepare:
                prepare(tmp)
            r = subprocess.run([sys.executable, str(REPO / "scripts" / "run_plan.py"), "--artifacts", "a", "--results",
                                str(tmp / "res"), "--data-root", "d", "--log-dir", str(tmp / "logs"), "--gpus", "2",
                                "--runner", str(tmp / "runner.py"), "--external-runner", str(tmp / "runner.py"), *extra], capture_output=True, text=True)
            return r, len(list((tmp / "res").rglob("*_meta.json")))

    def test_both_gpus_share_the_work_and_ablations_wait_for_main(self):
        r, n = self.run_plan()
        self.assertEqual((r.returncode, n), (0, 48), r.stdout + r.stderr)

    def test_failure_is_shown_and_stops_before_the_ablations(self):
        r, n = self.run_plan(prepare=lambda t: (t / "res" / "fail").touch())
        self.assertEqual((r.returncode, n), (1, 12))
        self.assertIn("the reason", r.stdout)

    def test_a_failed_published_tracker_does_not_stop_the_ablations(self):
        r, n = self.run_plan(prepare=lambda t: (t / "res" / "fail_external").touch())
        self.assertEqual((r.returncode, n), (1, 48), r.stdout + r.stderr)
        self.assertIn("FAILED: GPU 0, external_samurai_t", r.stdout)

    def test_deadline_starts_nothing(self):
        r, n = self.run_plan("--deadline", "1")
        self.assertEqual((r.returncode, n), (0, 0), r.stdout + r.stderr)
        self.assertIn("run the notebook again", r.stdout)


class TestReuse(unittest.TestCase):
    def test_only_the_full_ablation_equals_a_main_method_and_is_copied(self):
        sys.path.insert(0, str(REPO / "scripts"))
        from run_experiments import main_equivalents, reuse_results
        from target_locker.experiments import base_config, by_tracker, variants
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for c in ("calibration", "calibration_raw"):
                (tmp / f"{c}.json").write_text('{"decision": {"accept_probability": 0.6}}')
            vs = variants("ablation_core", base_config(), str(tmp))
            self.assertEqual(main_equivalents("ablation_core", vs, base_config(), str(tmp)), {"full": "target_locker"})
            self.assertEqual(main_equivalents("main", vs, base_config(), str(tmp)), {})
            m = variants("main", base_config(), str(tmp))
            self.assertEqual((m["sam2_only"].paths.tracker, m["target_locker"].paths.tracker), ("sam2", "dam4sam"))
            self.assertFalse(m["sam2_only"].search.show_unconfirmed or m["sam2_only"].search.use_reacquisition)
            self.assertTrue(m["target_locker"].search.show_unconfirmed and m["target_locker"].search.keep_sam2)
            for group, all_vs in (("main", m), ("ablation_core", vs)):      # the split per process matches the settings
                for tracker, names in by_tracker(group).items():
                    self.assertEqual({all_vs[n].paths.tracker for n in names}, {tracker})
                self.assertEqual(sorted(sum(by_tracker(group).values(), [])), sorted(all_vs))
            src, dst = tmp / "target_locker", tmp / "abl__full"
            src.mkdir()
            for end in (".txt", "_conf.txt", "_identity.txt", "_state.txt", "_search.jsonl.gz", "_meta.json"):
                (src / f"a-1{end}").write_text("x")
            (src / "b-1.txt").write_text("unfinished")
            self.assertEqual(reuse_results(src, dst, ["a-1", "b-1", "c-1"]), 1)
            self.assertEqual(len(list(dst.iterdir())), 6)
            self.assertEqual(reuse_results(src, dst, ["a-1", "b-1"]), 0)


if __name__ == "__main__":
    unittest.main()
