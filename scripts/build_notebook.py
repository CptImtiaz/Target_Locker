"""Builds notebooks/New_Tracker_V2.ipynb with the code inside. Run from the repository root."""
import json,base64,io,zipfile
from pathlib import Path
b=io.BytesIO()
with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(Path('tl2').iterdir()):
        if p.suffix in ('.py','.pt'): z.write(p,f'tl2/{p.name}')
CODE=base64.b64encode(b.getvalue()).decode()
clips=json.load(open('clips/recovery_clips.json'))+json.load(open('clips/uavdt_clips.json'))+json.load(open('clips/long_clips.json'))
for c in clips: c.setdefault('length',0)
small=[c['video'] for c in json.load(open('clips/small_clips.json'))+json.load(open('clips/long_clips.json'))]
md='''# New tracker, version 2: search with an enlarged memory and a cleaner lookalike memory

**No training.** The trained parts (`head.pt`) come from GitHub.

1. **Small test** on 26 clips (about 10,400 pictures): the 14 clips of the first test, and 12 new LaSOT clips with absences of 100 to 465 pictures. None was used for training. The 14 old clips guided the design of version 2, so the 12 new ones are the fairer test.
   Order: DAM4SAM-T, version 1, then version 2 with one new part more each time (clean lookalike memory, memory search, second look). Set `SMALL_TEST = False` for all 66 clips.
2. **Report** all metrics against DAM4SAM-T, with the statistics. A return only counts as found *before the target disappears again*. DAM4SAM-T runs in 16-bit like our versions, so the speeds can be compared.

Settings: **GPU T4 x2**, **Internet on**, then *Save Version*, *Save & Run All (Commit)*. The results are then kept in the Output tab.'''
c1=f'''# ---------------- 1. setup ----------------
import base64, io, json, os, shutil, subprocess, sys, threading, time, zipfile
from pathlib import Path
MINUTES = 90                                   # training time
SMALL_TEST = True                              # False: all 66 clips
START = time.time()
W = (Path('/kaggle/temp') if Path('/kaggle/temp').exists() else Path('/tmp'))/'tl3'
OUT = Path('/kaggle/working') if Path('/kaggle/working').exists() else W/'out'
for d in (W, OUT): d.mkdir(parents=True, exist_ok=True)
CODE = '{CODE}'
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall(W/'code')
ALL_CLIPS = json.loads(\'\'\'{json.dumps(clips)}\'\'\')
CLIPS = [c for c in ALL_CLIPS if not SMALL_TEST or c['video'] in {small}]
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'hydra-core>=1.3.2', 'iopath>=0.1.10', 'loguru'], check=True)
import torch
GPUS = torch.cuda.device_count(); print('GPUs:', [torch.cuda.get_device_name(i) for i in range(GPUS)])
if not GPUS or 'P100' in torch.cuda.get_device_name(0): raise RuntimeError('Settings -> Accelerator -> GPU T4 x2, then Run all')
sys.path.insert(0, str(W/'code'))
from tl2 import base, data, fetch, report, run as tests
base.download(W/'dam4sam')
CK = W/'sam2.1_hiera_tiny.pt'
if not CK.exists():
    import hashlib
    from huggingface_hub import hf_hub_download
    p = hf_hub_download('facebook/sam2.1-hiera-tiny', 'sam2.1_hiera_tiny.pt')
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == '7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69'
    shutil.copy(p, CK)
print('setup ready')'''
c2='''# ---------------- 2. pictures: training videos and test clips ----------------
from concurrent.futures import ThreadPoolExecutor
train_names, test_names = (data.read_split(W/'split', s, data.LASOT_REPO) for s in ('train', 'test'))
EXCLUDE = {c['video'] for c in ALL_CLIPS} | set(test_names)
zips = {'lock': threading.Lock()}
def get(c):
    for k in range(3):
        try: (tests.get_uavdt if c['dataset'] == 'uavdt' else tests.get_clip)(c, W, zips); return True
        except Exception as e: err = e; time.sleep(20)
    print('LEFT OUT', c['video'], type(err).__name__, str(err)[:120]); return False
with ThreadPoolExecutor(6) as pool: ok = list(pool.map(get, CLIPS))
USED = [c for c, k in zip(CLIPS, ok) if k]; (W/'clips.json').write_text(json.dumps(USED))
print(f'{len(USED)} of {len(CLIPS)} test clips ready, {(time.time() - START) / 60:.1f} min', flush=True)
if len(USED) < 0.8 * len(CLIPS): raise RuntimeError('too few test clips could be downloaded. Run this cell again.')
OLD = next((p for p in Path('/kaggle/input').rglob('head.pt')), None) if Path('/kaggle/input').exists() else None   # an own head.pt can be added as input
if not OLD:                                    # the head trained before
    import hashlib, requests
    r = requests.get('https://raw.githubusercontent.com/CptImtiaz/Target_Locker/b67bd94/weights/head.pt', timeout=120); r.raise_for_status()
    assert hashlib.sha256(r.content).hexdigest() == '91bfec84cb5c3ae821becacbb15d50c80df440d4ca686bfa17d706ac8110f108'
    OLD = W/'head_trained.pt'; OLD.write_bytes(r.content)
print('trained head ready, no training:', OLD)
info = [] if OLD else fetch.get_training(W/'train', EXCLUDE, train_names)
if info: print(f"{len(info)} training videos ({sum(i['kind'] == 'visdrone' for i in info)} VisDrone), {sum(len(i['frames']) for i in info)} pictures, {(time.time() - START) / 60:.1f} min")
if not OLD and len(info) < 300: raise RuntimeError('too few training videos could be downloaded. Run this cell again.')'''
c3='''# ---------------- 3. the trained head, and a short check ----------------
HEAD = OUT/'head.pt'
if OLD: shutil.copy(OLD, HEAD); (W/'trained').touch()
def stream(cmd, gpus=None, show=lambda l: print(l, end='', flush=True)):
    env = dict(os.environ, PYTHONPATH=str(W/'code'), PYTHONWARNINGS='ignore', OMP_NUM_THREADS='2', **({'CUDA_VISIBLE_DEVICES': str(gpus)} if gpus is not None else {}))
    p = subprocess.Popen([str(c) for c in cmd], cwd=W, env=env, text=True, errors='replace', stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tail = []
    try:
        for l in p.stdout: tail = (tail + [l])[-40:]; show(l)
    except BaseException: p.terminate(); p.wait(); raise
    if p.wait(): print('PROBLEM\\n' + ''.join(tail)); return False
    return True
if not (W/'trained').exists():
    if not stream([sys.executable, '-m', 'tl2.smoke', W, W/'dam4sam', CK], 0, lambda l: print(l, end='', flush=True) if 'SMOKE' in l else None): raise RuntimeError('the short test failed, nothing was trained. Please send me the text above.')
    good = stream([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node', GPUS, '-m', 'tl2.train', '--data', W/'train', '--code', W/'dam4sam',
                   '--checkpoint', CK, '--out', HEAD, '--minutes', MINUTES], show=lambda l: print(l, end='', flush=True) if l.startswith(('step', 'CHECK', 'FINAL', 'limits', 'going', 'Traceback')) or 'videos to train' in l or 'Error' in l else None)
    if not good: raise RuntimeError('training stopped, see above. Running this cell again goes on from the last saved step.')
    (W/'trained').touch()
print(f'trained: {HEAD}, {(time.time() - START) / 60:.0f} min')
# short GPU check of version 2, so that a problem shows before the long test
T0 = W/'check'; shutil.rmtree(T0, ignore_errors=True); T0.mkdir(); (T0/'data').symlink_to(W/'data')
long = [c for c in USED if c['dataset'] == 'lasot' and c['video'] in ('kangaroo-16', 'robot-12', 'hand-14', 'pool-2')][:1] or USED[:1]
(T0/'clips.json').write_text(json.dumps(long))
if not stream([sys.executable, '-m', 'tl2.run', '--name', 'v2', '--work', T0, '--code', W/'dam4sam', '--checkpoint', CK, '--head', HEAD, '--frames', 130], 0, lambda l: print(l, end='', flush=True) if l.startswith(('[', 'FAILED')) else None):
    raise RuntimeError('the short check failed. Please send me the text above.')
done = json.loads(next((T0/'runs').rglob('*.json')).read_text())
print('SHORT CHECK OK:', {k: done[k] for k in ('fps', 'losses', 'zoom_searches', 'zoom_found', 'restarts', 'trials')}, flush=True)'''
c4='''# ---------------- 4. test: base, version 1, then version 2 with one new part more each time ----------------
ORDER = ['dam4sam', 'full', 'v2_memory', 'v2_search', 'v2']
import numpy as np, pandas as pd
ONCE = threading.Lock()
KEY = [('1 Overall', 'AUC'), ('4 Long-term', 'F-score'), ('2 Re-acquiring', 'Long-absence RSR %'), ('2 Re-acquiring', 'Delay (s), mean'), ('2 Re-acquiring', 'RSR %'), ('2 Re-acquiring', 'False re-acquisitions %'),
       ('3 Lookalikes', 'Switches to lookalikes (UAVDT)'), ('3 Lookalikes', 'Wrong object frames per 1000'), ('5 Size', 'AUC under 16 px'), ('6 Cost', 'FPS')]
def short(methods, title):
    r = report.collect(W, USED, methods, tests.load_clip); n = len(next(iter(r.values())))
    if n: print(f'\\n=== {title}: {n} clips ===\\n' + report.table(r).loc[KEY].round(2).to_string(na_rep='-') + '\\n', flush=True)
def test(method):
    done = [0]; good = [True] * GPUS
    def show(l):
        if not l.startswith('['):
            if l.startswith(('FAILED', 'operations')): print(l, end='', flush=True)
            return
        with ONCE:
            v = l.split()[3]; c = [c for c in USED if c['video'] == v][0]; done[0] += 1
            a, b = (report.one(W, c, m, tests.load_clip) for m in ('dam4sam', method))
            print(l.rstrip() + (f" | AUC {100 * b['auc']:.0f}" + (f" (base {100 * a['auc']:.0f})" if a and method != 'dam4sam' else '') if b else ''), flush=True)
            if method != 'dam4sam' and done[0] % 10 == 0: short(['dam4sam', method], 'so far')
    def one(g): good[g] = stream([sys.executable, '-m', 'tl2.run', '--name', method, '--work', W, '--code', W/'dam4sam', '--checkpoint', CK, '--head', HEAD, '--shard', f'{g}/{GPUS}'], g, show)
    t = [threading.Thread(target=one, args=(g,)) for g in range(GPUS)]
    for x in t: x.start()
    for x in t: x.join()
    shutil.make_archive(str(OUT/'raw_results'), 'zip', W/'runs')          # kept in the notebook output after every version
    return all(good)
READY = []
for m in ORDER:
    if not test(m): print('some clips failed for', m)
    READY.append(m); short(READY, f'{report.NAMES[m]} finished, {(time.time() - START) / 60:.0f} min')'''
c5='''# ---------------- 5. all results ----------------
from IPython.display import display
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 20)
READY = [m for m in ['dam4sam', 'full', 'v2_memory', 'v2_search', 'v2'] if (W/'runs'/m).exists()]
def full_table(clips, title):
    r = report.collect(W, clips, READY, tests.load_clip); n = len(next(iter(r.values())))
    if not n: return None
    t = report.table(r); print(f'\\n{title} ({n} clips)'); display(t.style.format(precision=2, na_rep='-')); return r, t
R, T = full_table(USED, 'ALL CLIPS'); T.to_csv(OUT/'results_all.csv')
print('* A target that was not found again counts as infinitely many frames, so a tracker cannot look better by giving up.')
for d, n in (('lasot', 'LaSOT training clips, not trained on: long losses'), ('visdrone', 'VisDrone, not trained on'), ('uavdt', 'UAVDT: small vehicles between lookalikes')):
    x = full_table([c for c in USED if c['dataset'] == d], n)
    if x: x[1].to_csv(OUT/f'results_{d}.csv')
print('\\nAUC by attribute'); A = report.attributes(R); display(A.style.format(precision=1)); A.to_csv(OUT/'results_attributes.csv')
print('\\nStatistics against DAM4SAM-T, per video'); S = report.significance(R); display(S.style.format(precision=3, na_rep='-').hide(axis='index')); S.to_csv(OUT/'results_statistics.csv', index=False)
if len(READY) >= 3:
    for name in ('AUC', 'F-score'):
        f = report.friedman(R, name); print(f"Friedman test, {name}: p = {f['p']:.4f}"); fig = report.cd_diagram(f, OUT/f'critical_difference_{name}.png', name)
        if fig: display(fig)
blob = torch.load(HEAD, map_location='cpu', weights_only=False); print('\\nIdentity check on unseen training videos:', {k: v if v is None else round(v, 1) for k, v in blob['report'].items()})
INSIDE = {report.NAMES[m]: pd.DataFrame([{k: v for k, v in e['meta'].items() if k in ('losses', 'restarts', 'undone', 'rejected', 'looks_back', 'back_same', 'back_other', 'switched_back', 'jumps_checked', 'zoom_searches', 'zoom_found', 'released', 'trials', 'trials_moved', 'zoom_doubt')} for e in R[m].values()]).sum() for m in READY if m != 'dam4sam'}
print('\\nWhat the new parts did (number of times)'); display(pd.DataFrame(INSIDE))
B = 'DAM4SAM-T (base)'
for m in READY[1:]:
    print(f'\\nTHE FOUR CLAIMS: {report.NAMES[m]} against DAM4SAM-T')
    for text, k, up in (('1 faster re-acquiring, median frames', ('2 Re-acquiring', 'Median frames to re-acquire*'), 0), ('1 mean delay (s)', ('2 Re-acquiring', 'Delay (s), mean'), 0), ('2 switches to lookalikes', ('3 Lookalikes', 'Switches to lookalikes (UAVDT)'), 0),
                        ('2 false re-acquisitions %', ('2 Re-acquiring', 'False re-acquisitions %'), 0), ('3 long-term F-score', ('4 Long-term', 'F-score'), 1), ('4 AUC under 16 px', ('5 Size', 'AUC under 16 px'), 1)):
        a, b = T.loc[k, report.NAMES[m]], T.loc[k, B]; print(f"  {'YES ' if (a > b if up else a < b) else 'SAME' if a == b else 'NO  '} {text}: {a:.2f} against {b:.2f}")
print(f'\\nPlease send raw_results.zip and the results_*.csv files from the notebook output. Total {(time.time() - START) / 60:.0f} min\\nDONE')'''
cells=[{'cell_type':'markdown','metadata':{},'source':md}]+[{'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':c} for c in (c1,c2,c3,c4,c5)]
import ast
for c in cells[1:]: ast.parse(c['source'])
t=json.dumps({'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'nbformat':4,'nbformat_minor':4})
assert 'KGAT' not in t; open('notebooks/New_Tracker_V2.ipynb','w').write(t); print(len(t))
