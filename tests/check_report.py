import sys,json; sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import numpy as np, threading; from pathlib import Path
from tl2 import run,report,data
import tempfile; W=Path(tempfile.mkdtemp())
# made-up videos with known answers
class F: 
    def read(s,i): return np.zeros((10,10,3),np.uint8)
    def __len__(s): return 200
clips=[{'dataset':'x','video':f'v{i}'} for i in range(8)]
def load(c,w):
    i=int(c['video'][1:]); gt=np.tile([100.,100,10+6*i,10+6*i],(200,1)); ab=np.zeros(200,bool)
    if i%2: ab[50:80+100*(i==7)]=True; 
    s=data.Sequence(c['video'],'x',F(),gt,ab)
    if i==0: s.others=np.array([[t,2,300,100,10,10] for t in range(200)],float)
    return s
rng=np.random.default_rng(0)
for q,m in enumerate(report.NAMES):
    for c in clips:
        i=int(c['video'][1:]); s=load(c,W); b=s.gt.copy(); b[:,0]+=(4-q)*0.5
        b[s.absent]=np.nan
        e=np.flatnonzero(s.absent)
        if len(e): b[e[-1]+1:e[-1]+1+(4 if m=='full' else 9)]=np.nan
        if i==0 and m=='dam4sam': b[100:110]=[300,100,10,10]; b[150:153]=[300,100,10,10]; b[180:190]=[300,100,10,10]
        d=W/'runs'/m/'x'; d.mkdir(parents=True,exist_ok=True)
        n=np.isnan(b).any(1); np.savez(d/f"{c['video']}.npz",boxes=b,conf=np.where(n,0,.9),there=np.where(n,.1,.9),log=np.full((199,5),.8) if q else np.zeros((0,)))
        (d/f"{c['video']}.json").write_text(json.dumps({'fps':5,'gpu_gb':1,'params_m':39,'gflops':None}))
r=report.collect(W,clips,list(report.NAMES),load); t=report.table(r); print(t.round(3).to_string())
g=t.loc[('3 Lookalikes','Switches to lookalikes (UAVDT)')]; assert g.iloc[0]==2 and g.iloc[3]==0
g=t.loc[('2 Re-acquiring','Median frames to re-acquire*')]; assert g.iloc[0]==9 and g.iloc[3]==4,g
assert t.loc[('2 Re-acquiring','Returns')].iloc[0]==4 and t.loc[('2 Re-acquiring','Long absences (100+ frames)')].iloc[0]==1
print(report.attributes(r)); print(report.significance(r).round(3).to_string()); f=report.friedman(r); print(f); report.cd_diagram(f,W/'cd.png','AUC')
