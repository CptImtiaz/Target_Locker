import sys; sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import numpy as np,cv2
from tl2.motion import Motion,move
r=np.random.default_rng(0); big=cv2.GaussianBlur((r.random((1500,2200,3))*255).astype(np.uint8),(0,0),4); big=cv2.normalize(big,None,0,255,cv2.NORM_MINMAX)
m=Motion(); err=[];pe=[]
for t in range(12):
    ox,oy=100+15*t,80+6*t; im=big[oy:oy+720,ox:ox+1280].copy(); wx,wy=700+22*t-ox,500+3*t-oy; cv2.rectangle(im,(wx-15,wy-15),(wx+15,wy+15),(255,0,0),-1)
    k=np.array([1024/1280,1024/720]); c=np.array([wx,wy])*k; h=m.camera(im,None)
    if t: err.append(np.abs(move(h,[[500,500]])[0]-(np.array([500,500])-np.array([15,6])*k)).max()); e=m.predict(); pe.append(float(np.abs(e-c).max()))
    else: e=None
    m.seen((c[0]-12,c[1]-20,c[0]+12,c[1]+20),e)
print('camera error',np.round(err,2),'\nexpected place error',np.round(pe,1)); assert max(err)<1 and pe[-1]<1.5
