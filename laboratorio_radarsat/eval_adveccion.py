import sys; sys.path.insert(0,'.')
import numpy as np
from laboratorio_radarsat.comparar import *
from laboratorio_radarsat.adveccion import flujo, adveccion
from laboratorio_radarsat.granizo import campos
ts=[k for k in tiempos_sat() if 1797962400<=k<=1798005600]
cache={}
def N(k):
    if k not in cache: cache[k]=campos(k)[1]
    return cache[k]
def csi(a,b,u):
    am=R._filtro(a,2,np.max); bm=R._filtro(b,2,np.max)
    p,o=b>=u,a>=u
    h=(p&(am>=u)).sum(); f=(p&~(am>=u)).sum(); m=(o&~(bm>=u)).sum()
    return np.array([h,f,m])
res={(L,m):np.zeros((2,3)) for L in (20,30) for m in ("pers","adv")}
for k in ts[1:]:
    if k-600 not in ts: continue
    s,sp=sat(k),sat(k-600)
    fl=flujo(sp["bt13"],s["bt13"])
    d=N(k)
    for L in (20,30):
        if k+L*60 not in ts: continue
        obs=N(k+L*60); a=adveccion(d,fl,L)
        for j,u in enumerate((30,40)):
            res[(L,"pers")][j]+=csi(obs,d,u); res[(L,"adv")][j]+=csi(obs,a,u)
    print(k, "vel media km/h", round(float(np.hypot(*fl[d>=30].T).mean()*2*6) if (d>=30).any() else 0,1), flush=True) if k%7200<600 else None
for (L,m),r in res.items():
    print(f"+{L} min {m:5s}", " ".join(f"≥{u}: CSI {h/max(h+f+mm,1):.2f}" for u,(h,f,mm) in zip((30,40),r)))
