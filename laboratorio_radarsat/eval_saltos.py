import sys; sys.path.insert(0,'.')
import numpy as np, datetime as dt
from modelo3d import goes_radar as R
from laboratorio_radarsat.comparar import sat, LAT, LON
caja=(LAT>-27.1)&(LAT<-26.4)&(LON>-66.4)&(LON<-65.6)
S=[]; T=[]
for k in range(-1,10):
    t=dt.datetime(2026,12,23,23,0,20,tzinfo=dt.timezone.utc)+dt.timedelta(minutes=10*k)
    try: S.append(sat(int(t.timestamp()))); T.append(t)
    except Exception: pass
def dz(s, ry):
    return R.reflectividad_entrenada(s["bt13"],s["c08"],s["c14"],s["c15"],ry,s["km"])
base=[dz(s,s["rayos"]) for s in S]
avg=[dz(S[i],0.5*(S[i]["rayos"]+S[i-1]["rayos"])) if i>0 else base[0] for i in range(len(S))]
def suav(d): return R.suavizar(d)[::2, ::2]
for nombre,serie in (("actual",base),("rayos 20 min",avg)):
    mx=[float(suav(d)[caja].max()) for d in serie[1:]]
    a45=[int((suav(d)[caja]>=45).sum()) for d in serie[1:]]
    print(f"{nombre:14s} máx:", " ".join(f"{x:4.1f}" for x in mx), "| salto medio", round(float(np.mean(np.abs(np.diff(mx)))),1), "| área≥45:", a45)
# mezcla temporal con el cuadro anterior corrido por el movimiento
fl=[R.movimiento(S[i-1]["bt13"],S[i]["bt13"]) if i>0 else None for i in range(len(S))]
for w in (0.3,0.4):
    serie=[avg[0]]
    for i in range(1,len(S)):
        prev=R.adveccion(serie[-1],fl[i],10)
        serie.append(np.maximum((1-w)*avg[i]+w*prev, 0))
    mx=[float(suav(d)[caja].max()) for d in serie[1:]]
    a45=[int((suav(d)[caja]>=45).sum()) for d in serie[1:]]
    print(f"rayos20+mezcla{w}", "máx:", " ".join(f"{x:4.1f}" for x in mx), "| salto medio", round(float(np.mean(np.abs(np.diff(mx)))),1), "| área≥45:", a45)
