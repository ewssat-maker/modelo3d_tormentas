import sys; sys.path.insert(0,'.')
import numpy as np, datetime as dt, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from modelo3d import goes_radar as R
from laboratorio_radarsat.comparar import sat, LAT, LON
um=[u for u,_ in R.PALETA_RADAR]; cmap=ListedColormap([c for _,c in R.PALETA_RADAR]); norm=BoundaryNorm(um+[80],len(um))
ext=[R.CAJA[2],R.CAJA[3],R.CAJA[0],R.CAJA[1]]
ts=[dt.datetime(2026,12,23,23,40,20,tzinfo=dt.timezone.utc)+dt.timedelta(minutes=10*k) for k in range(6)]
S=[sat(int(t.timestamp())) for t in ts]
def par(s,d): return R.corregir_paralaje(d,LAT,LON,R.altura_km(s["bt13"],np.where(np.isfinite(s["km"]),s["km"]*1000,np.nan)))
viejo=[par(s,R.reflectividad_entrenada(s["bt13"],s["c08"],s["c14"],s["c15"],s["rayos"],s["km"])) for s in S]
r20=[par(S[i],R.reflectividad_entrenada(S[i]["bt13"],S[i]["c08"],S[i]["c14"],S[i]["c15"],0.5*(S[i]["rayos"]+S[i-1]["rayos"]),S[i]["km"])) if i else viejo[0] for i in range(len(S))]
nuevo=[r20[0]]
for i in range(1,len(S)):
    fl=R.movimiento(S[i-1]["bt13"],S[i]["bt13"]); d=np.maximum(0.7*r20[i]+0.3*R.adveccion(r20[i-1],fl,10),0); d[d<R.MIN_DBZ]=0; nuevo.append(d)
fig,ax=plt.subplots(2,5,figsize=(17,7))
for j in range(1,6):
    for f,(serie,nm) in enumerate(((viejo,"ANTES"),(nuevo,"AHORA"))):
        a=ax[f,j-1]; d=R.suavizar(serie[j]); a.set_facecolor("#1b1f24")
        a.imshow(np.ma.masked_less(d,18),cmap=cmap,norm=norm,extent=ext,interpolation="nearest")
        a.set_xlim(-66.6,-65.3); a.set_ylim(-27.3,-26.2); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"{nm} {(ts[j]-dt.timedelta(hours=3)):%H:%M} · máx {d.max():.0f}",fontsize=10)
        a.plot(-65.71,-26.85,"w^",ms=5)
fig.suptitle("Misma celda (Tafí del Valle ▲, límite con Catamarca), 23/12 · arriba: como estaba · abajo: rayos promediados en 20 min + 30 % del cuadro anterior",fontsize=11)
plt.tight_layout(); plt.savefig("/tmp/acha/radarsat_continuidad.png",dpi=85)
