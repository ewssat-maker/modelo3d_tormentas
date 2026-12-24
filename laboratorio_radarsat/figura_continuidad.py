import sys; sys.path.insert(0,'.')
import numpy as np, datetime as dt, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from modelo3d import goes_radar as R
from laboratorio_radarsat.comparar import sat, LAT, LON
um=[u for u,_ in R.PALETA_RADAR]; cmap=ListedColormap([c for _,c in R.PALETA_RADAR]); norm=BoundaryNorm(um+[80],len(um))
ext=[R.CAJA[2],R.CAJA[3],R.CAJA[0],R.CAJA[1]]
ts=[dt.datetime(2026,12,23,23,0,20,tzinfo=dt.timezone.utc)+dt.timedelta(minutes=10*k) for k in range(10)]
S=[sat(int(t.timestamp())) for t in ts]
def par(s,d): return R.corregir_paralaje(d,LAT,LON,R.altura_km(s["bt13"],np.where(np.isfinite(s["km"]),s["km"]*1000,np.nan)))
def est(s,ry): return par(s,R.reflectividad_entrenada(s["bt13"],s["c08"],s["c14"],s["c15"],ry,s["km"]))
viejo=[est(s,s["rayos"]) for s in S]
r20=[est(S[i],0.5*(S[i]["rayos"]+S[i-1]["rayos"])) if i else viejo[0] for i in range(len(S))]
nuevo=[viejo[0]]
for i in range(1,len(S)):
    fl=R.movimiento(S[i-1]["bt13"],S[i]["bt13"])
    cuerpo=np.maximum(0.7*r20[i]+0.3*R.adveccion(r20[i-1],fl,10),0)
    d=R.combinar_nucleo(cuerpo, viejo[i]); d[d<R.MIN_DBZ]=0; nuevo.append(d)
caja=(LAT>-27.3)&(LAT<-26.2)&(LON>-66.6)&(LON<-65.3)
for nm,se in (("antes",viejo),("ahora",nuevo)):
    sv=[R.suavizar(d)[::2,::2] for d in se[1:]]
    print(nm,"máx",[round(float(x[caja].max())) for x in sv],"área≥45",[int((x[caja]>=45).sum()) for x in sv],"área≥55",[int((x[caja]>=55).sum()) for x in sv])
fig,ax=plt.subplots(2,5,figsize=(17,7))
for j in range(5):
    k=j+4
    for f,(serie,nm) in enumerate(((viejo,"ANTES"),(nuevo,"AHORA"))):
        a=ax[f,j]; d=R.suavizar(serie[k]); a.set_facecolor("#1b1f24")
        a.imshow(np.ma.masked_less(d,18),cmap=cmap,norm=norm,extent=ext,interpolation="nearest")
        a.set_xlim(-66.6,-65.3); a.set_ylim(-27.3,-26.2); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"{nm} {(ts[k]-dt.timedelta(hours=3)):%H:%M} · máx {d.max():.0f}",fontsize=10); a.plot(-65.71,-26.85,"w^",ms=5)
fig.suptitle("Celda de Tafí del Valle (▲) 23/12 · arriba: como está hoy · abajo: núcleo intenso intacto, resto suavizado (rayos 20 min + 30 % del cuadro anterior)",fontsize=11)
plt.tight_layout(); plt.savefig("/tmp/acha/radarsat_continuidad.png",dpi=85)
