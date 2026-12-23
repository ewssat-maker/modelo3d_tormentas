import sys; sys.path.insert(0,'.')
import numpy as np, json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from laboratorio_radarsat.comparar import *
from laboratorio_radarsat import estaciones as E
from laboratorio_radarsat.granizo import campos, REP
est=E.cargar()
fr=cargar_radares("/tmp/claude-tool-results/d3a0b0ad-390f-5679-bd49-817d0fc259e9/toolu_01MESUQMiM1QrvGUU916McDP-263e86c6.txt")
um=[u for u,_ in R.PALETA_RADAR]; cols=[c for _,c in R.PALETA_RADAR]
cmap=ListedColormap(cols); norm=BoundaryNorm(um+[80],len(cols))
ext=[R.CAJA[2],R.CAJA[3],R.CAJA[0],R.CAJA[1]]
def panel(ax,d,tit,box):
    ax.set_facecolor("#1b1f24"); ax.imshow(np.ma.masked_less(d,18),cmap=cmap,norm=norm,extent=ext,interpolation="nearest")
    ax.set_xlim(box[0],box[1]); ax.set_ylim(box[2],box[3]); ax.set_title(tit,fontsize=10); ax.tick_params(labelsize=7)
fig,axs=plt.subplots(2,3,figsize=(15,10))
k=1797982820  # 22/12 23:40Z (20:40 hora local)
f=[f for r,t,f in fr if abs(t-k)<=300][0]; g=radar_en_grilla(f)
v,n,s=campos(k); c,_=E.corregir(n,LAT,LON,est,k,s["rayos"])
box=(-66.6,-62.6,-26.7,-22.8)
panel(axs[0,0],np.nan_to_num(g),"Radar real RMA20 Las Lajitas · 20:40",box)
panel(axs[0,1],v,"Radar satelital ACTUAL · 20:40",box)
panel(axs[0,2],c,"Radar satelital ENTRENADO + estaciones · 20:40",box)
k2=1797985220 # 00:20Z = 21:20 local
v,n,s=campos(k2); c,_=E.corregir(n,LAT,LON,est,k2,s["rayos"])
box2=(-66.4,-64.4,-27.6,-25.7)
from laboratorio_radarsat.adveccion import flujo, adveccion
panel(axs[1,0],v,"Tucumán ACTUAL · 21:20 (sin radar: Termas sin datos)",box2)
panel(axs[1,1],c,"Tucumán ENTRENADO + estaciones · 21:20",box2)
sp=sat(k2-600); fl=0.5*flujo(sp["bt13"],s["bt13"])+0.5*flujo(300-R.reflectividad(sp["bt13"])/2.5,300-R.reflectividad(s["bt13"])/2.5)
panel(axs[1,2],adveccion(c,fl,20),"ENTRENADO corrido +20 min (21:40)",box2)
for ax in axs[1]:
    for nm,la,lo,t in REP:
        ax.plot(lo,la,"^",mfc="none",mec="white",ms=8); ax.text(lo+0.03,la+0.03,nm.split(" (")[0],color="white",fontsize=7)
for ax in axs.flat:
    for eid,se in est.items():
        mm=E.lluvia_ventana(se,k2 if ax in axs[1] else k)
        if mm is None: continue
        ax.plot(se[0][4],se[0][3],"o",ms=3,color="#ffffff" if mm>0 else "#888888")
fig.suptitle("Radar satelital GOES-19 · 22/12/2026 · triángulos = granizo reportado · puntos blancos = estación con lluvia, grises = seca (30 min)",fontsize=11)
plt.tight_layout(); plt.savefig("/tmp/acha/radarsat_antes_despues.png",dpi=90)
