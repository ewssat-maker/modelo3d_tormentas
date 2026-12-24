import sys, json; sys.path.insert(0,'.')
exec(open('/tmp/vivo.py').read().split("def csi")[0])
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
um=[u for u,_ in R.PALETA_RADAR]; cmap=ListedColormap([c for _,c in R.PALETA_RADAR]); norm=BoundaryNorm(um+[80],len(um))
ext=[R.CAJA[2],R.CAJA[3],R.CAJA[0],R.CAJA[1]]
tabla=None; t_tabla=None; ult=None
for f in fr:
    t=int(f["t"]); k=min(ts,key=lambda x:abs(x-t))
    if abs(k-t)>480: continue
    dz,bt=D[k]
    if tabla is not None: ult=(f,k,dz,bt,tabla,t_tabla)
    nt=R.ajuste_en_vivo(dz,[f],bt,tabla,(k-t_tabla)/60 if t_tabla else 0)
    if nt: tabla,t_tabla=nt,k
f,k,dz,bt,tb,tt=ult
adj,w=R.aplicar_ajuste(dz,tb,(k-tt)/60)
g=R.radar_a_grilla(f); g=np.where(np.nan_to_num(bt,nan=330)>265,0,g)
fig,ax=plt.subplots(1,3,figsize=(16,6))
for a,(d,nm) in zip(ax,((np.nan_to_num(g),"Radar Las Lajitas"),(dz,"Radar satelital sin ajuste"),(adj,f"Radar satelital con ajuste en vivo (peso {w})"))):
    a.set_facecolor("#1b1f24"); a.imshow(np.ma.masked_less(R.suavizar(d) if nm!="Radar Las Lajitas" else d,18),cmap=cmap,norm=norm,extent=ext,interpolation="nearest")
    a.set_xlim(-66.3,-64.3); a.set_ylim(-27.4,-25.9); a.set_title(nm+" · "+dt.datetime.utcfromtimestamp(k-10800).strftime("%H:%M"),fontsize=11)
    for n_,la,lo in (("S.M. de Tucumán",-26.83,-65.2),("Tafí Viejo",-26.73,-65.26),("Trancas",-26.23,-65.28),("Tafí del Valle",-26.85,-65.71)):
        a.plot(lo,la,"w.",ms=5); a.text(lo+0.03,la,n_,color="w",fontsize=7)
plt.tight_layout(); plt.savefig("/tmp/acha/radarsat_ajuste_vivo.png",dpi=80)
