import sys; sys.path.insert(0,'.')
import numpy as np, json
from laboratorio_radarsat.comparar import *
from laboratorio_radarsat import estaciones as E
from laboratorio_radarsat.granizo import campos
est=E.cargar()
fr=cargar_radares("/tmp/claude-tool-results/d3a0b0ad-390f-5679-bd49-817d0fc259e9/toolu_01MESUQMiM1QrvGUU916McDP-263e86c6.txt")
ts=tiempos_sat()
def tol(g, d):
    ok = np.isfinite(g)
    gm = R._filtro(np.nan_to_num(g), 3, np.max); dm = R._filtro(d, 3, np.max); r=[]
    for u in (20, 30, 40):
        o, p = (g >= u) & ok, (d >= u) & ok
        r.append(((p & (gm >= u)).sum(), (p & ~(gm >= u)).sum(), (o & ~(dm >= u)).sum()))
    return np.array(r)
tab=np.zeros((3,2,2),int); acc={k:np.zeros((3,3)) for k in ("actual","entrenado","entr+est")}
for k in ts:
    v,n,s=campos(k)
    c,us=E.corregir(n,LAT,LON,est,k,s["rayos"])
    if (k//600)%2==0:
        for eid,se in est.items():
            mm=E.lluvia_ventana(se,k)
            if mm is None: continue
            la,lo=se[0][3],se[0][4]; j=int((R.CAJA[1]-la)/R.PASO); i=int((lo-R.CAJA[2])/R.PASO)
            for q,cc in enumerate((v,n,c)): tab[q,int(cc[j,i]>=30),int(mm>0)]+=1
    f=[f for r,t,f in fr if abs(t-k)<=300]
    if f:
        g=radar_en_grilla(f[0])
        for nm,cc in (("actual",v),("entrenado",n),("entr+est",c)): acc[nm]+=tol(g,cc)
for q,nm in enumerate(("actual","entrenado","entr+est")):
    t=tab[q]; print(nm, "| en estaciones: eco>=30 y seca",t[1,0]," eco>=30 y llovió",t[1,1]," sin eco y llovió",t[0,1])
for nm,a in acc.items():
    print(nm,"| vs RMA20:"," ".join(f"≥{u} CSI {h/max(h+fa+m,1):.2f} FAR {fa/max(h+fa,1):.2f}" for u,(h,fa,m) in zip((20,30,40),a)))
