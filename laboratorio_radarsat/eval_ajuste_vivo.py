import sys, json; sys.path.insert(0,'.')
import numpy as np, datetime as dt, glob, os
from modelo3d import goes_radar as R
from laboratorio_radarsat.comparar import sat, LAT, LON
fr=json.load(open("/tmp/claude-tool-results/d3a0b0ad-390f-5679-bd49-817d0fc259e9/toolu_01P5k6jhik868FPMTzCxDe8P-21d2e0e7.txt"))
ts=sorted(int(os.path.basename(p)[2:-4]) for p in glob.glob('laboratorio_radarsat/datos/f_*.npz'))
ts=[t for t in ts if t>=1798066800-600]
def est(s): 
    d=R.reflectividad_entrenada(s["bt13"],s["c08"],s["c14"],s["c15"],s["rayos"],s["km"])
    return R.corregir_paralaje(d,LAT,LON,R.altura_km(s["bt13"],np.where(np.isfinite(s["km"]),s["km"]*1000,np.nan)))
D={t:(est(sat(t)),sat(t)["bt13"]) for t in ts}
def csi(g,d):
    ok=np.isfinite(g); gm=R._filtro(np.nan_to_num(g),3,np.max); dm=R._filtro(d,3,np.max); r=[]
    for u in (30,40,45):
        o,p=(g>=u)&ok,(d>=u)&ok
        h=(p&(gm>=u)).sum(); f=(p&~(gm>=u)).sum(); m=(o&~(dm>=u)).sum(); r.append((h,f,m,o.sum(),p.sum()))
    return np.array(r)
tabla=None; t_tabla=None
acc={"base":np.zeros((3,5)),"vivo":np.zeros((3,5))}
for f in fr:
    t=int(f["t"]); k=min(ts,key=lambda x:abs(x-t))
    if abs(k-t)>480: continue
    dz,bt=D[k]; g=R.radar_a_grilla(f); g=np.where(np.nan_to_num(bt,nan=330)>265,0,g)
    if tabla is not None:      # evaluar con la tabla de cuadros ANTERIORES (como en vivo)
        adj,w=R.aplicar_ajuste(dz,tabla,(k-t_tabla)/60)
        acc["base"]+=csi(g,dz); acc["vivo"]+=csi(g,adj)
        print(dt.datetime.utcfromtimestamp(k-10800).strftime("%H:%M"),"peso",w,"máx base",round(float(dz[np.isfinite(g)].max())),"ajust",round(float(adj[np.isfinite(g)].max())),"radar",round(float(np.nanmax(g))))
    nt=R.ajuste_en_vivo(dz,[f],bt,tabla,(k-t_tabla)/60 if t_tabla else 0)
    if nt: tabla, t_tabla = nt, k; print("   tabla 30/40/45/50 ->", [nt["y"][i] for i in (12,22,27,32)], "n",nt["n"])
for n,a in acc.items():
    print(n," | ".join(f"≥{u} CSI {h/max(h+fa+m,1):.2f} FAR {fa/max(h+fa,1):.2f} sesgo {p/max(o,1):.2f}" for u,(h,fa,m,o,p) in zip((30,40,45),a)))
