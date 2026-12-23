import sys, numpy as np
sys.path.insert(0, '.')
from laboratorio_radarsat.comparar import *
RUTA = "/tmp/claude-tool-results/d3a0b0ad-390f-5679-bd49-817d0fc259e9/toolu_01MESUQMiM1QrvGUU916McDP-263e86c6.txt"


def pares(fn=R.reflectividad, desplazar=None):
    fr = cargar_radares(RUTA); ts = tiempos_sat(); out = []
    for r, t, f in fr:
        k = min(ts, key=lambda x: abs(x - t))
        if abs(k - t) > 300 or k - 600 not in ts: continue
        s, sp = sat(k), sat(k - 600)
        d = dz_sat(s, sp, fn)
        if desplazar: d = desplazar(d, s, sp)
        g = radar_en_grilla(f)
        out.append((t, g, d))
    return out


def metricas(P, nombre=""):
    filas = []
    for u in (20, 30, 40, 45):
        h = m = fa = 0
        for t, g, d in P:
            ok = np.isfinite(g)
            # tolerancia espacial de ~6 km (3 px): acierto si hay radar >= u cerca
            from laboratorio_radarsat.comparar import R as _R
            gm = _R._filtro(np.nan_to_num(g), 3, np.max); dm = _R._filtro(d, 3, np.max)
            o, p = (g >= u) & ok, (d >= u) & ok
            h += (p & (gm >= u)).sum(); fa += (p & ~(gm >= u)).sum(); m += (o & ~(dm >= u)).sum()
        pod = h / max(h + m, 1); far = fa / max(h + fa, 1); csi = h / max(h + m + fa, 1)
        filas.append(f"≥{u}: POD {pod:.2f} FAR {far:.2f} CSI {csi:.2f} sesgo área {(h+fa)/max(sum(((g>=u)&np.isfinite(g)).sum() for _,g,_ in P),1):.2f}")
    print(nombre, " | ".join(filas))


if __name__ == "__main__":
    P = pares()
    metricas(P, "actual")
    import pickle; pickle.dump(P, open("/tmp/pares_actual.pkl", "wb"))
