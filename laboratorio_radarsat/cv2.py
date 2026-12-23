import sys, json, pickle, numpy as np, datetime as dt
sys.path.insert(0, '.')
from laboratorio_radarsat.comparar import *
from laboratorio_radarsat.entrenar import rasgos, etiqueta_aparente, RUTAS
from sklearn.ensemble import HistGradientBoostingRegressor
exec(open("laboratorio_radarsat/modelo.py").read().split("def ajustar")[0])   # X, Y, D, bloq


def mapa_cuantiles(score, y):
    qs = np.linspace(0, 1, 1001)
    return np.quantile(score, qs), np.quantile(y, qs)


def aplicar(reg, mq, Xf):
    s = reg.predict(Xf)
    return np.interp(s, mq[0], mq[1])


def tol(g, d, bl):
    ok = np.isfinite(g) & ~bl
    gm = R._filtro(np.nan_to_num(g), 3, np.max); dm = R._filtro(d, 3, np.max)
    r = []
    for u in (20, 30, 40, 45):
        o, p = (g >= u) & ok, (d >= u) & ok
        r.append(((p & (gm >= u)).sum(), (p & ~(gm >= u)).sum(), (o & ~(dm >= u)).sum(), o.sum(), p.sum()))
    return np.array(r)


frames = []
ts = set(tiempos_sat())
for ruta in RUTAS:
    for f in json.load(open(ruta)):
        t = int(f["t"]); k = min(ts, key=lambda x: abs(x - t))
        if abs(k - t) <= 300: frames.append((f, k))
res = {"modelo": np.zeros((4, 5)), "actual": np.zeros((4, 5))}
porDia = {}
for dia in sorted(set(D)):
    tr = D != dia
    reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=200).fit(X[tr], Y[tr])
    mq = mapa_cuantiles(reg.predict(X[tr]), Y[tr])
    acc = {"modelo": np.zeros((4, 5)), "actual": np.zeros((4, 5))}
    for f, k in frames:
        if dt.datetime.utcfromtimestamp(k - 43200).date().day != dia: continue
        s = sat(k); g = radar_en_grilla(f); bl = bloq[f["radar"]]
        ya = etiqueta_aparente(g, s)
        bt = np.nan_to_num(s["bt13"], nan=330); ya = np.where((bt > 265) & np.isfinite(ya), 0.0, ya)
        Xf = rasgos(s).reshape(-1, 12)
        dm = aplicar(reg, mq, Xf).reshape(bt.shape); dm[dm < 18] = 0
        da = R.reflectividad(s["bt13"], s["c08"], s["c14"], s["c15"], None, s["rayos"])
        acc["modelo"] += tol(ya, dm, bl); acc["actual"] += tol(ya, da, bl)
    for n in acc:
        res[n] += acc[n]
        a = acc[n]; print(dia, n, " | ".join(f"≥{u} CSI {h/max(h+fa+m,1):.2f} POD {h/max(h+m,1):.2f} FAR {fa/max(h+fa,1):.2f} sesgo {p/max(o,1):.2f}" for u, (h, fa, m, o, p) in zip((20, 30, 40, 45), a)), flush=True)
for n, a in res.items():
    print("TOTAL", n, " | ".join(f"≥{u} CSI {h/max(h+fa+m,1):.2f} POD {h/max(h+m,1):.2f} FAR {fa/max(h+fa,1):.2f} sesgo {p/max(o,1):.2f}" for u, (h, fa, m, o, p) in zip((20, 30, 40, 45), a)))
