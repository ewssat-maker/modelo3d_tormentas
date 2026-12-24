"""Vigía 360, versión 2: entrena contra la máxima de columna (COLMAX) de Termas (RMA11), Las Lajitas (RMA20) y Patquía
(RMA15), con el enfriamiento del tope en 10 min y los rayos previos como datos nuevos.
Uso: python3 -m laboratorio_radarsat.entrenar_v2 CARPETA   (con colmax.pkl y pares.pkl; ver colmax.py)
Valida dejando días enteros afuera; con --guardar escribe modelo3d/radarsat_ml.pkl."""
import sys, os, pickle, datetime as dt, collections, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from modelo3d import goes_radar as R
LAT, LON = R.grilla(); DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datos")
P = dict(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=200)
dia = lambda k: dt.datetime.fromtimestamp(k - 43200, dt.timezone.utc).day
CERROS = {}                                              # puntos donde cada radar ve cerros casi siempre
FRIO = 275.0                                             # más cálido que esto: cielo despejado o eco de tierra


def sat(k):
    with np.load(os.path.join(DIR, f"f_{k}.npz")) as d: return {n: d[n] for n in d.files}


def altura(s): return R.altura_km(s["bt13"], np.where(np.isfinite(s["km"]), s["km"] * 1000, np.nan))


def aparente(g, h):
    de, dn = R.desplazamiento_paralaje(LAT, LON, h)
    di = np.rint(de / (111.32 * np.cos(np.radians(LAT)) * R.PASO)).astype(int); dj = np.rint(-dn / (110.57 * R.PASO)).astype(int)
    jj, ii = np.indices(g.shape)
    return g[np.clip(jj + dj, 0, g.shape[0] - 1), np.clip(ii + di, 0, g.shape[1] - 1)]


def limpiar(y, bt):
    """Eco sin ninguna nube fría a ~13 km: cerro o propagación anómala, no se usa (NaN). Cielo despejado: 0."""
    bt = np.nan_to_num(bt, nan=330); lejos = R._filtro(bt, 6, np.min) > 258
    y = np.where(lejos & (y >= 10), np.nan, y)
    return np.where((bt > FRIO) & np.isfinite(y), 0, y)


def cargar(C):
    G = pickle.load(open(C + "/colmax.pkl", "rb")); par, _ = pickle.load(open(C + "/pares.pkl", "rb")); cl = {}
    for r in ("RMA11", "RMA20", "RMA15"): cl[r] = np.stack([g >= 36 for (q, _), g in G.items() if q == r]).mean(0) > 0.20
    por = {}
    for r, t, k, _ in par:                               # el barrido de radar más cercano a cada cuadro del satélite
        if os.path.exists(os.path.join(DIR, f"f_{k}.npz")) and ((r, k) not in por or abs(t - k - 380) < abs(por[r, k] - k - 380)): por[r, k] = t
    out = []
    for (r, k), t in sorted(por.items(), key=lambda x: x[0][1]):
        g = G[r, t].astype("float32") / 2; g[g < 0] = np.nan; g[cl[r]] = np.nan
        out.append((r, k, g))
    CERROS.update({r: np.packbits(c) for r, c in cl.items()})
    return out


def filas(C):
    F, bl = [], collections.defaultdict(lambda: np.zeros(LAT.shape + (2,), "float32"))
    for r, k, g in C:
        s = sat(k); y = aparente(g, altura(s)); bt = np.nan_to_num(s["bt13"], nan=330)
        y = limpiar(y, s["bt13"])
        ok = np.isfinite(y); fr = ok & (bt < 220)
        bl[r][..., 0] += fr; bl[r][..., 1] += fr & (y >= 18)
        X = R.rasgos(s["bt13"], s["c08"], s["c14"], s["c15"], s["rayos"], s["km"], s["bt13_prev"], s["rayos_prev"])
        fis = R.reflectividad(s["bt13"], s["c08"], s["c14"], s["c15"], None, s["rayos"])
        rng = np.random.default_rng(k); u = rng.random(bt.shape)
        p = np.where(y >= 18, 0.6, np.where(bt < 250, 0.12, np.where(bt < FRIO, 0.06, 0.004)))
        m = ok & (u < p)
        F.append((r, k, X[m], y[m], fis[m].astype("float32"), (1 / p[m]).astype("float32"), np.argwhere(m).astype("int16")))
    bloq = {r: (c[..., 0] >= 8) & (c[..., 1] < 0.10 * c[..., 0]) for r, c in bl.items()}   # haz tapado por cerros
    A = []
    for r, k, X, y, f, w, ij in F:
        q = ~bloq[r][ij[:, 0], ij[:, 1]]; A.append((np.full(q.sum(), k), X[q], y[q], f[q], w[q]))
    return [np.concatenate(c) for c in zip(*A)], bloq


def cuantiles(v, w, q):
    o = np.argsort(v); c = np.cumsum(w[o], dtype="float64"); return np.interp(q, (c - 0.5 * w[o]) / c[-1], v[o]).astype("float32")


QS = np.concatenate([np.linspace(0, 0.9, 400), np.linspace(0.9, 0.99, 500)[1:], np.linspace(0.99, 1, 600)[1:]])


def ajustar(X, y, f, w, g):
    """Modelo + escala de dBZ (cuantiles con predicciones de días no vistos, para que las intensidades no salgan infladitas)."""
    ds = sorted(set(g)); oof = np.zeros(len(y), "float32")
    for i in range(3):
        te = np.isin(g, ds[i::3])
        oof[te] = HistGradientBoostingRegressor(**P).fit(X[~te], y[~te], sample_weight=w[~te]).predict(X[te])
    reg = HistGradientBoostingRegressor(**P).fit(X, y, sample_weight=w); mez = {}
    for a in (0.6, 0.8, 1.0): mez[a] = (cuantiles(a * oof / 50 + (1 - a) * f / 50, w, QS), cuantiles(y, w, QS))
    return reg, mez


def modelo(reg, mez, a):
    return {"reg": reg, "q_score": mez[a][0], "q_dbz": mez[a][1], "mezcla": a, "n_rasgos": 16, "version": 2}


def puntos(g, d, malo):
    """Aciertos, falsas alarmas y perdidos con tolerancia de ~6 km."""
    ok = np.isfinite(g) & ~malo; g = np.where(ok, g, 0); d = np.where(ok, d, 0)
    gm, dm = R._filtro(g, 3, np.max), R._filtro(d, 3, np.max)
    return np.array([[((d >= u) & (gm >= u)).sum(), ((d >= u) & (gm < u)).sum(), ((g >= u) & (dm < u)).sum(), (g >= u).sum(), (d >= u).sum()] for u in (20, 30, 40, 45)], float)


def texto(a):
    return " | ".join(f"≥{u} CSI {h/max(h+f+m,1):.2f} detecta {1-m/max(o,1):.2f} falsas {f/max(p,1):.2f} área {p/max(o,1):.2f}" for u, (h, f, m, o, p) in zip((20, 30, 40, 45), a))


def estimar(s, ms):
    """dBZ en el lugar real para varios modelos, sin repetir la predicción de los que comparten regresor."""
    X = R.rasgos(s["bt13"], s["c08"], s["c14"], s["c15"], s["rayos"], s["km"], s["bt13_prev"], s["rayos_prev"])
    fis = R.reflectividad(s["bt13"], s["c08"], s["c14"], s["c15"], None, s["rayos"]); h = altura(s)
    ver = (X[..., 3] < 290); P_, out = {}, {}              # lejos de toda nube no hace falta predecir
    for n, m in ms.items():
        i = id(m["reg"])
        if i not in P_:
            P_[i] = np.zeros(ver.shape, "float32"); P_[i][ver] = m["reg"].predict(X[ver][:, :m.get("n_rasgos", 12)])
        a = m.get("mezcla", 0.5)
        d = np.interp(a * P_[i] / 50 + (1 - a) * fis / 50, m["q_score"], m["q_dbz"]).astype("float32")
        d[(d < R.MIN_DBZ) | ~ver | ~np.isfinite(s["bt13"])] = 0
        out[n] = R.corregir_paralaje(d, LAT, LON, h)
    return out


if __name__ == "__main__":
    C = cargar(sys.argv[1]); (K, X, y, f, w), bloq = filas(C); g = np.array([dia(k) for k in K])
    print(X.shape, collections.Counter((r, dia(k)) for r, k, _ in C), flush=True)
    v1 = pickle.load(open(os.path.join(os.path.dirname(R.__file__), "radarsat_ml.pkl"), "rb"))
    pliegues = [] if "--solo-final" in sys.argv else [[24], [23], [22], [18, 21]]; T = collections.defaultdict(lambda: np.zeros((4, 5)))
    for te in pliegues:
        q = ~np.isin(g, te); reg, mez = ajustar(X[q], y[q], f[q], w[q], g[q])
        ms = {f"nuevo {a}": modelo(reg, mez, a) for a in mez}; ms["actual"] = v1
        pickle.dump(ms, open(sys.argv[1] + f"/pliegue_{te[0]}.pkl", "wb"))
        for r, k, gr in [c for c in C if dia(c[1]) in te][::1 if 24 in te else 3]:
            s = sat(k); gr = limpiar(gr, s["bt13"])
            for n, d in estimar(s, ms).items():
                e = puntos(gr, d, bloq[r])
                for z in ("TOTAL", r, dia(k)): T[z, n] += e
        print("listo", te, flush=True)
    if pliegues: pickle.dump((bloq, dict(T)), open(sys.argv[1] + "/validacion.pkl", "wb"))
    for z in [] if not pliegues else ["TOTAL", "RMA11", "RMA20", "RMA15"] + [18, 21, 22, 23, 24]:
        for n in ms: print(z, n, texto(T[z, n]))
    if "--guardar" in sys.argv:
        a = float(sys.argv[sys.argv.index("--guardar") + 1]); reg, mez = ajustar(X, y, f, w, g); m = modelo(reg, mez, a)
        m["cerros"] = CERROS; m["entrenado"] = f"COLMAX RMA11+RMA20+RMA15, 16-24/12/2026, {len(C)} pares"
        pickle.dump(m, open(os.path.join(os.path.dirname(R.__file__), "radarsat_ml.pkl"), "wb"), protocol=4)
