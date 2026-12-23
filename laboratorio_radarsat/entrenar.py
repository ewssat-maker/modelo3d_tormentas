"""Entrena el radar satelital contra el radar real (RMA20 Las Lajitas, RMA11 Termas).
Rasgos por píxel (espacio aparente del satélite) → dBZ del radar en el lugar real (corrimiento por paralaje)."""
import sys, json, glob, os, pickle, numpy as np, datetime as dt
sys.path.insert(0, '.')
from laboratorio_radarsat.comparar import *
RUTAS = glob.glob("/tmp/claude-tool-results/d3a0b0ad-390f-5679-bd49-817d0fc259e9/toolu_01MESUQMiM1QrvGUU916McDP-263e86c6.txt") + \
        glob.glob("/tmp/claude-tool-results/d3a0b0ad-390f-5679-bd49-817d0fc259e9/toolu_01BRpixodE3FKwZiBfTShgC1-3b1dea6a.txt")
NOMBRES = ["bt13", "bt_ab", "min5", "min12", "dif12", "tex", "wv", "sw", "ry", "ry_g", "km", "dmin"]


def rasgos(s):
    bt = np.nan_to_num(s["bt13"], nan=330.0).astype("float32")
    ab = np.minimum(bt, R._filtro(R._filtro(bt, 8, np.min), 8, np.max))
    m5 = R._filtro(bt, 2, np.min); m12 = R._filtro(bt, 6, np.min)
    nube = bt < 250
    media, _ = R._caja(np.where(nube, bt, np.nan), 12)
    tex = np.nan_to_num(media - bt)
    wv = np.nan_to_num(s["c08"] - bt, nan=-30); sw = np.nan_to_num(s["c14"] - s["c15"], nan=0)
    ry = s["rayos"]; ryg = R._filtro(ry, 6, np.max)
    km = np.nan_to_num(s["km"], nan=-1)
    dmin = bt - R._filtro(bt, 12, np.min)
    return np.stack([bt, ab, m5, m12, bt - m12, tex, wv, sw, ry, ryg, km, dmin], -1).astype("float32")


def etiqueta_aparente(g, s):
    """Lleva el radar (lugar real) al píxel aparente del satélite."""
    h = R.altura_km(s["bt13"], np.where(np.isfinite(s["km"]), s["km"] * 1000, np.nan))
    de, dn = R.desplazamiento_paralaje(LAT, LON, h)
    di = np.rint(de / (111.32 * np.cos(np.radians(LAT)) * R.PASO)).astype(int)
    dj = np.rint(-dn / (110.57 * R.PASO)).astype(int)
    jj, ii = np.indices(g.shape)
    nj, ni = np.clip(jj + dj, 0, g.shape[0] - 1), np.clip(ii + di, 0, g.shape[1] - 1)
    return g[nj, ni]


def armar():
    ts = set(tiempos_sat()); filas = []
    for ruta in RUTAS:
        for f in json.load(open(ruta)):
            t = int(f["t"]); k = min(ts, key=lambda x: abs(x - t))
            if abs(k - t) > 300: continue
            s = sat(k); g = radar_en_grilla(f)
            y = etiqueta_aparente(g, s)
            X = rasgos(s)
            bt = np.nan_to_num(s["bt13"], nan=330)
            y = np.where(bt > 265, np.where(np.isfinite(y), 0.0, y), y)     # ecos de tierra bajo cielo despejado
            ok = np.isfinite(y)
            rng = np.random.default_rng(t)
            sel = ok & ((bt < 255) | (rng.random(bt.shape) < 0.03))
            da = R.reflectividad(s["bt13"], s["c08"], s["c14"], s["c15"], None, s["rayos"])
            filas.append((f["radar"], k, X[sel], y[sel], np.argwhere(sel).astype("int16"), da[sel].astype("float32")))
    return filas


if __name__ == "__main__":
    F = armar()
    pickle.dump(F, open("/tmp/filas.pkl", "wb"), protocol=4)
    print(len(F), sorted(set((r, dt.datetime.utcfromtimestamp(k).date()) for r, k, *_ in F)))
