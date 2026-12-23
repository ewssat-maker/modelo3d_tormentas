"""Compara radar satelital vs radar real (RMA20/RMA11) en la grilla 0,02° del NOA."""
import os, sys, json, zlib, base64, math, glob, numpy as np
from modelo3d import goes_radar as R
DIR = os.path.dirname(os.path.abspath(__file__))
CENTROS = {"RMA20": (-24.728, -64.251), "RMA11": (-27.482, -64.906)}
LAT, LON = R.grilla()


def radar_en_grilla(f):
    a = np.frombuffer(zlib.decompress(base64.b64decode(f["b"])), np.uint8).reshape(f["ny"] * 256, f["nx"] * 256).astype("float32")
    dz = a / 2.0; dz[a == 255] = np.nan
    n = 2 ** f["z"] * 256
    px = (LON + 180) / 360 * n - f["x0"] * 256
    s = np.sin(np.radians(LAT))
    py = (0.5 - np.log((1 + s) / (1 - s)) / (4 * math.pi)) * n - f["y0"] * 256
    H, W = dz.shape
    ok = (px >= 0) & (px < W - 1) & (py >= 0) & (py < H - 1)
    out = np.full(LAT.shape, np.nan, "float32")
    # máximo de los píxeles de radar que caen en la celda de 0,02° (≈ 2×2 píxeles a z=8, 1 a z=7)
    ix, iy = px[ok].astype(int), py[ok].astype(int)
    v = np.fmax(np.fmax(dz[iy, ix], dz[iy, ix + 1]), np.fmax(dz[iy + 1, ix], dz[iy + 1, ix + 1]))
    out[ok] = v
    c = CENTROS[f["radar"]]
    dist = np.hypot((LAT - c[0]) * 110.6, (LON - c[1]) * 111.3 * math.cos(math.radians(c[0])))
    out[dist > 220] = np.nan          # fuera del alcance útil
    out[dist < 8] = np.nan            # cono de silencio / ecos de tierra
    return np.where(np.isnan(out) & (dist <= 220) & (dist >= 8) & ok, 0.0, out)


def cargar_radares(ruta):
    fr = json.load(open(ruta))
    return [(f["radar"], int(f["t"]), f) for f in fr]


def sat(ts, prev=None):
    d = np.load(os.path.join(DIR, "datos", f"f_{ts}.npz"))
    return {k: d[k] for k in d.files}


def dz_sat(s, sprev=None, fn=R.reflectividad):
    dz = fn(s["bt13"], s["c08"], s["c14"], s["c15"], None if sprev is None else sprev["bt13"], s["rayos"])
    km = s["km"]
    return R.corregir_paralaje(dz, LAT, LON, R.altura_km(s["bt13"], np.where(np.isfinite(km), km * 1000, np.nan)))


def tiempos_sat():
    return sorted(int(os.path.basename(p)[2:-4]) for p in glob.glob(os.path.join(DIR, "datos", "f_*.npz")))
