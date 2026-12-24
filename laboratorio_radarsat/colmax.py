"""Radar real en máxima de columna (COLMAX, barrido de 236 km) sobre la grilla del satélite.
Entrada: JSON exportado de radar_frames_raw: r (radar), t (epoch), b (bbox), p (PNG en base64)."""
import json, base64, io, math, pickle, sys, numpy as np
from PIL import Image
from modelo3d import goes_radar as R
LAT, LON = R.grilla()


def cargar(rutas):
    out = {}
    for r in rutas:
        d = json.load(open(r)); d = d["data"]["rows"] if isinstance(d, dict) else d
        for f in d: out[(f["r"], int(f["t"]))] = f
    return out


def a_grilla(f):
    return R.png_a_grilla(base64.b64decode(f["p"]), f["b"], f["r"])


if __name__ == "__main__":
    F = cargar(sys.argv[2:]); G = {}
    for i, (k, f) in enumerate(sorted(F.items())):
        G[k] = np.round(np.nan_to_num(a_grilla(f), nan=-1) * 2).astype("int16")
    pickle.dump(G, open(sys.argv[1], "wb"), protocol=4); print(len(G))
