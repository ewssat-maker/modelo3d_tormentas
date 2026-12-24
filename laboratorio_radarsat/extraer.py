"""Extrae, para cada barrido GOES-19 de un período, los ingredientes del radar satelital sobre la grilla del NOA (0,02°).
Uso: python3 -m laboratorio_radarsat.extraer 2026-12-22T18:00 2026-12-23T06:00  → laboratorio_radarsat/datos/f_<epoch>.npz"""
import os, sys, datetime as dt, numpy as np
from concurrent.futures import ProcessPoolExecutor
DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datos")


def uno(ts):
    import s3fs, xarray as xr
    from modelo3d import goes_imagenes as g, goes_radar as R
    sal = os.path.join(DIR, f"f_{int(ts.timestamp())}.npz")
    if os.path.exists(sal): return ts, "ya"
    fs = s3fs.S3FileSystem(anon=True)
    def canal(nombre, producto="ABI-L2-CMIPF", var="CMI", t=None):
        ts0 = t or ts
        try: ls = fs.ls(f"noaa-goes19/{producto}/{ts0:%Y}/{ts0.timetuple().tm_yday:03d}/{ts0:%H}/")
        except FileNotFoundError: return None
        k = next((k for k in ls if (f"{nombre}_G19" in k or f"M6{nombre}_G19" in k or f"{nombre}-M6_G19" in k)
                  and g._tiempo_archivo(k) and abs((g._tiempo_archivo(k) - ts0).total_seconds()) < 60), None)
        if not k: return None
        with xr.open_dataset(fs.open(k), engine="h5netcdf") as d:
            return g.recorte(d, R.PASO, var, caja=R.CAJA)[0].astype("float32")
    bt13 = canal("C13")
    if bt13 is None: return ts, "sin C13"
    out = {"bt13": bt13}
    for c in ("C08", "C14", "C15"):
        v = canal(c); out[c.lower()] = v if v is not None else np.full_like(bt13, np.nan)
    ht = canal("ACHAF", "ABI-L2-ACHAF", "HT")
    out["km"] = (g.tope_nitido(ht, bt13, R.PASO) if ht is not None else np.full_like(bt13, np.nan)).astype("float32")
    out["rayos"] = R.rayos_grilla(g._rayos_glm(fs, ts), bt13.shape).astype("float32")
    ant = ts - dt.timedelta(minutes=10)                      # cuadro anterior: enfriamiento del tope y rayos previos
    v = canal("C13", t=ant); out["bt13_prev"] = v if v is not None else np.full_like(bt13, np.nan)
    out["rayos_prev"] = R.rayos_grilla(g._rayos_glm(fs, ant), bt13.shape).astype("float32")
    os.makedirs(DIR, exist_ok=True)
    np.savez_compressed(sal, **out)
    return ts, "ok"


if __name__ == "__main__":
    a, b = (dt.datetime.fromisoformat(x).replace(tzinfo=dt.timezone.utc) for x in sys.argv[1:3])
    ts = []
    t = a
    while t <= b:
        ts.append(t + dt.timedelta(seconds=20)); t += dt.timedelta(minutes=10)
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 3) as ex:
        for r in ex.map(uno, ts): print(*r, flush=True)


def desde_lista(ruta, n=3):
    ts = [dt.datetime.fromisoformat(l.strip()) for l in open(ruta) if l.strip()]
    with ProcessPoolExecutor(n) as ex:
        for r in ex.map(uno, ts): print(*r, flush=True)
