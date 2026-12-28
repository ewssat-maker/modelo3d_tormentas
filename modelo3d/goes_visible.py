"""Visible NÍTIDO del GOES-19 (canal 2, 0,64 µm), generado por nosotros desde los datos abiertos de NOAA.

Corre aparte de goes_imagenes.py para salir antes: no espera a las otras bandas. Genera dos imágenes del mismo barrido:
  vishd   toda la Argentina a 0,01° (~1 km)
  visnoa  el NOA a 0,005° (~500 m, el máximo del satélite)
Respecto del visible anterior (2,5 km, vecino más cercano): interpolación bicúbica sobre los píxeles originales, realce de
bordes, corrección por la altura del Sol y WebP en vez de PNG.

Si el cron dispara justo antes de que NOAA publique, espera el archivo (hasta GOES_ESPERA segundos) en vez de perder 10 min.

Uso:  python -m modelo3d.goes_visible
Variables: BACKEND_URL, MODELO3D_TOKEN (o GOES_TOKEN), GOES_VIS_CUADROS (3), GOES_ESPERA (100)"""
import os, io, time, datetime as dt, numpy as np
from modelo3d import goes_imagenes as G

PAIS = (G.LAT_MIN, G.LAT_MAX, G.LON_MIN, G.LON_MAX)
NOA = (-30.5, -21.5, -69.5, -61.5)                 # Jujuy, Salta, Tucumán, Catamarca, Santiago y norte de La Rioja
SALIDAS = {"visnoa": {"caja": NOA, "paso": 0.005, "nombre": "Visible nítido NOA (500 m)"},
           "vishd": {"caja": PAIS, "paso": 0.01, "nombre": "Visible nítido Argentina (1 km)"}}
CALIDAD = int(os.environ.get("GOES_VIS_CALIDAD", "82"))
PUBLICA_SEG = 10.2 * 60                             # NOAA publica el barrido 10,2 a 10,6 min después de su inicio


def leer(ds, caja):
    """Píxeles originales (sin remuestrear) que cubren la caja: solo se bajan esos bloques, no el disco completo."""
    la0, la1, lo0, lo1 = caja; p = ds["goes_imager_projection"]
    P = {"H": float(p.perspective_point_height + p.semi_major_axis), "r_eq": float(p.semi_major_axis),
         "r_pol": float(p.semi_minor_axis), "lam0": float(np.radians(p.longitude_of_projection_origin))}
    x, y = ds["x"].values.astype("float64"), ds["y"].values.astype("float64")
    dx, dy = (x[-1] - x[0]) / (len(x) - 1), (y[-1] - y[0]) / (len(y) - 1)
    lo, la = np.meshgrid(np.linspace(lo0, lo1, 80), np.linspace(la0, la1, 80)); xs, ys = G._angulos(P, la, lo)
    fx, fy = (xs - x[0]) / dx, (ys - y[0]) / dy
    j0, j1 = max(0, int(np.nanmin(fx)) - 6), min(len(x), int(np.nanmax(fx)) + 7)
    i0, i1 = max(0, int(np.nanmin(fy)) - 6), min(len(y), int(np.nanmax(fy)) + 7)
    a = ds["CMI"].isel(y=slice(i0, i1), x=slice(j0, j1)).values.astype("float32")
    return {"P": P, "a": a, "x0": x[0] + j0 * dx, "y0": y[0] + i0 * dy, "dx": dx, "dy": dy}


def dibujar(o, caja, paso, ts):
    """WebP (bytes), ancho y alto. None de noche."""
    from scipy.ndimage import map_coordinates, gaussian_filter
    from PIL import Image
    lats = np.arange(caja[1] - paso / 2, caja[0], -paso); lons = np.arange(caja[2] + paso / 2, caja[3], paso)
    lo, la = np.meshgrid(lons, lats)
    cz = G.coseno_zenital(la, lo, ts + dt.timedelta(minutes=6)).astype("float32")     # el satélite pasa por acá ~6 min después
    if float((cz > 0.08).mean()) < 0.35: return None
    ok = np.isfinite(o["a"]); a = np.clip(np.where(ok, o["a"], 0), 0, 1.3)
    a = a + 0.7 * (a - gaussian_filter(a, 1.1))                                        # realce de bordes
    if paso > 0.007: a = gaussian_filter(a, 0.55)                                      # a 1 km: evita puntitos al reducir
    xs, ys = G._angulos(o["P"], la, lo)
    pos = [(ys - o["y0"]) / o["dy"], (xs - o["x0"]) / o["dx"]]
    v = map_coordinates(a, pos, order=3, mode="nearest").astype("float32")
    falta = map_coordinates((~ok).astype("float32"), pos, order=1, mode="nearest") > 0.3 if not ok.all() else None
    r = np.clip(v / np.clip(cz, 0.12, 1), 0, 1.15)
    s = np.clip(r - 0.02, 0, 1) ** 0.6
    g = np.clip(s + 0.06 * np.sin(2 * np.pi * (s - 0.5)), 0, 1)                        # contraste suave: suelo y nubes
    alfa = np.clip((cz - 0.03) / 0.10, 0, 1)                                           # se desvanece hacia la noche
    if falta is not None: alfa = np.where(falta, 0, alfa)
    gris = Image.fromarray(np.rint(g * 255).astype("uint8"))
    if float(alfa.min()) < 1: im = Image.merge("RGBA", (gris, gris, gris, Image.fromarray(np.rint(alfa * 255).astype("uint8"))))
    else: im = gris.convert("RGB")
    b = io.BytesIO(); im.save(b, "WEBP", quality=CALIDAD, method=4)
    return b.getvalue(), im.width, im.height


def _de_dia(ts):
    return any(G.coseno_zenital(np.array(la), np.array(lo), ts) > 0.08 for la, lo in ((-24, -62), (-26, -66), (-35, -65), (-45, -69)))


def esperar_nuevo(fs, limite):
    """Si el próximo barrido está por publicarse, lo espera."""
    fin = time.time() + limite
    while True:
        fs.invalidate_cache(); arch = G.listar(fs, "C02", horas=1)
        ahora = dt.datetime.now(dt.timezone.utc)
        if not arch: return arch
        falta = (arch[-1][0] + dt.timedelta(minutes=10, seconds=PUBLICA_SEG) - ahora).total_seconds()     # publicación del próximo
        if falta > fin - time.time() or falta < -240 or time.time() >= fin: return arch
        time.sleep(min(max(falta, 3), max(1, fin - time.time())))


def correr(subir=True):
    import s3fs, xarray as xr
    if not _de_dia(dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=8)):
        print("de noche: no hay visible"); return
    fs = s3fs.S3FileSystem(anon=True)
    arch = esperar_nuevo(fs, float(os.environ.get("GOES_ESPERA", "100")))[-int(os.environ.get("GOES_VIS_CUADROS", "3")):]
    ya = {b: G.existentes(b) for b in SALIDAS} if subir else {b: set() for b in SALIDAS}
    errores = 0
    for ts, k in arch[::-1]:                                                             # el más nuevo primero
        faltan = [b for b in SALIDAS if int(ts.timestamp()) not in ya[b]]
        if not faltan: continue
        try:
            t0 = time.time()
            with xr.open_dataset(fs.open(k, block_size=8 * 2 ** 20), engine="h5netcdf") as ds:
                for b in faltan:                                                         # primero el NOA
                    c = SALIDAS[b]; res = dibujar(leer(ds, c["caja"]), c["caja"], c["paso"], ts)
                    if res is None: print(b, ts, "sin luz"); continue
                    img, w, h = res; la0, la1, lo0, lo1 = c["caja"]
                    meta = {"banda": b, "canal": "C02", "nombre": c["nombre"], "unidad": "", "w": w, "h": h,
                            "bounds": [[la0, lo0], [la1, lo1]], "leyenda": [[0, "#000000"], [1, "#ffffff"]]}
                    edad = (dt.datetime.now(dt.timezone.utc) - ts).total_seconds() / 60
                    print(b, ts.isoformat(), f"{w}x{h} {len(img) / 1e6:.2f} MB, {time.time() - t0:.1f} s, a +{edad:.1f} min del inicio del barrido")
                    if subir: G.enviar(b, ts, img, meta)
        except Exception as e:
            errores += 1; print("ERROR", ts, type(e).__name__, e)
    if errores and errores == len(arch): raise SystemExit(1)


if __name__ == "__main__":
    correr()
