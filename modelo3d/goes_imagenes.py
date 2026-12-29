"""Imágenes del satélite GOES-19 sobre el NOA (Salta, Jujuy, Tucumán y Catamarca): IR, vapor de agua, visible y altura del tope nuboso.

Para cada banda toma los últimos archivos ABI-L2-CMIPF del bucket abierto de NOAA, recorta la región, la reproyecta de la geometría del
satélite a latitud/longitud, la pinta con una paleta y la envía al backend (POST /api/goes/ingreso) como PNG con su georreferencia.
Solo sube los cuadros que el backend todavía no tiene.

Uso:  python -m modelo3d.goes_imagenes            (todas las bandas)
      python -m modelo3d.goes_imagenes ir va      (solo algunas: ir, va, vis, tope)
Variables: BACKEND_URL, MODELO3D_TOKEN (o GOES_TOKEN), GOES_CUADROS (cuántos cuadros por banda, por defecto 6)."""
import os, re, io, sys, json, base64, datetime as dt, numpy as np, requests

BACKEND = os.environ.get("BACKEND_URL", "https://metricmoisture-backend.onrender.com").rstrip("/")
# Región: toda la Argentina continental (de La Quiaca a Tierra del Fuego) con un margen.
# Se puede cambiar sin tocar el código: GOES_REGION="lat_min,lat_max,lon_min,lon_max" (antes solo el NOA: -29.8,-21.6,-69.4,-62.0)
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = [float(x) for x in os.environ.get("GOES_REGION", "-55.3,-21.5,-73.8,-53.3").split(",")]
# Tope de peso de cada PNG: si una imagen lo supera se reduce de a poco la resolución (el backend acepta hasta 5 MB)
PNG_MAX = int(os.environ.get("GOES_PNG_MAX", "1400000"))

# Paletas: (valor, color). IR y vapor de agua en °C de temperatura de brillo.
PALETA_IR = [(-90, "#2b0a3d"), (-80, "#ffffff"), (-70, "#d946ef"), (-65, "#ef4444"), (-60, "#f97316"), (-55, "#facc15"),
             (-50, "#22c55e"), (-40, "#38bdf8"), (-30, "#bfe6ff"), (-20, "#e5e7eb"), (0, "#9ca3af"), (20, "#4b5563"), (40, "#0b0f14")]
PALETA_VA = [(-80, "#ffffff"), (-70, "#7dd3fc"), (-60, "#2563eb"), (-50, "#38bdf8"), (-40, "#bde5f5"), (-30, "#f3ead0"),
             (-20, "#e2b45a"), (-10, "#9a6420"), (0, "#4a2a06")]
# Altura del tope de las nubes (producto ABI-L2-ACHAF, km sobre el nivel del mar)
PALETA_TOPE = [(0, "#3f3f46"), (2, "#64748b"), (4, "#93c5fd"), (6, "#38bdf8"), (8, "#22c55e"), (10, "#facc15"),
               (12, "#f97316"), (14, "#ef4444"), (16, "#d946ef"), (18, "#ffffff")]
BANDAS = {
    # paso en grados: con toda la Argentina, 0,035° (~3,5 km) en IR/vapor y 0,025° (~2,5 km) en el visible
    "ir":  {"canal": "C13", "paso": 0.035, "unidad": "°C", "paleta": PALETA_IR, "n": 6, "nombre": "Infrarrojo (10,3 µm)"},
    "va":  {"canal": "C08", "paso": 0.035, "unidad": "°C", "paleta": PALETA_VA, "n": 6, "nombre": "Vapor de agua (6,2 µm)"},
    "vis": {"canal": "C02", "paso": 0.025, "unidad": "",   "paleta": None,       "n": 4, "nombre": "Visible (0,64 µm)"},
    # tope: producto derivado de NOAA (cada 10 min, ~10 km de resolución); sin nube = transparente
    # nitidez: la altura de NOAA (10 km) se combina con el infrarrojo C13 del mismo barrido (2 km): ver tope_nitido()
    # radar satelital: dBZ tipo radar sobre el NOA a partir de varios canales + rayos (ver modelo3d/goes_radar.py)
    "radar": {"canal": "C13", "paso": 0.02, "unidad": "dBZ", "paleta": None, "n": 6, "nombre": "Radar satelital (GOES-19)"},
    "tope": {"canal": "ACHAF", "producto": "ABI-L2-ACHAF", "variable": "HT", "paso": 0.035, "unidad": "km", "paleta": PALETA_TOPE,
             "n": 6, "nombre": "Altura del tope nuboso"},
}

# ---------------------------------------------------------------- navegación GOES-R (lat/lon -> ángulos de barrido)
def _angulos(P, lat, lon):
    """Ángulos de barrido (x, y) en radianes con que el satélite ve cada punto de la superficie. Funciona con arrays."""
    la, lo = np.radians(lat), np.radians(lon); r_eq, r_pol = P["r_eq"], P["r_pol"]
    phic = np.arctan((r_pol ** 2 / r_eq ** 2) * np.tan(la))
    rc = r_pol / np.sqrt(1 - ((r_eq ** 2 - r_pol ** 2) / r_eq ** 2) * np.cos(phic) ** 2)
    sx = P["H"] - rc * np.cos(phic) * np.cos(lo - P["lam0"]); sy = -rc * np.cos(phic) * np.sin(lo - P["lam0"]); sz = rc * np.sin(phic)
    with np.errstate(invalid="ignore"):
        return np.arcsin(-sy / np.sqrt(sx ** 2 + sy ** 2 + sz ** 2)), np.arctan(sz / sx)

def _tiempo_archivo(key):
    m = re.search(r"_s(\d{13})", key)
    return dt.datetime.strptime(m.group(1), "%Y%j%H%M%S").replace(tzinfo=dt.timezone.utc) if m else None

def listar(fs, canal, horas=3, producto="ABI-L2-CMIPF"):
    """Archivos de la banda de las últimas horas, del más viejo al más nuevo: [(hora_utc, ruta)]."""
    now = dt.datetime.utcnow(); out = []
    for back in range(horas + 1):
        t = now - dt.timedelta(hours=back)
        carpeta = f"noaa-goes19/{producto}/{t:%Y}/{t.timetuple().tm_yday:03d}/{t:%H}/"
        try: ls = fs.ls(carpeta)
        except FileNotFoundError: continue
        for k in ls:
            if f"{canal}_G19" in k or f"{canal}-M6_G19" in k:
                ts = _tiempo_archivo(k)
                if ts: out.append((ts, k))
    return sorted(set(out))

# ---------------------------------------------------------------- lectura + reproyección
def malla():
    lats = np.arange(LAT_MAX, LAT_MIN, -1.0)       # se redefine por banda según el paso
    return lats

def recorte(ds, paso, variable="CMI", caja=None):
    """Valores de CMI sobre una grilla regular lat/lon (norte arriba) con el paso dado. Devuelve (matriz, lat2d, lon2d).
    caja=(lat_min, lat_max, lon_min, lon_max) para otra región que la general."""
    LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = caja or (globals()["LAT_MIN"], globals()["LAT_MAX"], globals()["LON_MIN"], globals()["LON_MAX"])
    proj = ds["goes_imager_projection"]
    P = {"H": float(proj.perspective_point_height + proj.semi_major_axis), "r_eq": float(proj.semi_major_axis),
         "r_pol": float(proj.semi_minor_axis), "lam0": float(np.radians(proj.longitude_of_projection_origin))}
    x, y = ds["x"].values.astype("float64"), ds["y"].values.astype("float64")
    lats = np.arange(LAT_MAX - paso / 2, LAT_MIN, -paso); lons = np.arange(LON_MIN + paso / 2, LON_MAX, paso)
    lon2d, lat2d = np.meshgrid(lons, lats)
    xs, ys = _angulos(P, lat2d, lon2d)
    # índice fraccionario en el eje x (creciente) e y (decreciente en GOES-R)
    fx = np.interp(xs, x, np.arange(len(x)), left=np.nan, right=np.nan)
    ordy = np.argsort(y); fy = np.interp(ys, y[ordy], ordy.astype(float), left=np.nan, right=np.nan)
    ok = np.isfinite(fx) & np.isfinite(fy)
    if not ok.any(): raise RuntimeError("la región no cae dentro de la imagen")
    ix = np.where(ok, np.rint(fx), 0).astype(int); iy = np.where(ok, np.rint(fy), 0).astype(int)
    i0, i1, j0, j1 = iy[ok].min(), iy[ok].max() + 1, ix[ok].min(), ix[ok].max() + 1
    sub = ds[variable].isel(y=slice(i0, i1), x=slice(j0, j1)).values.astype("float32")   # solo se descargan los bloques de la región
    v = sub[iy - i0, ix - j0]; v[~ok] = np.nan
    return v, lat2d, lon2d

# ---------------------------------------------------------------- colores
def _hex(c): return [int(c[i:i + 2], 16) for i in (1, 3, 5)]

def colorear(valores, paleta):
    """Matriz de valores (°C) -> RGBA uint8 interpolando la paleta; NaN transparente."""
    v = np.array([p[0] for p in paleta], float); rgb = np.array([_hex(p[1]) for p in paleta], float)
    out = np.zeros(valores.shape + (4,), np.uint8)
    ok = np.isfinite(valores); vv = np.clip(np.where(ok, valores, v[0]), v[0], v[-1])
    for k in range(3): out[..., k] = np.rint(np.interp(vv, v, rgb[:, k])).astype(np.uint8)
    out[..., 3] = np.where(ok, 255, 0)
    return out

def coseno_zenital(lat, lon, ts):
    """Coseno del ángulo cenital del Sol (fórmulas de NOAA) para cada punto."""
    doy = ts.timetuple().tm_yday; hh = ts.hour + ts.minute / 60 + ts.second / 3600
    g = 2 * np.pi / 365 * (doy - 1 + (hh - 12) / 24)
    eq = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
           - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    ha = np.radians((hh * 60 + eq + 4 * lon) / 4 - 180)
    la = np.radians(lat)
    return np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)

def imagen_visible(refl, lat2d, lon2d, ts):
    """Reflectancia -> gris con alfa. Se normaliza por el ángulo del Sol y se desvanece hacia el terminador. None si es de noche."""
    cz = coseno_zenital(lat2d, lon2d, ts)
    if float(np.nanmedian(cz)) < 0.12: return None               # de noche (o recién amaneciendo): no hay visible útil
    r = np.clip(refl / np.clip(cz, 0.2, 1), 0, 1.2)
    g = np.clip(r, 0, 1) ** 0.55                                    # realce de contraste suave
    a = np.clip((cz - 0.06) / 0.18, 0, 1) * np.isfinite(refl)
    out = np.zeros(refl.shape + (2,), np.uint8)
    out[..., 0] = np.rint(np.nan_to_num(g) * 255).astype(np.uint8); out[..., 1] = np.rint(a * 255).astype(np.uint8)
    return out

def a_png(arr):
    """PNG; si pesa más que PNG_MAX se achica un 20 % por vez (mismos límites geográficos, menos píxeles)."""
    from PIL import Image
    im = Image.fromarray(arr, "LA" if arr.shape[-1] == 2 else "RGBA")
    while True:
        b = io.BytesIO(); im.save(b, "PNG", optimize=True)
        if b.tell() <= PNG_MAX or im.width < 300:
            return b.getvalue()
        im = im.resize((int(im.width * 0.8), int(im.height * 0.8)), Image.LANCZOS)

def _caja(a, r):
    """Promedio móvil (2r+1)×(2r+1) que ignora los NaN (solo numpy)."""
    ok = np.isfinite(a); v = np.where(ok, a, 0.0)
    def suma(m):
        c = np.pad(m, r + 1, mode="constant").cumsum(0).cumsum(1)
        k = 2 * r + 1
        return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    n = suma(ok.astype("float64"))[:a.shape[0], :a.shape[1]]; s_ = suma(v)[:a.shape[0], :a.shape[1]]
    return s_, n


def tope_nitido(ht_m, bt_k, paso):
    """Altura del tope (km) con el detalle del infrarrojo.
    1) La altura de NOAA (ACHA, 10 km) se suaviza: da el valor de fondo correcto, sin escalones.
    2) Con los píxeles nublados se ajusta, para esta imagen, la relación temperatura del IR → altura (mediana por grado).
    3) Al fondo se le suma el detalle fino del IR: (altura según el IR en el píxel) − (altura según el IR suavizado).
    4) El borde de la nube sale del infrarrojo suavizado, no de los cuadrados de 10 km."""
    r = max(1, int(round(0.09 / paso)))                       # ~10 km
    km = ht_m / 1000.0
    s_, n = _caja(km, r); fondo = np.where(n > 0, s_ / np.maximum(n, 1), np.nan)
    frac = n / float((2 * r + 1) ** 2)
    sb, nb = _caja(bt_k, r); bt_s = np.where(nb > 0, sb / np.maximum(nb, 1), np.nan)
    # relación IR → altura de esta imagen
    ok = np.isfinite(km) & np.isfinite(bt_k)
    if ok.sum() < 200:
        return np.where(frac >= 0.5, fondo, np.nan)
    b = np.clip(np.rint(bt_k[ok]), 180, 320).astype(int); h = km[ok]
    xs = np.arange(180, 321); med = np.full(xs.size, np.nan)
    for i, t in enumerate(xs):
        sel = h[b == t]
        if sel.size >= 8: med[i] = np.median(sel)
    v = np.isfinite(med)
    if v.sum() < 5:
        return np.where(frac >= 0.5, fondo, np.nan)
    med = np.interp(xs, xs[v], med[v])
    med = np.maximum.accumulate(med[::-1])[::-1]          # más frío = más alto (nunca al revés)
    f = lambda t: np.interp(np.clip(t, 180, 320), xs, med)
    detalle = np.where(np.isfinite(bt_k) & np.isfinite(bt_s), f(bt_k) - f(bt_s), 0.0)
    out = fondo + detalle
    nube = (frac >= 0.5) | (np.isfinite(km) & np.isfinite(bt_k) & (f(bt_k) > 7))   # topes fríos siempre se muestran
    out = np.where(nube, np.clip(out, 0, 20), np.nan)
    return out


def generar(ds, banda, ts, ds_ir=None):
    """PNG (bytes) y metadatos de un cuadro. None si no corresponde (p. ej. visible de noche)."""
    cfg = BANDAS[banda]
    v, lat2d, lon2d = recorte(ds, cfg["paso"], cfg.get("variable", "CMI"))
    if banda == "tope":
        if ds_ir is not None:
            bt, _, _ = recorte(ds_ir, cfg["paso"], "CMI")
            km = tope_nitido(v, bt, cfg["paso"])
        else:
            km = v / 1000.0
        arr = colorear(km, cfg["paleta"]); leyenda = cfg["paleta"]
        # nubes bajas más transparentes para que se vea el mapa; desde 5 km, opacas
        arr[..., 3] = np.where(np.isfinite(km), np.rint(255 * np.clip(0.45 + 0.11 * np.nan_to_num(km), 0.45, 1.0)), 0).astype(np.uint8)
    elif banda == "vis":
        arr = imagen_visible(v, lat2d, lon2d, ts)
        if arr is None: return None
        leyenda = [[0, "#000000"], [1, "#ffffff"]]
    else:
        arr = colorear(v - 273.15, cfg["paleta"]); leyenda = cfg["paleta"]
    png = a_png(arr)
    from PIL import Image
    w, h = Image.open(io.BytesIO(png)).size
    meta = {"banda": banda, "canal": cfg["canal"], "nombre": cfg["nombre"], "unidad": cfg["unidad"], "w": w, "h": h,
            "bounds": [[LAT_MIN, LON_MIN], [LAT_MAX, LON_MAX]], "leyenda": [[a, b] for a, b in leyenda]}
    return png, meta

# ---------------------------------------------------------------- envío
def _tok(): return os.environ.get("GOES_TOKEN") or os.environ.get("MODELO3D_TOKEN", "")

def existentes(banda):
    try:
        r = requests.get(f"{BACKEND}/api/goes/{banda}/lista", timeout=60)
        r.raise_for_status(); return {c["epoch"] for c in r.json().get("cuadros", [])}
    except Exception as e:
        print("lista", banda, e); return set()

def enviar(banda, ts, png, meta):
    cuerpo = {"banda": banda, "ts": ts.isoformat(), "meta": meta, "png_b64": base64.b64encode(png).decode()}
    r = requests.post(f"{BACKEND}/api/goes/ingreso", json=cuerpo, headers={"X-Token": _tok()}, timeout=90)
    print("POST", banda, ts.isoformat(), r.status_code, r.text[:120]); r.raise_for_status()

def _rayos_glm(fs, t0, minutos=10):
    """(lat, lon) de los rayos GLM entre t0 y t0+minutos."""
    import xarray as xr
    out = []
    for h in sorted({t0.replace(minute=0, second=0, microsecond=0), (t0 + dt.timedelta(minutes=minutos)).replace(minute=0, second=0, microsecond=0)}):
        try: ls = fs.ls(f"noaa-goes19/GLM-L2-LCFA/{h:%Y}/{h.timetuple().tm_yday:03d}/{h:%H}/")
        except FileNotFoundError: continue
        for k in ls:
            t = _tiempo_archivo(k)
            if t and t0 <= t < t0 + dt.timedelta(minutes=minutos):
                try:
                    with xr.open_dataset(fs.open(k), engine="h5netcdf") as g:
                        out += list(zip(g["flash_lat"].values.tolist(), g["flash_lon"].values.tolist()))
                except Exception as e:
                    print("GLM", k, e)
    return out


def generar_radar(fs, ts, k13, kprev=None):
    """Radar satelital de un barrido: PNG + metadatos (ver modelo3d/goes_radar.py)."""
    import xarray as xr
    from modelo3d import goes_radar as R
    from modelo3d import fusion as F
    c, paso = R.CAJA, R.PASO
    # el SINARAME se pide en paralelo mientras se baja el satélite: el cuadro nunca lo espera
    pedido = F.Pedido(BACKEND, ts.timestamp() + 380, requests.get) if os.environ.get("FUSION_NOA", "1") != "0" else None
    def canal(nombre, tsx, key=None, producto="ABI-L2-CMIPF", var="CMI"):
        if key is None:                                   # mismo barrido (misma hora de inicio) en la carpeta de esa hora
            try: ls = fs.ls(f"noaa-goes19/{producto}/{tsx:%Y}/{tsx.timetuple().tm_yday:03d}/{tsx:%H}/")
            except FileNotFoundError: ls = []
            key = next((k for k in ls if (f"{nombre}_G19" in k or f"{nombre}-M6_G19" in k or f"M6{nombre}_G19" in k)
                        and _tiempo_archivo(k) and int(_tiempo_archivo(k).timestamp()) == int(tsx.timestamp())), None)
        if not key: return None
        with xr.open_dataset(fs.open(key), engine="h5netcdf") as d:
            return recorte(d, paso, var, caja=c)[0]
    lat2d, lon2d = R.grilla()

    def estimar(tsx, k13x, bt13=None):
        """dBZ (ya corregido por paralaje) de un barrido. El modelo recibe aparte los rayos y el infrarrojo de los 10 min
        anteriores: así reconoce la nube que está creciendo y no la muestra con atraso."""
        if bt13 is None:
            bt13 = canal("C13", tsx, k13x)
        if bt13 is None:
            return None
        bt08, bt14, bt15 = canal("C08", tsx), canal("C14", tsx), canal("C15", tsx)
        for _ in range(3):                    # recién publicado: los demás canales pueden tardar unos segundos más
            if bt08 is not None and bt14 is not None and bt15 is not None:
                break
            import time; time.sleep(20)
            bt08 = bt08 if bt08 is not None else canal("C08", tsx)
            bt14 = bt14 if bt14 is not None else canal("C14", tsx)
            bt15 = bt15 if bt15 is not None else canal("C15", tsx)
        # la altura del tope (ACHA) se publica ~2,5 min después: si todavía no está, se usa la del barrido anterior
        # (cambia poco en 10 min y tope_nitido le suma el detalle del infrarrojo actual). El modelo la necesita.
        ht = canal("ACHAF", tsx, producto="ABI-L2-ACHAF", var="HT")
        if ht is None:
            ht = canal("ACHAF", tsx - dt.timedelta(minutes=10), producto="ABI-L2-ACHAF", var="HT")
        km = tope_nitido(ht, bt13, paso) if ht is not None else None
        ant = _rayos_glm(fs, tsx - dt.timedelta(minutes=10), minutos=10)
        act = _rayos_glm(fs, tsx, minutos=10)
        ry10 = R.rayos_grilla(act, bt13.shape)
        ry_ant = R.rayos_grilla(ant, bt13.shape)
        ry = (ry_ant + ry10) * 0.5
        bt_ant = canal("C13", tsx - dt.timedelta(minutes=10))
        h = R.altura_km(bt13, None if km is None else km * 1000.0)
        d, ver = R.reflectividad_entrenada(bt13, bt08, bt14, bt15, ry10, km, bt_ant, ry_ant), "entrenado2"
        if d is None:
            d, ver = R.reflectividad(bt13, bt08, bt14, bt15, bt_ant, ry), "fisico"
        d = R.corregir_paralaje(d, lat2d, lon2d, h)
        return d, ver, ry10, h, bt_ant

    bt13 = canal("C13", ts, k13)
    dz, version, ry, h_km, bt_ant = estimar(ts, k13, bt13)
    dz_ant = None                                         # estimación del cuadro anterior, sin correr (para comparar con el radar)
    prev = canal("C13", ts - dt.timedelta(minutes=10), kprev) if kprev else None
    fl = None
    if prev is not None:
        try:
            fl = R.movimiento(prev, bt13)
        except Exception as e:
            print("radar satelital: sin movimiento:", e)
    # continuidad: 30 % del cuadro anterior, corrido por el movimiento de las tormentas (evita saltos bruscos de color).
    # Solo suaviza cuando el eco baja: si crece se muestra entero, para no debilitar ni atrasar las tormentas nuevas
    if prev is not None and fl is not None:
        try:
            ant = estimar(ts - dt.timedelta(minutes=10), kprev, prev)
            if ant is not None:
                dz_ant = ant[0]
                dz = np.maximum(0.7 * dz + 0.3 * R.adveccion(dz_ant, fl, 10), dz).astype("float32")
                version += "+continuidad"
        except Exception as e:
            print("radar satelital: sin cuadro anterior:", e)
    dz[dz < R.MIN_DBZ] = 0.0
    # segunda capa: lo aprendido del SINARAME (modelo3d/fusion.py). Usa solo lo que ya había llegado
    # Va solo a la imagen que se dibuja (`vista`): el campo original sigue intacto para celdas, avisos y lluvia en mm
    fus, dz_v = None, dz
    if pedido is not None:
        dz_v, fus = F.aplicar(dz, bt13, bt_ant, ry, h_km, fl, pedido.listo(), ts.timestamp() + 380, (R._modelo() or {}).get("cerros"))
    # ajuste en vivo con el radar real (Las Lajitas / Termas / Patquía) si hay imagen cerca de esta hora; si no, se
    # sigue usando la última tabla guardada, que pierde peso en 2 h
    ajuste, peso_aj = None, 0.0
    try:
        anterior = (requests.get(f"{BACKEND}/api/goes/radar/lista", timeout=20).json().get("meta") or {}).get("ajuste")
    except Exception:
        anterior = None
    edad_ant = (ts.timestamp() - anterior.get("t", 0)) / 60.0 if anterior else 0.0
    try:
        radares = R.referencia_colmax(BACKEND, int(ts.timestamp()), requests.get)
        # el satélite pasa por el NOA ~6 min después de empezar el barrido: cada imagen de radar se compara con el cuadro
        # del satélite más cercano a su hora (casi siempre el anterior, porque el radar llega con atraso)
        grupos = [(dz, bt13, [f for f in radares if f["t"] > ts.timestamp() + 80 or dz_ant is None])]
        if dz_ant is not None:
            grupos.insert(0, (dz_ant, prev, [f for f in radares if f["t"] <= ts.timestamp() + 80]))
        previa = anterior if edad_ant < 120 and (anterior or {}).get("ref") == "COLMAX" else None
        edad = edad_ant
        for d_sat, bt_sat, fs_r in grupos:
            nueva = R.ajuste_en_vivo(d_sat, fs_r, bt_sat, previa, edad) if fs_r else None
            if nueva:
                nueva["ref"] = "COLMAX"; ajuste = previa = nueva; edad = 0.0
        if ajuste:
            ajuste["t"] = int(ts.timestamp())
    except Exception as e:
        print("radar satelital: sin ajuste en vivo:", e)
    if ajuste is None and anterior and anterior.get("ref") == "COLMAX" and 0 <= edad_ant < 120:
        ajuste = anterior
    if ajuste:
        dz, peso_aj = R.aplicar_ajuste(dz, ajuste, (ts.timestamp() - ajuste.get("t", ts.timestamp())) / 60.0)
        if peso_aj > 0:
            version += "+radar"
    # estaciones: lluvia de los últimos 30 min ya guardada en la base (el backend no consulta a WU para esto)
    n_est = 0
    try:
        r = requests.get(f"{BACKEND}/api/goes/radar/estaciones", params={"t": int(ts.timestamp())}, timeout=20)
        if r.ok:
            est = r.json().get("estaciones")
            dz, n_est = R.corregir_estaciones(dz, lat2d, lon2d, est, ry); dz_v, _ = R.corregir_estaciones(dz_v, lat2d, lon2d, est, ry)
    except Exception as e:
        print("radar satelital: sin datos de estaciones:", e)
    # movimiento de las tormentas (para correr la imagen a la hora actual en el visor)
    mov = None
    if fl is not None:
        m = dz >= 30
        if m.sum() >= 20:
            vx, vy = float(fl[..., 0][m].mean()), float(fl[..., 1][m].mean())   # px por 10 min (x al este, y al sur)
            mov = {"este_kmh": round(float(vx * R.PASO * 111.32 * np.cos(np.radians(-26)) * 6), 1),
                   "norte_kmh": round(-vy * R.PASO * 110.57 * 6, 1),
                   "dlon_h": round(vx * R.PASO * 6, 4), "dlat_h": round(-vy * R.PASO * 6, 4)}
    cel = R.celdas(dz, umbral=40.0)                       # núcleos para el seguimiento de celdas (mismo método que el radar)
    png = a_png(R.colorear(R.suavizar(dz)))                # la que leen la lluvia en mm y el resto de la página
    try: vista = a_png(R.colorear(R.detalle(R.aspecto_radar(R.tapar_huecos(dz_v if fus else dz), F.mover(bt13, h_km, 300.0)))))      # lo que se ve en el mapa: solo dibujo
    except Exception as e: print('vista de radar:', type(e).__name__, e); vista = None      # la imagen principal sale igual
    from PIL import Image
    w, h = Image.open(io.BytesIO(png)).size
    meta = {"banda": "radar", "canal": "C13+C08+C14+C15+ACHA+GLM", "nombre": BANDAS["radar"]["nombre"], "unidad": "dBZ", "w": w, "h": h,
            "bounds": [[c[0], c[2]], [c[1], c[3]]], "leyenda": [[a, b] for a, b in R.PALETA_RADAR],
            "max_dbz": round(float(dz.max()), 1), "rayos": int(len(ry.nonzero()[0]) > 0), "celdas": cel,
            "version": version, "estaciones_secas": n_est, "mov": mov, "ajuste": ajuste, "ajuste_peso": peso_aj, "fusion": fus}
    return png, meta, vista


def correr(bandas=None, n=None, subir=True):
    import s3fs, xarray as xr
    fs = s3fs.S3FileSystem(anon=True); resumen = {}
    # el radar satelital va primero: es el más urgente y así se publica ~1 min antes
    for banda in sorted(bandas or list(BANDAS), key=lambda b: b != "radar"):
        cfg = BANDAS[banda]; cuantos = int(n or os.environ.get("GOES_CUADROS", cfg["n"]))
        try:
            archivos = listar(fs, cfg["canal"], producto=cfg.get("producto", "ABI-L2-CMIPF"))[-cuantos:]
            ya = existentes(banda) if subir else set()
            nuevos = [(t, k) for t, k in archivos if int(t.timestamp()) not in ya]
            ir_por_t = {}
            if banda == "tope" and nuevos:                     # IR C13 del mismo barrido, para la nitidez
                ir_por_t = {int(t.timestamp()): k for t, k in listar(fs, "C13")}
            hechos = 0
            if banda == "radar":
                todos = {int(t.timestamp()): k for t, k in archivos}
                for ts, key in nuevos:
                    res = generar_radar(fs, ts, key, todos.get(int(ts.timestamp()) - 600))
                    if subir:
                        enviar(banda, ts, *res[:2])
                        try: res[2] and enviar("radarvista", ts, res[2], {"bounds": res[1]["bounds"]})      # después de la principal: si falla, no la afecta
                        except Exception as e: print("vista de radar:", type(e).__name__, e)
                    hechos += 1
                resumen[banda] = {"archivos": len(archivos), "enviados": hechos}
                continue
            for ts, key in nuevos:
                k_ir = ir_por_t.get(int(ts.timestamp()))
                with xr.open_dataset(fs.open(key), engine="h5netcdf") as ds:
                    if k_ir:
                        with xr.open_dataset(fs.open(k_ir), engine="h5netcdf") as ds_ir:
                            res = generar(ds, banda, ts, ds_ir)
                    else:
                        res = generar(ds, banda, ts)
                if res is None: print(banda, ts.isoformat(), "omitido (sin luz solar)"); continue
                if subir: enviar(banda, ts, *res)
                hechos += 1
            resumen[banda] = {"archivos": len(archivos), "enviados": hechos}
        except Exception as e:
            print("ERROR", banda, type(e).__name__, e); resumen[banda] = {"error": f"{type(e).__name__}: {e}"}
    print(json.dumps(resumen)); return resumen

if __name__ == "__main__":
    correr([a for a in sys.argv[1:] if a in BANDAS] or None)
