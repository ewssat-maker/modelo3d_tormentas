"""Radar NOA: segunda capa del radar satelital. Junta la estimación del satélite con la última imagen del SINARAME (visor
público de la Subsecretaría de Recursos Hídricos, máxima de columna, llega 15–30 min tarde) corrida hasta la hora del
satélite con el movimiento de las tormentas. Un modelo chico aprende cuánto creerle a cada uno en cada punto; donde no hay
radar (o no llega) usa solo el satélite, así la imagen nunca depende del SINARAME.

El modelo está en fusion_ml.pkl y lo renueva laboratorio_radarsat/aprender.py con los cuadros nuevos del SINARAME."""
import os, io, math, pickle, datetime as dt, numpy as np
from modelo3d import goes_radar as R

ARCHIVO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fusion_ml.pkl")
RADARES = ("RMA11", "RMA20", "RMA15")
MAX_ATRASO = 50.0                                         # min: una imagen de radar más vieja que esto no se usa
NOMBRES = ("sat", "sat_max", "sat_media", "bt", "bt_min", "rayos", "enfria", "rad", "rad_max", "rad_media", "rad_max13", "atraso", "dist")
N_SAT = 7                                                 # los primeros 7 no dependen del radar
LAT, LON = R.grilla()


def mover(campo, h, relleno):
    """Lleva un campo del satélite a su lugar real (paralaje); los huecos toman el valor sin mover."""
    de, dn = R.desplazamiento_paralaje(LAT, LON, h)
    di = np.rint(de / (111.32 * np.cos(np.radians(LAT)) * R.PASO)).astype(int); dj = np.rint(-dn / (110.57 * R.PASO)).astype(int)
    jj, ii = np.indices(campo.shape)
    out = np.where(np.isfinite(campo), campo, relleno).astype("float32"); H, W = campo.shape
    # inversa aproximada: el corrimiento cambia despacio, alcanza con mirar el del propio punto
    return out[np.clip(jj - dj, 0, H - 1), np.clip(ii - di, 0, W - 1)]


def sin_cerros(g, radar, bt, cerros=None):
    """Quita los ecos fijos (cerros) y los que no tienen ninguna nube fría a ~13 km."""
    g = g.astype("float32").copy(); b = np.nan_to_num(bt, nan=330.0)
    m = (cerros or {}).get(radar)
    if m is not None: g[np.unpackbits(m)[:g.size].reshape(g.shape).astype(bool)] = np.nan
    g[(R._filtro(b, 6, np.min) > 258) & (g >= 10)] = np.nan
    return np.where((b > 275) & np.isfinite(g), 0, g).astype("float32")


def rasgos(dz_sat, bt, bt_prev, rayos, h, flujo, radares, t_obs, cerros=None):
    """Datos por píxel. `radares`: [{radar, t, grilla}] (lo más nuevo de cada uno); `t_obs`: hora real del satélite sobre el NOA."""
    b = mover(bt, h, 330.0); bp = mover(bt_prev, h, 330.0) if bt_prev is not None and np.isfinite(bt_prev).any() else np.full_like(b, np.nan)
    m, _ = R._caja(dz_sat, 3)
    X = [dz_sat, R._filtro(dz_sat, 2, np.max), m, b, R._filtro(b, 3, np.min), mover(rayos, h, 0.0), R._filtro(b, 2, np.min) - R._filtro(bp, 2, np.min)]
    nan = np.full(b.shape, np.nan, "float32"); q = [nan.copy() for _ in range(6)]
    for f in radares or []:
        at = (t_obs - f["t"]) / 60.0
        if not -8 <= at <= MAX_ATRASO: continue
        g = sin_cerros(f["grilla"], f["radar"], bt, cerros); ok = np.isfinite(g); a = np.where(ok, g, 0).astype("float32")
        if flujo is not None and abs(at) > 1: a = R.adveccion(a, flujo, at)
        me, _ = R._caja(a, 3); c = R.CENTROS_RADAR[f["radar"]]
        d = np.hypot((LAT - c[0]) * 110.6, (LON - c[1]) * 111.3 * np.cos(np.radians(c[0])))
        v = [a, R._filtro(a, 2, np.max), me, R._filtro(a, 6, np.max), np.full_like(a, at), d]
        usa = ok & (~np.isfinite(q[5]) | (d < q[5]))        # donde llegan dos radares, el más cercano (ve más bajo)
        for z, w in zip(q, v): z[usa] = w[usa]
    return np.stack(X + q, -1).astype("float32")


def ensanchar_nucleos(dz, sat, radio_km=6, caida=2.0, tope=46.0):
    """Los núcleos de 50 dBZ o más del satélite salen más chicos que en el radar: se les agrega un borde redondo de hasta
    `radio_km` que baja `caida` dBZ por km y nunca pasa de `tope`, así no se pinta eco de granizo donde no lo había. El centro
    no cambia. Tormenta del 29/12/2026: área ≥40 dBZ 0,49 → 0,75 de la del radar; acierto punto a punto 0,206 → 0,229."""
    r = int(radio_km // 2); H, W = dz.shape; borde = np.zeros((H, W), "float32")
    n = np.pad(np.where(sat >= 50, sat, 0).astype("float32"), r)
    for j in range(-r, r + 1):
        for i in range(-r, r + 1):
            d = 2 * np.hypot(i, j)
            if 0 < d <= radio_km:
                h = n[r + j:r + j + H, r + i:r + i + W]; borde = np.maximum(borde, np.where(h > 0, h - caida * d, 0))
    return np.maximum(dz, np.minimum(borde, tope)).astype("float32")


def predecir(m, X):
    """dBZ final. Sin radar en un punto se usa la variante "solo satélite"."""
    rad = np.isfinite(X[..., 7]); out = np.zeros(rad.shape, "float32")
    hay = (X[..., 1] > 0) | (np.nan_to_num(X[..., 10]) > 0) | (X[..., 4] < 250)
    for parte, usa in (("con", hay & rad), ("sin", hay & ~rad)):
        if not usa.any(): continue
        x = X[usa] if parte == "con" else X[usa][:, :N_SAT]
        out[usa] = np.interp(m[parte]["reg"].predict(x), m[parte]["q_x"], m[parte]["q_y"])
    # mitad modelo, mitad radar corrido (en la validación por días juntos aciertan más que cada uno por su lado)
    rc = np.where(rad, np.nan_to_num(X[..., 7]), out)
    mz = np.where((rc > 0) & (out > 0), 0.5 * rc + 0.5 * out, np.where(rc > 0, rc, np.where(out >= 25, out, 0)))
    # los núcleos del satélite no se tocan: 40 dBZ o más queda igual, y nada nuevo llega a 40 (de 34 a 40 se pasa de a poco)
    sat = X[..., 0]; r = np.clip((sat - 34.0) / 6.0, 0, 1)
    out = np.where(sat >= 40, sat, np.minimum((1 - r) * mz + r * np.maximum(sat, mz), 39.4)).astype("float32")
    if out.ndim == 2: out = ensanchar_nucleos(out, sat)      # hace falta la imagen entera, no puntos sueltos
    out[out < R.MIN_DBZ] = 0.0
    return out


def modelo():
    try:
        with open(ARCHIVO, "rb") as f: return pickle.load(f)
    except Exception as e:
        print("radar NOA: sin modelo de fusión:", e); return None


def png_sinarame(datos, limites, radar):
    """PNG con paleta del visor (el índice es el valor: -15 a 75 dBZ) → grilla del satélite. Lineal en Mercator."""
    from PIL import Image
    im = Image.open(io.BytesIO(datos))
    if im.mode != "P": raise ValueError("el visor cambió el formato de la imagen")
    ix = np.asarray(im); alfa = np.asarray(im.convert("RGBA"))[..., 3]; n = min(254, len(im.getpalette()) // 3)
    dz = np.where((alfa >= 40) & (ix < n - 1), -15.0 + ix * 90.0 / 254.0, 0.0).astype("float32"); dz[dz < 0] = 0
    H, W = dz.shape; (s, w), (no, e) = limites; my = lambda la: np.arcsinh(np.tan(np.radians(la)))
    px = np.floor((LON - w) / (e - w) * W).astype(int); py = np.floor((my(no) - my(LAT)) / (my(no) - my(s)) * H).astype(int)
    ok = (px >= 0) & (px < W - 1) & (py >= 0) & (py < H - 1); out = np.full(LAT.shape, np.nan, "float32"); a, b = py[ok], px[ok]
    out[ok] = np.maximum(np.maximum(dz[a, b], dz[a, b + 1]), np.maximum(dz[a + 1, b], dz[a + 1, b + 1]))
    c = R.CENTROS_RADAR[radar]; d = np.hypot((LAT - c[0]) * 110.6, (LON - c[1]) * 111.3 * np.cos(np.radians(c[0])))
    out[(d > 236) | (d < 10)] = np.nan
    return out


def ultimas_sinarame(backend, t_obs, obtener):
    """Última imagen del SINARAME de cada radar, por las rutas públicas del servidor. Si algo falla, ese radar se saltea."""
    out = []
    for code in RADARES:
        try:
            r = obtener(f"{backend}/api/radar_sinarame/{code}/ultima", timeout=25); r.raise_for_status(); d = r.json()
            t = dt.datetime.fromisoformat(d["hora"]).timestamp()
            if not -8 <= (t_obs - t) / 60 <= MAX_ATRASO: continue
            p = obtener(f"{backend}/api/img_proxy", params={"u": d["url"]}, timeout=25); p.raise_for_status()
            out.append({"radar": code, "t": int(t), "grilla": png_sinarame(p.content, d["bounds"], code)})
        except Exception as e:
            print("radar NOA: sin SINARAME de", code, type(e).__name__, e)
    return out


def para_ajuste(radares, bt, flujo, t_obs, cerros=None, maximo=40.0):
    """Las imágenes del SINARAME listas para el ajuste en vivo (goes_radar.ajuste_en_vivo): sin cerros y corridas hasta la
    hora del satélite con el movimiento de las tormentas. Las de más de `maximo` minutos no se usan."""
    out = []
    for f in radares or []:
        at = (t_obs - f["t"]) / 60.0
        if not -8 <= at <= maximo: continue
        g = sin_cerros(f["grilla"], f["radar"], bt, cerros); ok = np.isfinite(g); a = np.where(ok, g, 0).astype("float32")
        if flujo is not None and abs(at) > 1: a = R.adveccion(a, flujo, at)
        out.append({"radar": f["radar"], "t": f["t"], "grilla": np.where(ok, a, np.nan).astype("float32")})
    return out


class Pedido:
    """Pide el SINARAME en paralelo mientras se baja el satélite. El cuadro NUNCA lo espera: si al terminar el satélite la
    respuesta no llegó, sale sin ella (y el modelo usa la variante "solo satélite")."""
    def __init__(self, backend, t_obs, obtener, buscar=None):
        import threading
        self._r = None
        def ir():
            try: self._r = (buscar or ultimas_sinarame)(backend, t_obs, obtener)
            except Exception as e: print("radar NOA: SINARAME:", type(e).__name__, e)
        threading.Thread(target=ir, daemon=True).start()

    def listo(self): return self._r or []


def aplicar(dz, bt, bt_prev, rayos, h, flujo, radares, t_obs, cerros=None, m=None):
    """(dz corregido, detalle para los metadatos). Ante cualquier problema devuelve la imagen original."""
    m = m or modelo()
    if not m: return dz, None
    try:
        X = rasgos(dz, bt, bt_prev, rayos, h, flujo, radares, t_obs, cerros)
        return predecir(m, X), {"modelo": m.get("id"), "sinarame": {f["radar"]: f["t"] for f in radares or []}}
    except Exception as e:
        print("radar NOA: sin fusión:", type(e).__name__, e); return dz, None
