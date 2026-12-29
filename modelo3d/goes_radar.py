"""Radar satelital (GOES-19): una imagen "tipo radar" en dBZ para cuando el radar de Termas (u otro) no está.

No reemplaza a un radar: el satélite ve el TOPE de la nube, no la lluvia de adentro. Pero combinando varios datos del mismo
barrido se acerca bastante más que el infrarrojo solo:

1) Corrección de paralaje: desde el GOES-19 (75,2° O) un tope de 14 km sobre el NOA se ve corrido 8–12 km hacia el sudeste.
   Con la altura del tope de cada píxel se lo devuelve a su lugar real (coincide con el radar y las localidades).
2) Núcleos vs yunques:
   - temperatura del tope (canal 13, 2 km) → reflectividad de base;
   - textura: los núcleos son más fríos que su entorno (como el Hydro-Estimator de NOAA); los yunques planos se rebajan;
   - vapor de agua − infrarrojo (canal 8 − canal 13) ≥ −1 K: tope que perfora la tropopausa (núcleo intenso) → refuerzo;
   - ventana partida (canal 14 − canal 15) > 2 K con tope no tan frío: cirro fino sin lluvia → se apaga;
   - enfriamiento del tope respecto del cuadro anterior (nube que crece) → refuerzo.
3) Rayos GLM de esos 10 minutos: mucha actividad eléctrica en poco espacio asegura reflectividad alta (35, 42 o 48 dBZ).
4) Se pinta con la MISMA escala de colores del radar (dBZ). Debajo de 18 dBZ, transparente.
"""
import math, datetime as dt, numpy as np

# Región del NOA (igual que la lluvia satelital del servidor) y 2 km de grilla
CAJA = (-30.5, -21.5, -69.0, -61.5)
PASO = 0.02
LON_SAT = -75.2
R_T, H_SAT = 6371.0, 35786.0

# Escala de colores del radar (dBZ), la misma de la página
PALETA_RADAR = [(10, "#439cb3"), (12.5, "#3be580"), (15, "#37dd70"), (17.5, "#2ccc64"), (20, "#22bd5a"), (22.5, "#16ae50"),
                (25, "#10a144"), (27.5, "#54bc2e"), (30, "#93d61b"), (32.5, "#cbdf0b"), (35, "#f4b701"), (37.5, "#e66003"),
                (40, "#c72503"), (42.5, "#960701"), (45, "#5d0313"), (47.5, "#650056"), (50, "#9f0089"), (52.5, "#68005b"),
                (55, "#18586e"), (57.5, "#00c4c4"), (60, "#086a6a")]
MIN_DBZ = 18.0

# Temperatura del tope (K) → reflectividad de base (dBZ)
# (calibrado más suave el 22/12: con refuerzos encima, la tabla anterior pintaba áreas enteras de 55–60 dBZ)
_TB = np.array([185, 195, 205, 215, 225, 235, 245], float)
_DZ = np.array([42, 38, 35, 32, 28, 23, 18], float)


def _caja(a, r):
    ok = np.isfinite(a); v = np.where(ok, a, 0.0)
    def suma(m):
        c = np.pad(m, r + 1, mode="constant").cumsum(0).cumsum(1); k = 2 * r + 1
        return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k])[:a.shape[0], :a.shape[1]]
    n = suma(ok.astype("float64")); s = suma(v)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan), n


def grilla():
    lats = np.arange(CAJA[1] - PASO / 2, CAJA[0], -PASO); lons = np.arange(CAJA[2] + PASO / 2, CAJA[3], PASO)
    lon2d, lat2d = np.meshgrid(lons, lats)
    return lat2d, lon2d


def desplazamiento_paralaje(lat2d, lon2d, h_km):
    """Corrimiento (km este, km norte) que hay que APLICAR al punto aparente para llevarlo a su lugar real."""
    la, lo = np.radians(lat2d), np.radians(lon2d); ls = math.radians(LON_SAT)
    # vectores (esfera) del punto y del satélite
    p = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1) * R_T
    s = np.array([math.cos(ls), math.sin(ls), 0.0]) * (R_T + H_SAT)
    v = s - p; v /= np.linalg.norm(v, axis=-1, keepdims=True)
    up = p / R_T
    este = np.stack([-np.sin(lo), np.cos(lo), np.zeros_like(lo)], -1)
    norte = np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)], -1)
    cz = (v * up).sum(-1); ve, vn = (v * este).sum(-1), (v * norte).sum(-1)
    tanz = np.sqrt(np.maximum(0, 1 - cz ** 2)) / np.maximum(cz, 1e-3)
    az = np.hypot(ve, vn) + 1e-9
    d = np.nan_to_num(h_km) * tanz                       # el punto real está más cerca del satélite
    return d * ve / az, d * vn / az


def corregir_paralaje(campo, lat2d, lon2d, h_km):
    """Mueve cada píxel a su lugar real (se queda con el máximo si dos caen juntos) y rellena huecos de un píxel."""
    de, dn = desplazamiento_paralaje(lat2d, lon2d, h_km)
    di = np.rint(de / (111.32 * np.cos(np.radians(lat2d)) * PASO)).astype(int)
    dj = np.rint(-dn / (110.57 * PASO)).astype(int)
    H, W = campo.shape
    jj, ii = np.indices(campo.shape)
    nj, ni = jj + dj, ii + di
    ok = np.isfinite(campo) & (campo > 0) & (nj >= 0) & (nj < H) & (ni >= 0) & (ni < W)
    out = np.zeros_like(campo)
    np.maximum.at(out, (nj[ok], ni[ok]), campo[ok])
    # huecos aislados por el corrimiento: se completan con el máximo de los vecinos si están rodeados
    vec = np.stack([np.roll(np.roll(out, a, 0), b, 1) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b])
    rodeado = (vec > 0).sum(0) >= 5
    out = np.where((out == 0) & rodeado, vec.max(0), out)
    return out


def rayos_grilla(flashes, shape, radio_px=4):
    """Rayos de los últimos 10 min a ≤ ~8 km de cada píxel."""
    cuenta = np.zeros(shape)
    for la, lo in flashes:
        if not (CAJA[0] <= la <= CAJA[1] and CAJA[2] <= lo <= CAJA[3]):
            continue
        j, i = int((CAJA[1] - la) / PASO), int((lo - CAJA[2]) / PASO)
        cuenta[max(0, j - radio_px):j + radio_px + 1, max(0, i - radio_px):i + radio_px + 1] += 1
    return cuenta


def _filtro(a, r, f):
    """Mínimo o máximo móvil (2r+1)×(2r+1) con pasos de 3×3 (solo numpy)."""
    v = a.copy()
    for _ in range(r):
        p = np.pad(v, 1, mode="edge")
        v = f(np.stack([p[1 + dj:p.shape[0] - 1 + dj, 1 + di:p.shape[1] - 1 + di] for dj in (-1, 0, 1) for di in (-1, 0, 1)]), axis=0)
    return v


def reflectividad(bt13, bt08=None, bt14=None, bt15=None, bt13_prev=None, rayos=None):
    """dBZ aparente (sin paralaje) a partir de los canales del mismo barrido."""
    # Tormentas maduras muestran en el infrarrojo un anillo frío con el centro más tibio (tope que sobresale y se calienta):
    # en el radar ese centro es el núcleo. Una "apertura" (mínimo y después máximo de ~16 km) rellena esos centros tibios.
    bt13 = np.where(np.isfinite(bt13), np.minimum(bt13, _filtro(_filtro(np.nan_to_num(bt13, nan=330.0), 8, np.min), 8, np.max)), bt13)
    dz = np.interp(np.nan_to_num(bt13, nan=330.0), _TB, _DZ, left=_DZ[0], right=0.0)
    dz[np.nan_to_num(bt13, nan=330.0) > 245] = 0.0
    nube = dz > 0
    # textura: más frío que el entorno de ~25 km = núcleo; más cálido = borde o yunque
    # el entorno se mide SOLO con píxeles nublados: si no, el borde de una nube grande queda "más frío que el entorno"
    # (por el cielo despejado de al lado) y se pinta un anillo intenso alrededor de un centro débil
    media, _ = _caja(np.where(nube, bt13, np.nan), 12)
    d = media - bt13
    dz = np.where(nube, dz + np.clip(np.nan_to_num(d) * 0.6, -6, 6), dz)
    if bt08 is not None:                                   # topes que perforan la tropopausa
        wv = bt08 - bt13
        dz = np.where(nube & (wv >= -1.0), dz + 3, dz)
    if bt14 is not None and bt15 is not None:              # cirro fino: no llueve
        sw = bt14 - bt15
        dz = np.where(nube & (sw > 2.0) & (bt13 > 215), dz - 15, dz)
    if bt13_prev is not None:                              # nube que crece (se enfría en 10 min)
        enf = bt13 - bt13_prev
        dz = np.where(nube & (enf < -6) & (bt13 < 240), dz + 3, dz)
    if rayos is not None:
        frio = np.nan_to_num(bt13, nan=330.0) < 225
        nucleo = np.nan_to_num(d) > -1                      # el piso por rayos no se aplica en la parte más cálida del yunque
        for n, piso in ((1, 33.0), (5, 38.0), (15, 43.0)):
            dz = np.where(frio & nucleo & (rayos >= n), np.maximum(dz, piso), dz)
    # techo suave: por encima de 45 dBZ cada refuerzo vale la mitad (un radar casi nunca ve áreas grandes > 55)
    dz = np.where(dz > 45, 45 + (dz - 45) * 0.5, dz)
    dz = np.clip(dz, 0, 60)
    dz[dz < MIN_DBZ] = 0.0
    return dz


def colorear(dz):
    h, w = dz.shape
    img = np.zeros((h, w, 4), np.uint8)
    for umbral, hx in PALETA_RADAR:
        m = dz >= umbral
        img[m, 0], img[m, 1], img[m, 2] = int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)
        img[m, 3] = 215
    return img


def altura_km(bt13, ht_m=None):
    """Altura del tope para el paralaje: la de NOAA si está; si no, estimada desde el infrarrojo."""
    est = np.clip((295.0 - np.nan_to_num(bt13, nan=295.0)) / 6.5, 0, 17)
    if ht_m is None:
        return est
    h = ht_m / 1000.0
    return np.where(np.isfinite(h), h, est)


def suavizar(dz, factor=2):
    """Imagen más suave: promedio 3×3 dos veces (sin agrandar los bordes) y el doble de resolución con interpolación."""
    from PIL import Image
    v = dz.astype("float32")
    for _ in range(2):
        m, _n = _caja(np.where(v > 0, v, np.nan), 1)
        v = np.where(v > 0, np.nan_to_num(m), 0.0).astype("float32")
    h, w = v.shape
    up = np.asarray(Image.fromarray(v, "F").resize((w * factor, h * factor), Image.BILINEAR))
    up = np.where(up >= MIN_DBZ, up, 0.0)
    return up


def detalle(dz, factor=2):
    """Pasa la estimación al doble de resolución por interpolación dentro del eco, sin promediarla antes (suavizar() la
    promedia dos veces y le saca intensidad y detalle)."""
    from PIL import Image
    v = dz.astype("float32"); h, w = v.shape; eco = (v >= MIN_DBZ).astype("float32")
    am = lambda a: np.asarray(Image.fromarray(a, "F").resize((w * factor, h * factor), Image.BILINEAR))
    n = am(eco); up = am(np.where(eco > 0, v, 0).astype("float32")) / np.maximum(n, 1e-3)      # el borde no se destiñe
    return np.where(n >= 0.5, up, 0.0).astype("float32")


# Aspecto de radar. Variación fina (desvío, en dBZ, respecto del promedio de ~10 km) según el nivel de dBZ, medida en las
# imágenes de máxima de columna de WebMet guardadas (laboratorio_radarsat/aspecto.py), y la que ya trae la estimación.
ASPECTO = {"nivel": [18, 22, 26, 30, 34, 38], "radar": [0.7, 1.5, 2.5, 3.1, 3.0, 3.1], "propio": [0.5, 1.0, 1.7, 2.3, 2.6, 2.8]}


def tapar_huecos(dz):
    """SOLO DIBUJO: los puntos sueltos que la corrección de paralaje deja vacíos adentro de una tormenta toman la mediana
    de sus 8 vecinos. Solo sube huecos (≥6 dBZ por debajo de la mediana): no baja ningún máximo ni agranda el eco."""
    out = dz.astype("float32")
    for _ in range(2):
        p = np.pad(out, 1, mode="edge"); H, W = out.shape
        v = np.stack([p[1 + a:H + 1 + a, 1 + b:W + 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b])
        med = np.sort(v, 0)[3]                             # mediana baja: hacen falta 5 vecinos con ese valor o más
        out = np.where(out < med - 6, med, out)
    return out


def aspecto_radar(dz, bt_real, techo=39.4):
    """SOLO DIBUJO: le da a la imagen la variación fina de un radar. El dibujo del detalle sale del infrarrojo de 2 km del
    mismo barrido (más frío que su entorno = más eco), no de números al azar: por eso se mueve con las nubes y no parpadea.
    Lo aprendido de WebMet es solo cuánto varía. Los puntos de 40 dBZ o más no se tocan, ninguno llega a 40 por la
    textura, y no aparecen ni desaparecen ecos. No usar para celdas, avisos ni lluvia."""
    b = np.nan_to_num(bt_real, nan=300.0).astype("float32"); eco = dz >= MIN_DBZ
    m, _ = _caja(b, 2); d = m - b; v, _ = _caja(d ** 2, 5)
    p = np.clip(d / np.maximum(np.sqrt(np.maximum(v, 0)), 0.35), -2, 2)
    falta = np.sqrt(np.maximum(np.square(ASPECTO["radar"]) - np.square(ASPECTO["propio"]), 0))
    t = p * np.interp(dz, ASPECTO["nivel"], falta) * np.clip((40.0 - dz) / 3.0, 0, 1)
    c, _ = _caja(np.where(eco, t, np.nan), 4); t = t - np.nan_to_num(c)                      # sin sesgo: no sube ni baja la zona
    out = np.where(dz >= 40, dz, np.clip(dz + t, MIN_DBZ, techo))
    return np.where(eco, out, 0.0).astype("float32")


def celdas(dz, umbral=40.0, min_px=4):
    """Celdas de tormenta (≥ umbral dBZ) como las del radar: centro ponderado, dBZ máximo y área."""
    H, W = dz.shape
    marca = dz >= umbral
    vistos = np.zeros_like(marca)
    out = []
    km2 = (PASO * 111.0) ** 2
    for j0, i0 in zip(*np.nonzero(marca)):
        if vistos[j0, i0]:
            continue
        pila, comp = [(j0, i0)], []
        vistos[j0, i0] = True
        while pila:
            j, i = pila.pop(); comp.append((j, i))
            for dj in (-1, 0, 1):
                for di in (-1, 0, 1):
                    a, b = j + dj, i + di
                    if 0 <= a < H and 0 <= b < W and marca[a, b] and not vistos[a, b]:
                        vistos[a, b] = True; pila.append((a, b))
        if len(comp) < min_px:
            continue
        jj = np.array([c[0] for c in comp]); ii = np.array([c[1] for c in comp]); v = dz[jj, ii]
        w = np.maximum(v - (umbral - 5), 1.0)
        jc, ic = float((jj * w).sum() / w.sum()), float((ii * w).sum() / w.sum())
        lat = CAJA[1] - (jc + 0.5) * PASO; lon = CAJA[2] + (ic + 0.5) * PASO
        out.append({"lat": round(lat, 4), "lon": round(lon, 4), "max_dbz": round(float(v.max()), 1),
                    "area_km2": round(len(comp) * km2 * math.cos(math.radians(lat)), 1)})
    out.sort(key=lambda c: (-c["max_dbz"], -c["area_km2"]))
    return out[:30]


# ---------------------------------------------------------------------------------------------------------
# Versión entrenada (laboratorio_radarsat/): un modelo aprendido contra los radares RMA20 (Las Lajitas) y RMA11
# (Termas) se mezcla con la estimación física de arriba y el resultado se lleva a la distribución de dBZ del radar
# real (emparejamiento de cuantiles). En la validación por día dejado afuera bajó la falsa alarma de ~0,7 a ~0,35
# y subió el acierto (CSI) en ≥40 dBZ de 0,30 a 0,50. Si el modelo no se puede cargar, se usa la versión física.
_ML = None


def _modelo():
    global _ML
    if _ML is None:
        try:
            import pickle, os
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "radarsat_ml.pkl"), "rb") as f:
                _ML = pickle.load(f)
        except Exception as e:                                   # sin scikit-learn o archivo ausente
            print("radar satelital: modelo entrenado no disponible:", e)
            _ML = False
    return _ML


def rasgos(bt13, bt08, bt14, bt15, rayos, km, bt13_prev=None, rayos_prev=None):
    """16 datos por píxel; los modelos anteriores usan solo los 12 primeros."""
    bt = np.nan_to_num(bt13, nan=330.0).astype("float32")
    ab = np.minimum(bt, _filtro(_filtro(bt, 8, np.min), 8, np.max))
    m5 = _filtro(bt, 2, np.min); m12 = _filtro(bt, 6, np.min)
    media, _ = _caja(np.where(bt < 250, bt, np.nan), 12)
    tex = np.nan_to_num(media - bt)
    nanv = np.full_like(bt, np.nan)
    wv = np.nan_to_num((nanv if bt08 is None else bt08) - bt, nan=-30)
    sw = np.nan_to_num((nanv if bt14 is None else bt14) - (nanv if bt15 is None else bt15), nan=0)
    ry = np.zeros_like(bt) if rayos is None else rayos.astype("float32")
    ryg = _filtro(ry, 6, np.max)
    k = np.nan_to_num(nanv if km is None else km, nan=-1)
    dmin = bt - _filtro(bt, 12, np.min)
    # nube que crece: enfriamiento en 10 min del píxel y del mínimo cercano (este no se confunde con el movimiento)
    if bt13_prev is None or not np.isfinite(bt13_prev).any():
        enf = enf5 = enf12 = nanv
    else:
        pv = np.nan_to_num(bt13_prev, nan=330.0).astype("float32")
        enf, enf5, enf12 = bt - pv, m5 - _filtro(pv, 2, np.min), m12 - _filtro(pv, 6, np.min)
    rp = nanv if rayos_prev is None else _filtro(np.asarray(rayos_prev, "float32"), 6, np.max)
    return np.stack([bt, ab, m5, m12, bt - m12, tex, wv, sw, ry, ryg, k, dmin, enf, enf5, enf12, rp], -1).astype("float32")


def reflectividad_entrenada(bt13, bt08=None, bt14=None, bt15=None, rayos=None, km=None, bt13_prev=None, rayos_prev=None):
    """dBZ aparente (sin paralaje) con el modelo entrenado; None si no hay modelo."""
    m = _modelo()
    if not m:
        return None
    fis = reflectividad(bt13, bt08, bt14, bt15, None, rayos)
    X = rasgos(bt13, bt08, bt14, bt15, rayos, km, bt13_prev, rayos_prev)[..., :m.get("n_rasgos", 12)]
    a = m.get("mezcla", 0.5)
    pred = m["reg"].predict(X.reshape(-1, X.shape[-1])).reshape(fis.shape)
    dz = np.interp(a * pred / 50 + (1 - a) * fis / 50, m["q_score"], m["q_dbz"]).astype("float32")
    dz[(dz < MIN_DBZ) | ~np.isfinite(np.asarray(bt13, float))] = 0.0
    return dz


def corregir_estaciones(dz, lat2d, lon2d, estaciones, rayos=None, radio_km=10.0, techo=22.0):
    """Baja el eco alrededor de estaciones que no midieron lluvia en los últimos 30 min (lista de {lat, lon, mm30}).
    Junto a la estación el eco queda como máximo en `techo` dBZ y vuelve al original a `radio_km`.
    Los núcleos con rayos (≥5 en 10 min) no se tocan: la estación puede estar justo al costado de la tormenta.
    Validado la noche del 22/12/2026: ecos ≥30 dBZ sobre estaciones secas de 208 a 65 casos, aciertos de 71 a 61."""
    out = dz.copy(); n = 0
    for e in estaciones or []:
        try:
            if float(e["mm30"]) > 0: continue
            la, lo = float(e["lat"]), float(e["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        d = np.hypot((lat2d - la) * 110.6, (lon2d - lo) * 111.3 * np.cos(np.radians(la)))
        m = d < radio_km
        if not m.any() or out[m].max() <= techo: continue
        w = np.clip(d[m] / radio_km, 0, 1) ** 1.5
        nuevo = np.minimum(out[m], techo + w * np.maximum(out[m] - techo, 0))
        if rayos is not None:
            nuevo = np.where(rayos[m] >= 5, out[m], nuevo)
        out[m] = nuevo; n += 1
    out[out < MIN_DBZ] = 0.0
    return out, n


def movimiento(bt_prev, bt_act):
    """Movimiento de las tormentas (px por 10 min) entre dos barridos: mitad flujo óptico del infrarrojo, mitad del eco
    estimado. Corriendo la imagen con esto, a +20/+30 min el acierto en ≥40 dBZ pasa de 0,58/0,42 a 0,63/0,47."""
    import cv2
    def norm(b):
        return np.clip((300.0 - np.nan_to_num(b, nan=300.0)) * 2.5, 0, 255).astype(np.uint8)
    def fl(a, b):
        f = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 31, 5, 7, 1.5, 0)
        return np.stack([cv2.GaussianBlur(f[..., i], (0, 0), 12) for i in (0, 1)], -1)
    def eco(b):
        return np.clip(reflectividad(b) * 2.5, 0, 255).astype(np.uint8)
    return 0.5 * fl(norm(bt_prev), norm(bt_act)) + 0.5 * fl(eco(bt_prev), eco(bt_act))


def adveccion(dz, flujo, minutos):
    """Corre la imagen `minutos` hacia adelante con el campo de movimiento."""
    import cv2
    H, W = dz.shape
    k = minutos / 10.0
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(dz.astype(np.float32), gx - flujo[..., 0] * k, gy - flujo[..., 1] * k, cv2.INTER_LINEAR, borderValue=0)


def combinar_nucleo(cuerpo, actual, umbral=50.0, radio=4, margen=4.0):
    """Mantiene intacto el núcleo intenso del cuadro actual (posible granizo) y suaviza solo el resto.
    `cuerpo`: estimación suavizada en el tiempo; `actual`: estimación del cuadro solo. Es núcleo el píxel ≥ `umbral`
    que está a menos de `margen` dBZ del máximo local (~8 km): así el violeta queda acotado a la celda y no a todo
    el yunque cuando hay un pulso de rayos."""
    nucleo = (actual >= umbral) & (actual >= _filtro(actual, radio, np.max) - margen)
    return np.where(nucleo, np.maximum(actual, cuerpo), cuerpo).astype("float32")


# ---------------------------------------------------------------------------------------------------------
# Ajuste en vivo con el radar real. Cada vez que hay una imagen de radar (Las Lajitas, Termas, Patquía) cerca de la
# hora del satélite, se comparan las DISTRIBUCIONES de dBZ dentro del alcance del radar (no píxel a píxel, para no
# depender de pequeños corrimientos de lugar u hora) y se arma una tabla "lo que el satélite marca X, el radar lo ve
# Y". Esa tabla se aplica a toda la imagen del satélite y se guarda en los metadatos para los cuadros siguientes;
# si deja de haber radar, el ajuste pierde peso en 2 h y se vuelve al modelo base.
CENTROS_RADAR = {"RMA20": (-24.728, -64.251), "RMA11": (-27.482, -64.906), "RMA15": (-30.031, -66.876)}
_NIVELES = np.concatenate([np.linspace(0.50, 0.95, 19), np.linspace(0.955, 0.995, 9), [0.998]])


def radar_a_grilla(f, alcance_km=240.0):
    """Imagen de radar guardada (dBZ×2 en uint8, 255 = sin eco) → grilla del satélite. NaN fuera del alcance."""
    import zlib, base64, math
    lat, lon = grilla()
    a = np.frombuffer(zlib.decompress(base64.b64decode(f["datos"])), np.uint8).reshape(f["ny"] * 256, f["nx"] * 256)
    dz = a.astype("float32") / 2.0; dz[a == 255] = 0.0
    n = 2 ** f["z"] * 256
    px = (lon + 180) / 360 * n - f["x0"] * 256
    s = np.sin(np.radians(lat))
    py = (0.5 - np.log((1 + s) / (1 - s)) / (4 * math.pi)) * n - f["y0"] * 256
    H, W = dz.shape
    ok = (px >= 0) & (px < W - 1) & (py >= 0) & (py < H - 1)
    out = np.full(lat.shape, np.nan, "float32")
    ix, iy = px[ok].astype(int), py[ok].astype(int)
    out[ok] = np.fmax(np.fmax(dz[iy, ix], dz[iy, ix + 1]), np.fmax(dz[iy + 1, ix], dz[iy + 1, ix + 1]))
    c = CENTROS_RADAR.get(f["radar"])
    if c:
        d = np.hypot((lat - c[0]) * 110.6, (lon - c[1]) * 111.3 * np.cos(np.radians(c[0])))
        out[(d > alcance_km) | (d < 10)] = np.nan
    return out


def referencia_colmax(backend, t, obtener):
    """Máxima de columna (barrido de 236 km) más reciente de cada radar, a no más de 15 min antes de `t`, por las rutas
    públicas del servidor (historial + teselas). El barrido de 0,5° no sirve de referencia: los cerros lo tapan y llega
    casi vacío. Devuelve [{radar, t, grilla}] sin los puntos donde ese radar ve cerros (máscara guardada en el modelo)."""
    import io, datetime as dt
    from PIL import Image
    out, z = [], 7; n = 2 ** z
    masc = (_modelo() or {}).get("cerros", {})
    for code in ("RMA11", "RMA20", "RMA15"):
        try:
            r = obtener(f"{backend}/api/radar/{code}/historial", params={"campo": "COLMAX"}, timeout=30); r.raise_for_status()
            obs = []
            for o in r.json().get("observaciones", []):
                to = dt.datetime.fromisoformat(str(o["observation_time"]).replace("Z", "+00:00")).timestamp()
                if t - 900 <= to <= t + 480 and float(o.get("radar_coverage_m") or 0) <= 240000 and str(o.get("vol_nr", "01")) != "04":
                    obs.append((to, o))
            if not obs: continue
            to, o = max(obs, key=lambda x: x[0]); b = o["bbox"]
            fx = lambda lo: (lo + 180) / 360 * n
            fy = lambda la: (1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * n
            x0, x1, y0, y1 = int(fx(b["min_lon"])), int(fx(b["max_lon"])), int(fy(b["max_lat"])), int(fy(b["min_lat"]))
            mos = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256, 4), np.uint8)
            for ty in range(y0, y1 + 1):
                for tx in range(x0, x1 + 1):
                    q = obtener(f"{backend}/api/radar/tile/{o['id']}/{z}/{tx}/{ty}.png", timeout=30); q.raise_for_status()
                    im = np.asarray(Image.open(io.BytesIO(q.content)).convert("RGBA"))
                    if im.shape[:2] == (256, 256):
                        mos[(ty - y0) * 256:(ty - y0 + 1) * 256, (tx - x0) * 256:(tx - x0 + 1) * 256] = im
            lat_de = lambda y: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
            g = png_a_grilla(mos, {"min_lon": x0 / n * 360 - 180, "max_lon": (x1 + 1) / n * 360 - 180,
                                   "max_lat": lat_de(y0), "min_lat": lat_de(y1 + 1)}, code)
            if code in masc:
                g[np.unpackbits(masc[code])[:g.size].reshape(g.shape).astype(bool)] = np.nan
            out.append({"radar": code, "t": int(to), "grilla": g})
        except Exception as e:
            print("ajuste en vivo: sin COLMAX de", code, type(e).__name__, e)
    return out


def png_a_grilla(png, bbox, radar, alcance_km=236.0):
    """PNG de radar tal como está en radar_frames_raw (colores de la escala de dBZ, filas equiespaciadas en Mercator)
    → grilla del satélite: máximo de los píxeles de cada celda. 0 = sin eco, NaN = fuera del alcance."""
    import io
    from PIL import Image
    a = png if isinstance(png, np.ndarray) else np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))
    a = a.astype("int32")
    pal = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for _, h in PALETA_RADAR], "int32")
    val = np.array([v for v, _ in PALETA_RADAR], "float32")
    act = a[..., 3] >= 40
    dz = np.zeros(act.shape, "float32")
    if act.any():
        u, inv = np.unique(a[act][:, :3], axis=0, return_inverse=True)
        # la paleta es continua en los cuadros guardados: se proyecta cada color sobre el tramo más cercano de la escala
        p, q = pal[:-1].astype("float64"), pal[1:].astype("float64"); d = q - p
        w = np.clip(((u[:, None, :] - p) * d).sum(-1) / (d * d).sum(-1), 0, 1)
        dist = ((u[:, None, :] - (p + w[..., None] * d)) ** 2).sum(-1); j = dist.argmin(1); k = np.arange(len(u))
        v = val[j] + w[k, j] * (val[j + 1] - val[j])
        dz[act] = np.where(dist[k, j] <= 48 ** 2, v, 0)[inv.ravel()]
    H, W = dz.shape
    my = lambda la: np.arcsinh(np.tan(np.radians(la)))
    lat, lon = grilla()
    out = np.zeros(lat.shape, "float32")
    # cada píxel del radar (1 km) va a su celda de 0,02°
    lons = bbox["min_lon"] + (np.arange(W) + 0.5) / W * (bbox["max_lon"] - bbox["min_lon"])
    y0, y1 = my(bbox["max_lat"]), my(bbox["min_lat"])
    lats = np.degrees(np.arctan(np.sinh(y0 + (np.arange(H) + 0.5) / H * (y1 - y0))))
    jj, ii = np.nonzero(dz > 0)
    gj, gi = np.floor((CAJA[1] - lats[jj]) / PASO).astype(int), np.floor((lons[ii] - CAJA[2]) / PASO).astype(int)
    ok = (gj >= 0) & (gj < out.shape[0]) & (gi >= 0) & (gi < out.shape[1])
    np.maximum.at(out, (gj[ok], gi[ok]), dz[jj[ok], ii[ok]])
    c = CENTROS_RADAR[radar]
    d = np.hypot((lat - c[0]) * 110.6, (lon - c[1]) * 111.3 * np.cos(np.radians(c[0])))
    out[(d > alcance_km) | (d < 10)] = np.nan
    return out


_GRILLA_AJ = np.arange(18.0, 66.0, 1.0)


def ajuste_en_vivo(dz_sat, radares, bt13, anterior=None, edad_ant_min=0.0, minimo=300):
    """Tabla de ajuste satélite→radar (valor del radar para cada dBZ del satélite, de 18 a 65). Se acumula con la
    tabla anterior (memoria de ~1 h) para que no salte de un cuadro a otro. None si no hay muestra suficiente."""
    xs, ys = [], []
    bt = np.nan_to_num(np.asarray(bt13, "float32"), nan=330.0)
    for f in radares or []:
        try:
            g = f["grilla"] if "grilla" in f else radar_a_grilla(f)
        except Exception as e:
            print("ajuste en vivo:", f.get("radar"), e); continue
        g = np.where((_filtro(bt, 6, np.min) > 258) & (g >= 10), np.nan, g)   # eco sin nube fría cerca: cerros
        g = np.where((bt > 275) & np.isfinite(g), 0.0, g)
        m = np.isfinite(g) & ((dz_sat >= MIN_DBZ) | (g >= MIN_DBZ))
        xs.append(dz_sat[m]); ys.append(g[m])
    nuevo = None
    if xs:
        x, y = np.concatenate(xs), np.concatenate(ys)
        n = int((x >= MIN_DBZ).sum())
        if n >= minimo and (y >= MIN_DBZ).sum() >= minimo // 4:
            qx, qy = np.quantile(x, _NIVELES), np.maximum.accumulate(np.quantile(y, _NIVELES))
            keep = np.concatenate([[True], np.diff(qx) > 0.05])
            qx, qy = qx[keep], qy[keep]
            if len(qx) >= 3:
                gy = np.interp(_GRILLA_AJ, qx, qy)
                gy = np.where(_GRILLA_AJ > qx[-1], _GRILLA_AJ + (qy[-1] - qx[-1]), np.where(_GRILLA_AJ < qx[0], _GRILLA_AJ + (qy[0] - qx[0]), gy))
                nuevo = {"y": gy, "n": n, "radares": sorted({f["radar"] for f in radares})}
    if anterior and anterior.get("y") and len(anterior["y"]) == len(_GRILLA_AJ):
        na = anterior.get("n", 0) * max(0.0, 1.0 - edad_ant_min / 60.0)        # la muestra vieja pesa menos con el tiempo
        if nuevo is None:
            return None
        ya = np.array(anterior["y"], float)
        nuevo["y"] = (na * ya + nuevo["n"] * nuevo["y"]) / (na + nuevo["n"])
        nuevo["n"] = int(min(na + nuevo["n"], 20000))
        nuevo["radares"] = sorted(set(nuevo["radares"]) | set(anterior.get("radares", [])))
    if nuevo is None:
        return None
    nuevo["y"] = [round(float(v), 1) for v in np.maximum.accumulate(nuevo["y"])]
    return nuevo


def aplicar_ajuste(dz, tabla, edad_min=0.0, maximo=10.0):
    """Aplica la tabla con un peso que depende de la muestra y baja a cero en 2 h sin radar. Cambio máximo ±`maximo`
    dBZ."""
    if not tabla or len(tabla.get("y", [])) != len(_GRILLA_AJ):
        return dz, 0.0
    w = min(1.0, tabla.get("n", 0) / 3000.0) * max(0.0, 1.0 - edad_min / 120.0)
    if w <= 0:
        return dz, 0.0
    y = np.array(tabla["y"], float)
    nuevo = np.interp(dz, _GRILLA_AJ, y)
    nuevo = np.where(dz > _GRILLA_AJ[-1], dz + (y[-1] - _GRILLA_AJ[-1]), nuevo)
    corr = np.clip(nuevo - dz, -maximo, maximo)
    # las bajadas se aplican enteras hasta 36 dBZ y se apagan hacia 44: lo que más exagera el satélite es el yunque
    # y la lluvia moderada; los núcleos fuertes (posible granizo) se pueden subir pero no se bajan
    baja = np.clip((44.0 - dz) / 8.0, 0.0, 1.0)
    corr = np.where(corr < 0, corr * baja, corr) * w
    out = np.where(dz >= MIN_DBZ, dz + corr, dz).astype("float32")
    out[out < MIN_DBZ] = 0.0
    return out, round(float(w), 2)
