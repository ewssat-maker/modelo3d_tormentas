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
_TB = np.array([185, 195, 205, 215, 225, 235, 245], float)
_DZ = np.array([56, 52, 46, 40, 33, 26, 18], float)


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


def reflectividad(bt13, bt08=None, bt14=None, bt15=None, bt13_prev=None, rayos=None):
    """dBZ aparente (sin paralaje) a partir de los canales del mismo barrido."""
    dz = np.interp(np.nan_to_num(bt13, nan=330.0), _TB, _DZ, left=_DZ[0], right=0.0)
    dz[np.nan_to_num(bt13, nan=330.0) > 245] = 0.0
    nube = dz > 0
    # textura: más frío que el entorno de ~25 km = núcleo; más cálido = borde o yunque
    media, _ = _caja(bt13, 12)
    d = media - bt13
    dz = np.where(nube, dz + np.clip(np.nan_to_num(d) * 0.8, -6, 8), dz)
    if bt08 is not None:                                   # topes que perforan la tropopausa
        wv = bt08 - bt13
        dz = np.where(nube & (wv >= -1.0), dz + 4, dz)
    if bt14 is not None and bt15 is not None:              # cirro fino: no llueve
        sw = bt14 - bt15
        dz = np.where(nube & (sw > 2.0) & (bt13 > 215), dz - 15, dz)
    if bt13_prev is not None:                              # nube que crece (se enfría en 10 min)
        enf = bt13 - bt13_prev
        dz = np.where(nube & (enf < -6) & (bt13 < 240), dz + 4, dz)
    if rayos is not None:
        frio = np.nan_to_num(bt13, nan=330.0) < 240
        for n, piso in ((1, 35.0), (5, 42.0), (15, 48.0)):
            dz = np.where(frio & (rayos >= n), np.maximum(dz, piso), dz)
    dz = np.clip(dz, 0, 62)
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
