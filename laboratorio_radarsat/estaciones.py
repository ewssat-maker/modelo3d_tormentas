"""Corrección del radar satelital con las estaciones (datos ya guardados en la base: no se llama a WU)."""
import json, collections, numpy as np
RUTA = "/tmp/claude-tool-results/d3a0b0ad-390f-5679-bd49-817d0fc259e9/toolu_01D85NfigLhxRCF2SxgZq7Zg-c03e18a8.txt"


def cargar(ruta=RUTA):
    by = collections.defaultdict(list)
    for r in json.load(open(ruta)):
        by[r["est_id"]].append((int(r["t"]), r["acum_dia"], r["lluvia_mm"], r["lat"], r["lon"]))
    return by


def lluvia_ventana(serie, t, antes=1800, despues=300):
    """mm en la ventana (por diferencia del acumulado del día; si se reinicia, se suma lo nuevo). None si hay pocos datos."""
    v = sorted(x for x in serie if t - antes - 600 <= x[0] <= t + despues)
    if len(v) < 2 or v[-1][0] - v[0][0] < antes * 0.6:
        return None
    tot, prev = 0.0, None
    for _, ac, *_ in v:
        if ac is None: continue
        if prev is not None:
            tot += ac - prev if ac >= prev else ac
        prev = ac
    return tot


def corregir(dz, lat2d, lon2d, est, t, rayos=None, radio_km=10.0, techo=22.0):
    """Baja el eco alrededor de estaciones que no midieron nada en los últimos 30 min.
    Cerca de la estación el eco queda como máximo en `techo` dBZ; a `radio_km` vuelve al valor original.
    No toca núcleos con rayos (≥5 en 10 min): la estación puede estar justo al costado de la tormenta."""
    out = dz.copy(); usadas = []
    for eid, serie in est.items():
        mm = lluvia_ventana(serie, t)
        if mm is None or mm > 0.0: continue
        la, lo = serie[0][3], serie[0][4]
        d = np.hypot((lat2d - la) * 110.6, (lon2d - lo) * 111.3 * np.cos(np.radians(la)))
        m = d < radio_km
        if not m.any(): continue
        w = np.clip(d[m] / radio_km, 0, 1) ** 1.5
        nuevo = np.minimum(out[m], techo + w * np.maximum(out[m] - techo, 0))
        if rayos is not None:
            nuevo = np.where(rayos[m] >= 5, out[m], nuevo)
        out[m] = nuevo; usadas.append(eid)
    out[out < 18] = 0.0
    return out, usadas
