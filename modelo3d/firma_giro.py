"""Firma satelital de POSIBLE giro (prueba, no se usa en el servicio).
Señal: tope que sobresale del yunque (°C más frío que la nube de alrededor) en UNA imagen, con cizalladura que permita rotar.
El satélite no ve el giro: ve una corriente ascendente fuerte en un ambiente favorable. Nunca publicar como 'está girando'."""
import numpy as np
SALTO, SHEAR, CAPE, YUNQUE = 14.0, 15.0, 500.0, 235.0


def topes(bt, lat, lon, frio=YUNQUE):
    """Mínimos locales de temperatura del tope: [{lat, lon, tmin, salto}]. `bt` en K, sin corregir paralaje."""
    from scipy.ndimage import minimum_filter, gaussian_filter
    b = np.nan_to_num(np.asarray(bt, "float32"), nan=330.0); s = gaussian_filter(b, 0.5)
    out = []
    for j, i in zip(*np.nonzero((minimum_filter(s, 11) == s) & (s < frio))):
        q = (slice(max(j - 20, 0), j + 21), slice(max(i - 20, 0), i + 21)); la, lo = float(lat[j, i]), float(lon[j, i])
        r = np.hypot((lat[q] - la) * 110.6, (lon[q] - lo) * 111.3 * np.cos(np.radians(la)))
        t = float(b[q][r < 8].min()); an = (r > 12) & (r < 40) & (b[q] < frio)
        out.append({"lat": la, "lon": lo, "tmin": t, "salto": float(np.median(b[q][an]) - t) if an.sum() > 30 else 0.0})
    return out


def posible_giro(tope, shear06=None, cape=None):
    """True/False; None si sobresale pero no se conoce el ambiente."""
    if tope["salto"] < SALTO: return False
    if shear06 is None or cape is None: return None
    return bool(shear06 >= SHEAR and cape >= CAPE)
