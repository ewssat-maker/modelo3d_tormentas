"""Mide cuánto varía en chico (respecto del promedio de ~10 km) un radar real y cuánto la estimación, por nivel de dBZ.
Uso como módulo: medir([(verdad, estimacion), ...]) → tabla para goes_radar.ASPECTO."""
import numpy as np
from modelo3d import goes_radar as R
NIV = np.array([18, 22, 26, 30, 34, 38], float)


def fina(d, mascara):
    v = np.where(mascara & (d >= R.MIN_DBZ), d, np.nan); m, n = R._caja(v, 2); return v - m, m, n >= 20      # solo dentro del eco


def medir(pares):
    A = {"radar": ([], []), "propio": ([], [])}
    for g, d in pares:
        for n, x in (("radar", g), ("propio", d)):
            f, m, ok = fina(x, np.isfinite(g)); ok = ok & np.isfinite(f); A[n][0].append(m[ok]); A[n][1].append(f[ok])
    out = {"nivel": NIV.tolist()}
    for n, (m, f) in A.items():
        m, f = np.concatenate(m), np.concatenate(f); out[n] = [round(float(np.std(f[abs(m - k) <= 2])), 2) for k in NIV]
    return out
