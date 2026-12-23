import sys, numpy as np, datetime as dt
sys.path.insert(0, '.')
from laboratorio_radarsat.comparar import *
REP = [("Chulcas (SPC)", -26.20, -65.55, "2026-12-22T23:58"), ("Raco", -26.65, -65.43, "2026-12-23T00:57"),
       ("San Javier", -26.78, -65.36, "2026-12-23T00:23"), ("Acheral", -27.12, -65.47, "2026-12-23T01:04"),
       ("Tafí del Valle", -26.85, -65.71, "2026-12-23T01:25"), ("Tafí del Valle", -26.85, -65.71, "2026-12-23T02:07"),
       ("San Pedro de Colalao", -26.236, -65.494, "2026-12-23T02:16"),
       # 23/12/2026 (corte de luz esa tarde: varias estaciones fuera de servicio)
       ("Concepción - Barrio Clínica", -27.345, -65.59, "2026-12-23T22:35")]
ts = tiempos_sat()


def campos(k):
    s = sat(k); sp = sat(k - 600) if k - 600 in ts else None
    h = R.altura_km(s["bt13"], np.where(np.isfinite(s["km"]), s["km"] * 1000, np.nan))
    viejo = R.corregir_paralaje(R.reflectividad(s["bt13"], s["c08"], s["c14"], s["c15"], None if sp is None else sp["bt13"], s["rayos"]), LAT, LON, h)
    nuevo = R.corregir_paralaje(R.reflectividad_entrenada(s["bt13"], s["c08"], s["c14"], s["c15"], s["rayos"], s["km"]), LAT, LON, h)
    return viejo, nuevo, s


if __name__ == "__main__":
    for n, la, lo, t in REP:
        t0 = int(dt.datetime.fromisoformat(t).replace(tzinfo=dt.timezone.utc).timestamp())
        cerca = np.hypot((LAT - la) * 110.6, (LON - lo) * 100.0) <= 10
        mv = mn = 0; ry = 0
        for k in ts:
            if -2400 <= k - t0 <= 600:
                v, nw, s = campos(k)
                mv, mn = max(mv, v[cerca].max()), max(mn, nw[cerca].max()); ry = max(ry, s["rayos"][cerca].max())
        print(f"{n:22s} {t[11:]}Z  actual {mv:4.1f}  entrenado {mn:4.1f}  rayos(10min,8km) {int(ry)}")
