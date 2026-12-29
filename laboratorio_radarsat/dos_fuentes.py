"""Verdad de radar con dos fuentes: SINARAME (visor de Recursos Hídricos) y MapaSMN. Las dos salen de los MISMOS radares: la
segunda no es una medición independiente, sirve para tapar huecos y para descartar puntos dudosos.

MapaSMN no entra porque sí. Por cada radar tiene que demostrar, CON LLUVIA, que dice lo mismo que el SINARAME (que ya se comparó con la
máxima de columna de WebMet: correlación 0,76 sin ecos fijos, RMA20, 28/12/2026). Hasta entonces la verdad es solo el SINARAME.
Los pares se juntan todos los días en CARPETA/pares/ y el resultado queda en CARPETA/fuentes.json."""
import os, glob, json, numpy as np
from modelo3d import goes_radar as R, fusion as F
MIN_PARES, MIN_CELDAS, DIAS = 8, 150, 30   # par con lluvia: ≥150 celdas (~4 km² c/u) de 20 dBZ o más en las dos
MIN_CSI = {20: 0.70, 30: 0.50}                            # coincidencia mínima de las zonas de lluvia, con ~6 km de tolerancia
AREA = (0.5, 2.0)                                         # área ≥30 dBZ MapaSMN (ya calibrada) / SINARAME
MAX_DIF = 10.0                                            # dBZ: si difieren más que esto (con ~2 km de tolerancia) el punto no se usa
Q = np.linspace(0, 1, 101)


def fijos(grillas, minimo=10):
    """Ecos que están en más de la mitad de los cuadros del día: relieve, no lluvia."""
    if len(grillas) < minimo: return None
    return (np.stack([np.nan_to_num(g) for g in grillas]) >= 15).mean(0) > 0.5


def par(sin, mapa, fijo=None):
    """Ya limpias: (sinarame, mapasmn) de las celdas con eco en alguna, y [aciertos, solo MapaSMN, solo SINARAME] por umbral."""
    val = np.isfinite(sin) & np.isfinite(mapa)
    if fijo is not None: val &= ~fijo
    s, m = np.where(val, sin, 0), np.where(val, mapa, 0); sx, mx = R._filtro(s, 3, np.max), R._filtro(m, 3, np.max); ok = val & ((s >= 15) | (m >= 15))
    n = [[((m >= u) & (sx >= u)).sum(), ((m >= u) & (sx < u)).sum(), ((s >= u) & (mx < u)).sum()] for u in MIN_CSI]
    return s[ok].astype("float16"), m[ok].astype("float16"), np.array(n, float)


def calibrar(pares):
    """pares: lista de `par` de un radar → {usa, motivo, csi, area, q_m, q_s}."""
    con = [p for p in pares if ((p[0] >= 20) & (p[1] >= 20)).sum() >= MIN_CELDAS]
    out = {"usa": False, "pares": len(pares), "con_lluvia": len(con)}
    if len(con) < MIN_PARES: return dict(out, motivo=f"faltan comparaciones con lluvia ({len(con)} de {MIN_PARES})")
    s, m = (np.concatenate([p[i] for p in con]).astype("float32") for i in (0, 1)); am = (s >= 15) & (m >= 15)
    if am.sum() < 50: return dict(out, motivo="las dos fuentes casi no coinciden")
    q_m, q_s = np.quantile(m[am], Q), np.quantile(s[am], Q); c = np.where(m >= 15, np.interp(m, q_m, q_s), 0)
    n = sum(p[2] for p in con); csi = n[:, 0] / np.maximum(n.sum(1), 1)
    out.update(csi=csi.round(3).tolist(), sesgo=round(float((m - s)[am].mean()), 2),
               area=round(float((c >= 30).sum() / max((s >= 30).sum(), 1)), 2), q_m=q_m.round(2).tolist(), q_s=q_s.round(2).tolist())
    if any(c < u for c, u in zip(csi, MIN_CSI.values())): return dict(out, motivo="no coinciden bastante")
    if not AREA[0] <= out["area"] <= AREA[1]: return dict(out, motivo=f"área de lluvia fuerte distinta ({out['area']:.2f})")
    return dict(out, usa=True, motivo="validada")


def combinar(sin, mapa, cal):
    """Verdad de un radar. `sin` o `mapa` pueden ser None. MapaSMN solo cuenta si `cal` la dio por buena."""
    if mapa is None or not (cal or {}).get("usa"): return sin
    m = np.where(mapa >= 15, np.interp(np.nan_to_num(mapa), cal["q_m"], cal["q_s"]), mapa).astype("float32")
    if sin is None: return m
    ok = np.isfinite(sin) & np.isfinite(m); a, b = np.where(ok, sin, 0), np.where(ok, m, 0)
    # ¿hay en ~2 km un valor parecido en la otra fuente? Si no, no se sabe cuál es la verdad: NaN
    cerca = lambda x, y: (x <= R._filtro(y, 1, np.max) + MAX_DIF) & (x >= R._filtro(y, 1, np.min) - MAX_DIF)
    out = np.where(ok, np.where(cerca(a, b) & cerca(b, a), 0.5 * (a + b), np.nan), np.where(np.isfinite(sin), sin, m))
    out = np.where(ok & (np.minimum(a, b) < 15) & (np.maximum(a, b) >= 15), sin, out)     # borde del eco: manda el SINARAME
    return out.astype("float32")


def guardar_dia(carpeta, nombre, crudos):
    """crudos: [(radar, grilla sinarame, grilla mapasmn)] sin cerros. Suma los pares del día y recalcula fuentes.json."""
    os.makedirs(carpeta + "/pares", exist_ok=True); d = {}
    for r in F.RADARES:
        L = [(s, m) for q, s, m in crudos if q == r]
        if not L: continue
        fs, fm = fijos([s for s, _ in L]), fijos([m for _, m in L]); fj = None if fs is None else fs | fm
        P = [par(s, m, fj) for s, m in L]
        d.update({f"{r}_s": np.concatenate([p[0] for p in P]), f"{r}_m": np.concatenate([p[1] for p in P]), f"{r}_n": np.array([len(p[0]) for p in P]), f"{r}_c": np.stack([p[2] for p in P])})
    if d: np.savez_compressed(f"{carpeta}/pares/{nombre}.npz", **d)
    for viejo in sorted(glob.glob(carpeta + "/pares/*.npz"))[:-DIAS]: os.remove(viejo)
    return recalcular(carpeta)


def recalcular(carpeta):
    P = {r: [] for r in F.RADARES}
    for a in sorted(glob.glob(carpeta + "/pares/*.npz"))[-DIAS:]:
        with np.load(a) as d:
            for r in F.RADARES:
                if f"{r}_n" in d.files:
                    c = np.cumsum(d[f"{r}_n"])[:-1]; P[r] += list(zip(np.split(d[f"{r}_s"], c), np.split(d[f"{r}_m"], c), d[f"{r}_c"]))
    cal = {r: calibrar(v) for r, v in P.items()}
    with open(carpeta + "/fuentes.json", "w") as f: json.dump(cal, f)
    return cal


def leer(carpeta):
    try:
        with open(carpeta + "/fuentes.json") as f: return json.load(f)
    except (OSError, ValueError): return {}
