"""Aprendizaje continuo del Radar NOA (modelo3d/fusion.py) con los cuadros del SINARAME guardados en la base.
Uso diario (GitHub Actions, aprender.yml):  python3 -m laboratorio_radarsat.aprender CARPETA [--horas 24]
  1. arma los cuadros nuevos: satélite (NOAA) + radar que había en ese momento + el radar que llegó después = la verdad;
  2. entrena un candidato con las muestras de los días ANTERIORES (hasta 30);
  3. compara candidato y modelo actual en los cuadros nuevos, que ninguno de los dos vio;
  4. reemplaza fusion_ml.pkl solo si mejora, guardando el anterior en CARPETA/modelos/ para poder volver;
  5. suma las muestras nuevas a CARPETA/muestras/.
Las estaciones (todas las redes) corrigen la verdad en su lugar: ver con_estaciones.
La verdad usa dos fuentes, SINARAME y MapaSMN, pero MapaSMN cuenta solo en los radares donde ya demostró coincidir con lluvia (dos_fuentes.py).
Para volver atrás:  python3 -m laboratorio_radarsat.aprender CARPETA --volver [AAAAMMDDHHMM]"""
import sys, os, glob, json, pickle, shutil, datetime as dt, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from modelo3d import goes_radar as R, fusion as F
from laboratorio_radarsat.entrenar_v2 import cuantiles, QS
from laboratorio_radarsat import dos_fuentes as D2
P = dict(max_iter=150, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=1000, l2_regularization=5.0)
UMBRALES = (20, 30, 40, 45)
MIN_ECO, MIN_CUADROS, DIAS = 20000, 8, 30                 # sin tormenta suficiente no se compara ni se cambia nada


def muestrear(X, y, semilla):
    """Píxeles con peso: todos los ecos fuertes y una parte del resto."""
    ok = np.isfinite(y) & np.isfinite(X[..., 0]); hay = (X[..., 1] > 0) | (np.nan_to_num(X[..., 10]) > 0) | (X[..., 4] < 250) | (y >= 18)
    p = np.where(y >= 40, 0.5, np.where(y >= 18, 0.25, 0.06)) * hay
    m = ok & (np.random.default_rng(semilla).random(y.shape) < p)
    return X[m].astype("float16"), y[m].astype("float16"), (1 / p[m]).astype("float32")


def entrenar(X, y, w, g):
    """Dos variantes: con radar y solo satélite. La escala de dBZ sale de predicciones sobre cuadros no vistos."""
    out, gs = {}, np.unique(g)
    if len(gs) < 3: raise ValueError("hacen falta al menos 3 grupos para entrenar")
    for parte in ("con", "sin"):
        q = np.isfinite(X[:, 7]) if parte == "con" else np.ones(len(y), bool)
        A = X[q].astype("float32") if parte == "con" else X[q][:, :F.N_SAT].astype("float32")
        b, c, h = y[q].astype("float32"), w[q], g[q]; oof = np.zeros(len(b), "float32")
        for i in range(3):
            te = np.isin(h, gs[i::3])
            oof[te] = HistGradientBoostingRegressor(**P).fit(A[~te], b[~te], sample_weight=c[~te]).predict(A[te])
        out[parte] = {"reg": HistGradientBoostingRegressor(**P).fit(A, b, sample_weight=c), "q_x": cuantiles(oof, c, QS), "q_y": cuantiles(b, c, QS)}
    return out


def puntos(verdad, est):
    """Por umbral: aciertos, falsas, perdidos, área del radar, área estimada (tolerancia ~6 km)."""
    ok = np.isfinite(verdad); g, d = np.where(ok, verdad, 0), np.where(ok, est, 0); gm, dm = R._filtro(g, 3, np.max), R._filtro(d, 3, np.max)
    return np.array([[((d >= u) & (gm >= u)).sum(), ((d >= u) & (gm < u)).sum(), ((g >= u) & (dm < u)).sum(), (g >= u).sum(), (d >= u).sum()] for u in UMBRALES], float)


def csi(a): return a[:, 0] / np.maximum(a[:, 0] + a[:, 1] + a[:, 2], 1)


def conviene(act, nue, n_cuadros):
    """(bool, motivo). Mejora media ≥ 0,005 de CSI, sin empeorar más de 0,01 en ningún umbral ni inflar el área fuerte."""
    if n_cuadros < MIN_CUADROS or nue[1, 3] < MIN_ECO: return False, "sin tormenta suficiente para comparar"
    usa = nue[:, 3] >= 500; d = (csi(nue) - csi(act))[usa]; area = nue[2, 4] / max(nue[2, 3], 1)
    if d.min() < -0.01: return False, f"empeora en un umbral ({d.min():+.3f})"
    if nue[2, 3] >= 500 and not 0.5 <= area <= 1.6: return False, f"área ≥40 dBZ fuera de rango ({area:.2f})"
    return bool(d.mean() >= 0.005), f"cambio medio de CSI {d.mean():+.3f}"


# ---------- datos ----------
def referencia(backend, t):
    """Cuadros del SINARAME guardados en la base cerca de `t` (ruta pública del servidor). `fuente=sinarame` lee la tabla
    propia del SINARAME (máxima de columna): las otras fuentes de radar son del barrido bajo, otro producto."""
    import requests
    r = requests.get(f"{backend}/api/goes/radar/referencia", params={"t": int(t), "fuente": "sinarame"}, timeout=40); r.raise_for_status()
    return [{"radar": f["radar"], "t": int(f["t"]), "grilla": R.radar_a_grilla(f, 236.0)} for f in r.json().get("radares", [])]


def referencia_mapasmn(backend, t):
    """COLMAX de MapaSMN guardado en Neon. Si el servidor no lo entrega, se aprende solo con el SINARAME."""
    import requests, base64
    try:
        r = requests.get(f"{backend}/api/goes/radar/referencia", params={"t": int(t), "fuente": "mapasmn"}, timeout=40); r.raise_for_status()
        return [{"radar": f["radar"], "t": int(f["t"]), "grilla": R.png_a_grilla(base64.b64decode(f["png"]), f["bbox"], f["radar"])}
                for f in r.json().get("radares", []) if "png" in f]
    except Exception as e:
        print("sin MapaSMN:", type(e).__name__, e); return []


def con_estaciones(y, est, rayos, radio_km=3.0):
    """Corrige la verdad del radar con la lluvia de 30 min de los pluviómetros, solo alrededor de cada uno. Devuelve (y, cuentas).
      · midió 0, sin rayos encima y el radar ve ≥ 30 dBZ → dudoso: ese lugar no se usa para aprender ni para evaluar;
      · llovió ≥ 3 mm y el radar no ve nada a 6 km → se le escapó: vale el pluviómetro;
      · donde el radar no llega → vale el pluviómetro (0, o los dBZ de su intensidad si llovió ≥ 1 mm)."""
    y = y.copy(); n = {"dudosos": 0, "radar_no_vio": 0, "sin_radar": 0}
    for e in est or []:
        try: la, lo, mm = float(e["lat"]), float(e["lon"]), float(e["mm30"])
        except (KeyError, TypeError, ValueError): continue
        d = np.hypot((F.LAT - la) * 110.6, (F.LON - lo) * 111.3 * np.cos(np.radians(la))); m = d < radio_km
        if not m.any(): continue
        con = np.isfinite(y[m]); dbz = float(min(50.0, 10 * np.log10(300 * (2 * mm) ** 1.4))) if mm > 0 else 0.0
        if not con.any():
            if mm == 0 or mm >= 1: y[m] = dbz; n["sin_radar"] += 1
        elif mm == 0:
            if np.nanmax(y[m]) >= 30 and (rayos is None or np.nanmax(rayos[d < 10]) < 5): y[m] = np.nan; n["dudosos"] += 1
        elif mm >= 3:
            c = y[d < 6]; c = c[np.isfinite(c)]
            if c.size and c.max() < 18: y[m] = dbz; n["radar_no_vio"] += 1
    return y, n


CUENTA = {}                                               # cuántas veces intervino una estación en la corrida (solo totales)


def armar(k, backend, cal=None, pares=None):
    """Un cuadro del satélite → (X con el radar atrasado como en vivo, verdad). None si falta algo.
    `cal`: qué radares de MapaSMN están validados. `pares`: lista donde se dejan las dos fuentes de la misma hora para compararlas."""
    from laboratorio_radarsat.entrenar_v2 import sat, altura
    to = k + 380; ver = [f for f in referencia(backend, to) if abs(f["t"] - to) <= 400]; mapa = [f for f in referencia_mapasmn(backend, to) if abs(f["t"] - to) <= 400]
    if not ver and not any((cal or {}).get(f["radar"], {}).get("usa") for f in mapa): return None
    s = sat(k); h = altura(s); cer = (R._modelo() or {}).get("cerros")
    d = R.reflectividad_entrenada(s["bt13"], s["c08"], s["c14"], s["c15"], s["rayos"], s["km"], s["bt13_prev"], s["rayos_prev"])
    if d is None: return None
    dz = R.corregir_paralaje(d, F.LAT, F.LON, h); fl = R.movimiento(s["bt13_prev"], s["bt13"])
    atraso = np.random.default_rng(k).uniform(12, 35) * 60; rs = {}
    for f in referencia(backend, to - atraso - 480):       # solo lo que ya había llegado a esa hora
        if f["t"] <= to - atraso: rs[f["radar"]] = f
    y = np.full(dz.shape, np.nan, "float32")
    sin, smn = ({f["radar"]: (f["t"], F.sin_cerros(f["grilla"], f["radar"], s["bt13"], cer)) for f in L} for L in (ver, mapa))
    for q in sorted(set(sin) | set(smn)):
        a, b = sin.get(q), smn.get(q)
        if a and b and abs(a[0] - b[0]) > 120: b = None       # dos horas distintas no se promedian
        if a and b and pares is not None: pares.append((q, a[1], b[1]))
        v = D2.combinar(a and a[1], b and b[1], (cal or {}).get(q))
        if v is not None: y = np.fmax(y, v)
    try:
        y, n = con_estaciones(y, R.estaciones_30min(backend, to + 600, os.environ.get("MODELO3D_TOKEN", "")), s["rayos"])
        for q, v in n.items(): CUENTA[q] = CUENTA.get(q, 0) + v
    except Exception as e: print("sin estaciones:", type(e).__name__)           # nunca frena el aprendizaje
    return F.rasgos(dz, s["bt13"], s["bt13_prev"], s["rayos"], h, fl, list(rs.values()), to, cer), y


def cargar_muestras(carpeta):
    L = sorted(glob.glob(carpeta + "/muestras/*.npz"))[-DIAS:]; D = [np.load(p) for p in L]
    return tuple(np.concatenate([d[n] for d in D]) for n in ("X", "y", "w", "g")) if D else None


def guardar(m, ruta):
    with open(ruta + ".tmp", "wb") as f: pickle.dump(m, f, protocol=4)
    os.replace(ruta + ".tmp", ruta)


def reemplazar(m, carpeta):
    os.makedirs(carpeta + "/modelos", exist_ok=True)
    if os.path.exists(F.ARCHIVO): shutil.copy(F.ARCHIVO, f"{carpeta}/modelos/{F.modelo().get('id', '000000000000')}.pkl")
    guardar(m, F.ARCHIVO)
    for p in sorted(glob.glob(carpeta + "/modelos/*.pkl"))[:-10]: os.remove(p)       # quedan los últimos 10


def volver(carpeta, cual=None):
    L = sorted(glob.glob(carpeta + "/modelos/*.pkl")); L = [p for p in L if cual in os.path.basename(p)] if cual else L
    if not L: raise SystemExit("no hay un modelo guardado para volver")
    shutil.copy(L[-1], F.ARCHIVO); print("se volvió a", L[-1])


def dia(carpeta, horas, backend, cuadros=None):
    ahora = dt.datetime.now(dt.timezone.utc); cal, pares = D2.leer(carpeta), []      # la validación de los días anteriores
    if cuadros is None:
        from laboratorio_radarsat.extraer import uno
        t = (ahora - dt.timedelta(hours=1)).replace(minute=0, second=20, microsecond=0); cuadros = []
        for i in range(horas * 2):                          # un cuadro cada 30 min
            ts = t - dt.timedelta(minutes=30 * i)
            try:
                if not (referencia(backend, ts.timestamp() + 380) or (any(c.get("usa") for c in cal.values()) and referencia_mapasmn(backend, ts.timestamp() + 380))): continue     # sin radar guardado (sin tormenta): no se baja el satélite
                if uno(ts)[1] not in ("ok", "ya"): continue
                c = armar(int(ts.timestamp()), backend, cal, pares)
                if c: cuadros.append((int(ts.timestamp()),) + c)
            except Exception as e: print("cuadro salteado", ts, type(e).__name__, e)
    inf = {"id": f"{ahora:%Y%m%d%H%M}", "cuadros": len(cuadros), "estaciones": dict(CUENTA), "cambia": False, "motivo": "sin cuadros nuevos"}
    if cuadros:
        M = cargar_muestras(carpeta); act = F.modelo(); inf["motivo"] = "primeras muestras, todavía no hay con qué entrenar"
        if M is not None and act:
            try:
                nue = entrenar(*M); nue.update(id=inf["id"], muestras=len(M[1]))
                T = {n: sum(puntos(y, F.predecir(m, X)) for _, X, y in cuadros) for n, m in (("actual", act), ("nuevo", nue))}
                inf["cambia"], inf["motivo"] = conviene(T["actual"], T["nuevo"], len(cuadros))
                inf["csi"] = {n: [round(float(v), 3) for v in csi(a)] for n, a in T.items()}
                if inf["cambia"]: reemplazar(nue, carpeta)
            except ValueError as e: inf["motivo"] = str(e)
        Z = [muestrear(X, y, k) for k, X, y in cuadros]; os.makedirs(carpeta + "/muestras", exist_ok=True)
        # el grupo es un bloque de 6 h: cuadros seguidos no se reparten entre entrenamiento y prueba
        np.savez_compressed(f"{carpeta}/muestras/{ahora:%Y%m%d%H%M}.npz", X=np.concatenate([z[0] for z in Z]), y=np.concatenate([z[1] for z in Z]),
                            w=np.concatenate([z[2] for z in Z]), g=np.concatenate([np.full(len(z[1]), k // 21600) for z, (k, _, _) in zip(Z, cuadros)]))
    try: inf["mapasmn"] = {q: {n: c.get(n) for n in ("usa", "motivo", "con_lluvia", "csi", "area")} for q, c in D2.guardar_dia(carpeta, inf["id"], pares).items()}
    except Exception as e: print("comparación de fuentes salteada:", type(e).__name__, e)      # nunca frena el aprendizaje
    with open(carpeta + "/historial.jsonl", "a") as f: f.write(json.dumps(inf) + "\n")
    print(json.dumps(inf)); return inf


if __name__ == "__main__":
    c = sys.argv[1]; os.makedirs(c, exist_ok=True)
    if "--volver" in sys.argv:
        i = sys.argv.index("--volver"); volver(c, sys.argv[i + 1] if len(sys.argv) > i + 1 else None)
    else:
        dia(c, int(sys.argv[sys.argv.index("--horas") + 1]) if "--horas" in sys.argv else 24, os.environ["BACKEND_URL"].rstrip("/"))
