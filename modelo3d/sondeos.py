"""Sondeos calculados del NOA a las 9 y a las 21 h: superficie medida, GFS de la NOAA en altura y aviones donde los hubo.
Lee los insumos del servidor y le devuelve el resultado; solo lo ve el administrador. Uso: python -m modelo3d.sondeos

No es un globo sonda. La humedad en altura es siempre del GFS. Los aviones (adsb.lol, ODbL) corrigen viento y temperatura a menos de 150 km y
hasta 6 h antes; a cada avión se le descuenta su corrimiento habitual de rumbo y de temperatura, que se sigue aprendiendo en cada corrida.
Prueba de 42 días: contra otros aviones, el error del GFS baja 3 a 7 % en viento y 1 a 4 % en temperatura."""
import datetime as dt, json, math, os, re, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, requests
from . import termo as TM

BASE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
UTC = dt.timezone.utc
LA = np.arange(-21.25, -30.26, -0.25); LO = np.arange(-69.75, -61.24, 0.25)
P = [1000, 975, 950, 925, 900, 850, 800, 750, 700, 650, 600, 550, 500, 450, 400, 350, 300, 250, 200, 150, 100]
PA = [p for p in P if 150 <= p <= 850]
KT = 0.514444
SITIOS = [("Salta", "SASA", -24.856, -65.486, 1246), ("Jujuy", "SASJ", -24.393, -65.098, 921), ("Tucumán", "SANT", -26.841, -65.105, 456),
          ("Termas de Río Hondo", "SANR", -27.497, -64.936, 280), ("Santiago del Estero", "SANE", -27.766, -64.31, 200),
          ("Catamarca", "SANC", -28.596, -65.752, 464), ("Las Lajitas", "", -24.72, -64.19, 470), ("Orán", "", -23.153, -64.329, 357)]
COMPLETO = {**{(v, f"{p} mb"): (v, p) for v in ("TMP", "RH", "HGT", "UGRD", "VGRD") for p in P},
            ("PRES", "surface"): "ps", ("HGT", "surface"): "zs", ("TMP", "2 m above ground"): "t2", ("DPT", "2 m above ground"): "d2",
            ("UGRD", "10 m above ground"): "u10", ("VGRD", "10 m above ground"): "v10", ("TMP", "100 m above ground"): "t100"}
AIRE = {(v, f"{p} mb"): (v, p) for v in ("TMP", "UGRD", "VGRD") for p in PA}


# ------------------------------------------------------------------ GFS
def url_gfs(corrida, plazo):
    return f"{BASE}/gfs.{corrida:%Y%m%d}/{corrida:%H}/atmos/gfs.t{corrida:%H}z.pgrb2.0p25.f{plazo:03d}"

def bajar(corrida, plazo, campos):
    """Campos recortados al NOA; baja solo los bytes de cada variable."""
    import eccodes as ec
    u = url_gfs(corrida, plazo); r = requests.get(u + ".idx", timeout=60); r.raise_for_status()
    f = [x.split(":") for x in r.text.strip().split("\n")]; trab = []
    for i, x in enumerate(f):
        k = campos.get((x[3], x[4]))
        if k and "ave" not in x[5] and k not in [t[0] for t in trab]:
            trab.append((k, x[1], int(f[i + 1][1]) - 1 if i + 1 < len(f) else ""))
    def uno(t):
        for n in range(4):
            try:
                g = requests.get(u, headers={"Range": f"bytes={t[1]}-{t[2]}"}, timeout=90)
                if g.status_code == 206: return t[0], g.content
            except requests.RequestException:
                if n == 3: raise
        raise RuntimeError(f"GFS: no bajó {t[0]}")
    i0, j0 = round((90 - LA[0]) * 4), round((360 + LO[0]) * 4); out = {}
    with ThreadPoolExecutor(6) as ex:
        for k, b in ex.map(uno, trab):
            h = ec.codes_new_from_message(b); v = ec.codes_get_values(h).reshape(721, 1440); ec.codes_release(h)
            out[k] = v[i0:i0 + len(LA), j0:j0 + len(LO)].astype(float)
    falta = set(campos.values()) - set(out)
    if falta: raise RuntimeError(f"GFS: faltan {len(falta)} campos en {u}")
    return out

def en(a, la, lo):
    y, x = (LA[0] - la) * 4, (lo - LO[0]) * 4; i, j = min(int(y), len(LA) - 2), min(int(x), len(LO) - 2); f, g = y - i, x - j
    return float(a[i, j] * (1 - f) * (1 - g) + a[i + 1, j] * f * (1 - g) + a[i, j + 1] * (1 - f) * g + a[i + 1, j + 1] * f * g)

def corrida_para(valido):
    """Última corrida que da `valido` con 6 h de plazo; si no está publicada, la anterior."""
    for atras in (6, 12, 18):
        c = valido - dt.timedelta(hours=atras)
        if requests.head(url_gfs(c, atras + 12) + ".idx", timeout=30).ok: return c, atras
    raise RuntimeError("GFS: no hay corridas disponibles")


# ------------------------------------------------------------------ aviones
def presion_de(alt_m): return 1013.25 * (1 - 2.25577e-5 * alt_m) ** 5.25588

def diferencias(lect, campos, aire, valido):
    """Avión menos GFS en cada lectura. aire: {hora epoch: campos del GFS}, cada 3 h."""
    out, horas = [], sorted(aire)
    for f in lect:
        a = dict(zip(campos, f)); la, lo = a["lat"], a["lon"]; m = a["alt_ft"] * 0.3048; p = presion_de(m)
        if not (LA[-1] < la < LA[0] and LO[0] < lo < LO[-1]) or not PA[-1] < p < PA[0] or abs(a["roll"] or 0) > 5: continue
        t = min(max(a["ts"], horas[0]), horas[-1]); h0 = max(h for h in horas if h <= t); h1 = min((h for h in horas if h > h0), default=h0)
        w = (t - h0) / (h1 - h0) if h1 > h0 else 0.0
        def g(v):
            s = [np.interp(-math.log(p), [-math.log(q) for q in PA], [en(aire[h][(v, q)], la, lo) for q in PA]) for h in (h0, h1)]
            return s[0] * (1 - w) + s[1] * w
        r = {"hex": a["hex"], "ts": a["ts"], "lat": la, "lon": lo, "m": m, "dT": None, "du": None, "dv": None, "ang": None, "tas": a["tas"], "rumbo": a["rumbo"]}
        if a["oat"] is not None: r["dT"] = a["oat"] - (g("TMP") - 273.15)
        if None not in (a["ws"], a["wd"], a["tas"], a["rumbo"]) and a["tas"] > 100:
            d = math.radians(a["wd"]); r["du"] = -a["ws"] * KT * math.sin(d) - g("UGRD"); r["dv"] = -a["ws"] * KT * math.cos(d) - g("VGRD")
            h = math.radians(a["rumbo"]); r["ang"] = math.degrees((r["du"] * math.cos(h) - r["dv"] * math.sin(h)) / (a["tas"] * KT))
        out.append(r)
    return out

def calibrar(dif, cal):
    """Descuenta a cada avión su corrimiento habitual (con lo aprendido ANTES de hoy)."""
    ca, ct = cal["comun"]
    for r in dif:
        a, t, n = cal["aviones"].get(r["hex"], (0.0, 0.0, 0))
        if r["du"] is not None:
            e = math.radians((a * n + ca) / (n + 1)) * r["tas"] * KT; h = math.radians(r["rumbo"])
            r["du"] -= e * math.cos(h); r["dv"] += e * math.sin(h)
        if r["dT"] is not None: r["dT"] -= (t * n + 2 * ct) / (n + 2)

def aprender(dif, cal):
    """Suma el vuelo de hoy al corrimiento de cada avión (solo en crucero, con 3 lecturas o más). Se llama antes de calibrar()."""
    por = {}
    for r in dif:
        if r["m"] > 7000 and r["ang"] is not None and r["dT"] is not None: por.setdefault(r["hex"], []).append((r["ang"], r["dT"]))
    nuevo = {"comun": cal["comun"], "aviones": dict(cal["aviones"])}
    for h, v in por.items():
        if len(v) < 3: continue
        ang, t = np.median(np.array(v), 0)
        if abs(ang) > 8 or abs(t) > 8: continue
        a0, t0, n = nuevo["aviones"].get(h, (0.0, 0.0, 0)); k = min(n, 30)
        nuevo["aviones"][h] = [round((a0 * k + ang) / (k + 1), 2), round((t0 * k + t) / (k + 1), 2), n + 1]
    return nuevo

def correccion(dif, la, lo, z, valido):
    """(dT, du, dv, aviones) para un punto y altura, o None si no hay aviones cerca."""
    s = {"dT": [0.0, 3.0], "du": [0.0, 1.0], "dv": [0.0, 1.0]}; total, hx = 0.0, set()
    for r in dif:
        d = math.hypot((r["lat"] - la) * 110.6, (r["lon"] - lo) * 99)
        if d >= 150 or r["ts"] > valido + 900: continue
        w = math.exp(-d / 75 - max(0, valido - r["ts"]) / 10800 - ((r["m"] - z) / 1000) ** 2)
        if w < 0.05: continue
        w /= r["peso"]; total += w; hx.add(r["hex"])
        for k in s:
            if r[k] is not None: s[k][0] += w * max(-15, min(15, r[k])); s[k][1] += w
    if not hx: return None
    return tuple(s[k][0] / s[k][1] for k in ("dT", "du", "dv")) + (hx,)

def pesos(dif):
    """Un avión con muchas lecturas en la misma capa de 500 m cuenta como una."""
    n = {}
    for r in dif: n[(r["hex"], int(r["m"] // 500))] = n.get((r["hex"], int(r["m"] // 500)), 0) + 1
    for r in dif: r["peso"] = n[(r["hex"], int(r["m"] // 500))]


# ------------------------------------------------------------------ superficie
def leer_metar(txt, icao, valido):
    """METAR de ese aeropuerto a menos de 40 min de la hora del sondeo."""
    mejor = None
    for l in (txt or "").split("\n"):
        m = re.match(r"(?:METAR |SPECI )?(?:COR )?" + icao + r" (\d{2})(\d{2})(\d{2})Z ", l.strip())
        if not m: continue
        t = valido.replace(hour=int(m[2]), minute=int(m[3]))
        t = min((t + dt.timedelta(days=k) for k in (-1, 0, 1)), key=lambda x: abs(x - valido))
        if t.day != int(m[1]) or abs((t - valido).total_seconds()) > 2400: continue
        te = re.search(r" (M?\d{2}) ?/ ?(M?\d{2}) ", l + " "); q = re.search(r" Q(\d{4})", l); v = re.search(r" (\d{3}|VRB)(\d{2,3})(?:G\d+)?KT", l)
        if not te or not q: continue
        n = lambda s: -float(s[1:]) if s[0] == "M" else float(s)
        u = w = None
        if v: r = math.radians(0 if v[1] == "VRB" else float(v[1])); u, w = -float(v[2]) * KT * math.sin(r), -float(v[2]) * KT * math.cos(r)
        c = (abs((t - valido).total_seconds()), dict(t=n(te[1]), td=n(te[2]), q=float(q[1]), u=u, v=w))
        if mejor is None or c[0] < mejor[0]: mejor = c
    return mejor and mejor[1]

def superficie(s, ins, valido):
    m = leer_metar(ins.get("metar"), s[1], valido) if s[1] else None
    if m: return m["t"], m["td"], m["u"], m["v"], m["q"], "medida en el aeropuerto"
    L = []
    for la, lo, alt, t, h in ins.get("estaciones") or []:
        if math.hypot((la - s[2]) * 110.6, (lo - s[3]) * 99) <= 30 and abs(alt - s[4]) < 150:
            L.append((t + 0.0065 * (alt - s[4]), float(TM.td_from_rh(t, h))))
    if not L: return None
    a = np.median(np.array(L), 0); n = len(L)
    return float(a[0]), float(a[1]), None, None, None, f"mediana de {n} estaciones cercanas" if n > 1 else "una estación cercana"


# ------------------------------------------------------------------ sondeo
def sondeo(s, g, sup=None, dif=None, valido=None):
    b = lambda k: en(g[k], s[2], s[3]); z0 = s[4]; zs, ps, t2, d2 = b("zs"), b("ps") / 100, b("t2") - 273.15, b("d2") - 273.15
    p0 = ps * math.exp(-(z0 - zs) * 9.80665 / (287.04 * (t2 + 273.15 + 0.00325 * (zs - z0)))); tm = t2 + 0.0065 * (zs - z0)
    if sup and sup[4]: p0 = sup[4] * (1 - 0.0065 * z0 / 288.15) ** 5.2559
    T0, D0 = (sup[0], min(sup[1], sup[0])) if sup else (tm, min(d2, tm)); viento = sup and sup[2] is not None
    f = [(p0, z0, T0, D0, sup[2] if viento else b("u10"), sup[3] if viento else b("v10"), "sup" if sup else "gfs")]; hx = set()
    for p in P:
        z = b(("HGT", p))
        if p > p0 - 12 or z < z0 + 80: continue
        t = b(("TMP", p)) - 273.15; td = float(TM.td_from_rh(t, max(b(("RH", p)), 1))); u, v, sr = b(("UGRD", p)), b(("VGRD", p)), "gfs"
        c = correccion(dif, s[2], s[3], z, valido) if dif else None
        if c: t += c[0]; u += c[1]; v += c[2]; hx |= c[3]; sr = "avion"
        f.append((p, z, t, min(td, t), u, v, sr))
    A = [np.array([x[i] for x in f], float) for i in range(6)]; r = TM.analizar(*A)
    k = np.linspace(p0, p0 - 50, 11); T = np.interp(-k, -A[0], A[2]); Q = np.interp(-k, -A[0], A[3])       # aire mezclado de los primeros 50 hPa
    th = float(((T + 273.15) * (p0 / k) ** 0.2857).mean() - 273.15); w = float((0.622 * TM.es(Q) / (k - TM.es(Q))).mean()); l = math.log(w * p0 / (0.622 + w) / 6.112)
    dd = min(243.5 * l / (17.67 - l), th); T2, D2 = A[2].copy(), A[3].copy(); T2[0], D2[0] = th, dd
    ml = TM._una_parcela(A[0], A[1], T2, D2); par, _ = TM.parcela(A[0], p0, th, dd)
    e = TM.es(A[3]); mr = 0.622 * e / (A[0] - e); pw = float(np.sum((mr[1:] + mr[:-1]) / 2 * (A[0][:-1] - A[0][1:]) * 100) / 9.80665)
    R = lambda a, n=0: [round(float(x), n) if n else round(float(x)) for x in a]
    return dict(n=s[0], z0=z0, o=sup[5] if sup else "del modelo", p=R(A[0]), z=R(A[1]), t=R(A[2], 1), d=R(A[3], 1), u=R(A[4] * 3.6), v=R(A[5] * 3.6),
                s=[x[6] for x in f], par=R(par, 1), cape=round(ml["cape"]), cmax=round(r["cape"]), cin=None if ml["cin"] is None else round(ml["cin"]),
                base=round(ml["zL"] - z0), i0=r["iso0_m"], i20=r["iso_m20_m"], pw=round(pw, 1), sh=round(r["shear06_ms"] * 3.6),
                inv=round(b("t100") - 273.15 + 0.0065 * (zs - z0) - T0, 1), gt=round(tm, 1), gd=round(d2, 1), na=len(hx))

def calcular(valido, ins):
    """(datos, calibración nueva) para la hora `valido` (UTC), más el pronóstico de 12 h después."""
    c, pl = corrida_para(valido); g = bajar(c, pl, COMPLETO); fut = bajar(c, pl + 12, COMPLETO)
    cal = ins.get("calibracion")
    if not cal:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sondeos_calibracion.json")) as fh: cal = json.load(fh)
    dif, nueva = [], cal
    if ins.get("aviones"):
        aire = {int(valido.timestamp()): {k: g[k] for k in AIRE.values()}}
        for h in (3, 6):
            if pl - h >= 0: aire[int((valido - dt.timedelta(hours=h)).timestamp())] = bajar(c, pl - h, AIRE)
        dif = diferencias(ins["aviones"], ins["campos_aviones"], aire, valido); nueva = aprender(dif, cal); calibrar(dif, cal); pesos(dif)
    t = int(valido.timestamp())
    datos = {"corrida_gfs": c.isoformat(), "aviones_usados": len({r["hex"] for r in dif}), "lecturas_aviones": len(dif),
             "fuentes": "GFS (NOAA), METAR, estaciones propias, aviones de adsb.lol (ODbL 1.0)",
             "L": [sondeo(s, g, superficie(s, ins, valido), dif, t) for s in SITIOS],
             "siguiente": {"valido": t + 43200, "L": [sondeo(s, fut) for s in SITIOS]}}
    return datos, nueva

def main():
    B = os.environ["BACKEND_URL"].rstrip("/"); H = {"X-Token": os.environ["MODELO3D_TOKEN"]}
    def pide(r): r.raise_for_status(); return r.json()
    pend = pide(requests.get(B + "/api/sondeos/pendientes", headers=H, timeout=60))["pendientes"]; print("pendientes:", pend); mal = 0
    for t in pend:
        v = dt.datetime.fromtimestamp(t, UTC)
        try:
            ins = pide(requests.get(B + "/api/sondeos/insumos", params={"valido": t}, headers=H, timeout=90)); datos, cal = calcular(v, ins)
            pide(requests.post(B + "/api/sondeos/ingreso", json={"valido": t, "datos": datos, "calibracion": cal}, headers=H, timeout=60))
            print(v.isoformat(), "listo · aviones", datos["aviones_usados"], "· estaciones", len(ins["estaciones"]), "·", "; ".join(f"{l['n']}: {l['o']}" for l in datos["L"]))
        except Exception as e:
            mal += 1; print(v.isoformat(), "FALLÓ:", type(e).__name__, str(e)[:200])
    if mal: sys.exit(1)

if __name__ == "__main__":
    main()
