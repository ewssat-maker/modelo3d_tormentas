"""Archivo histórico en Google Drive: copia lo que la base borra a las pocas horas.

Imágenes del satélite: cada 2 horas toma del servidor los cuadros que todavía no están en el Drive (el servidor guarda ~4 h,
así que si una pasada falla, la siguiente la recupera). Copias diarias: estaciones y cuadros de radar del día cerrado, en CSV
comprimido (solo si está la variable ARCHIVO_DB_URL, un usuario de SOLO LECTURA). No borra nada: ni de la base ni del Drive.

  <destino>/satelite/<tipo>/<año>/<mes>/<día>/20261228_1910ar_2210utc.webp     (carpeta por día de Argentina)
  <destino>/satelite/<tipo>/<año>/<mes>/<día>/referencia.json                  límites y escala de colores de cada cuadro
  <destino>/estaciones/<año>/<mes>/estaciones_20261228.csv.gz
  <destino>/radar/<año>/<mes>/radar_20261228.csv.gz
  <destino>/radares_imagenes/<año>/<mes>/<día>/RMA11_COLMAX_20261228.zip   imágenes originales de cada radar y producto, con sus datos

Uso:  python -m modelo3d.archivo                          lo que falta
      python -m modelo3d.archivo --desde 2026-12-01       además, las copias diarias desde esa fecha
Variables: ARCHIVO_DESTINO (p. ej. drive:MetricPoint; también sirve una carpeta local), BACKEND_URL, ARCHIVO_DB_URL.
rclone lee el permiso de RCLONE_CONFIG_DRIVE_*  (ver .github/workflows/archivo.yml)."""
import os, sys, io, gzip, json, shutil, subprocess, tempfile, time, zipfile, datetime as dt, requests

BACKEND = os.environ.get("BACKEND_URL", "https://metricmoisture-backend.onrender.com").rstrip("/")
DESTINO = os.environ.get("ARCHIVO_DESTINO", "").rstrip("/")
AR = dt.timezone(dt.timedelta(hours=-3)); UTC = dt.timezone.utc
# el visible común (vis) no se guarda: es el mismo barrido que vishd, con menos detalle
BANDAS = {"ir": "infrarrojo", "va": "vapor_de_agua", "tope": "tope_nuboso", "radar": "vigia_360", "vishd": "visible_pais_1km", "visnoa": "visible_noa_500m"}
CONSULTAS = {
    "estaciones": ("ts", "SELECT est_id, ts, lluvia_mm, acum_dia, tasa_mmh, temp, hum, detalle FROM lluvia_estaciones"),
    "radar": ("obs_time", "SELECT * FROM lluvia_radar_cuadros")}


def rclone(*a, ok=(0,)):
    r = subprocess.run(["rclone", *a, "--retries", "3", "--low-level-retries", "5"], capture_output=True, text=True, timeout=1500)
    if r.returncode not in ok: raise RuntimeError(f"rclone {a[0]}: {r.stderr.strip()[-400:]}")
    return r


def en_destino(carpeta):
    """{nombre: tamaño} de una carpeta del destino; vacío si todavía no existe (códigos 3 y 4 de rclone)."""
    r = rclone("lsjson", f"{DESTINO}/{carpeta}", "--files-only", ok=(0, 3, 4))
    return {x["Name"]: x["Size"] for x in json.loads(r.stdout or "[]")} if r.returncode == 0 else {}


def extension(b):
    if b[:8] == b"\x89PNG\r\n\x1a\n": return "png"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP": return "webp"
    raise ValueError("no es una imagen")


def nombre(epoch):
    t = dt.datetime.fromtimestamp(epoch, UTC); a = t.astimezone(AR)
    return f"{a:%Y/%m/%d}", f"{a:%Y%m%d_%H%M}ar_{t:%H%M}utc"


def bajar_banda(banda, carpeta_tmp):
    """Baja los cuadros que faltan en el destino. Devuelve (nuevos, con_error)."""
    j = requests.get(f"{BACKEND}/api/goes/{banda}/lista", timeout=60); j.raise_for_status(); j = j.json()
    dias = {}
    for c in j.get("cuadros", []):
        d, n = nombre(int(c["epoch"])); dias.setdefault(d, []).append((n, c))
    nuevos = errores = 0
    for d, cuadros in dias.items():
        rel = f"satelite/{BANDAS[banda]}/{d}"
        ya = {x.rsplit(".", 1)[0] for x, tam in en_destino(rel).items() if tam > 0}
        faltan = [(n, c) for n, c in cuadros if n not in ya]
        if not faltan: continue
        loc = os.path.join(carpeta_tmp, rel); os.makedirs(loc, exist_ok=True)
        ref = {}
        if "referencia.json" in en_destino(rel):                      # se suman los cuadros nuevos a los ya anotados
            ref = json.loads(rclone("cat", f"{DESTINO}/{rel}/referencia.json").stdout or "{}")
        ref["leyenda"], ref["unidad"] = (j.get("meta") or {}).get("leyenda"), (j.get("meta") or {}).get("unidad")
        ref.setdefault("limites", {})
        for n, c in faltan:
            try:
                r = requests.get(BACKEND + c["url"], timeout=90); r.raise_for_status()
                with open(os.path.join(loc, f"{n}.{extension(r.content)}"), "wb") as f: f.write(r.content)
                ref["limites"][n] = c.get("bounds"); nuevos += 1
            except Exception as e:                                    # un cuadro que falla no frena al resto; se reintenta en la próxima pasada
                errores += 1; print("no se pudo bajar", banda, n, type(e).__name__)
        if ref["limites"]:
            with open(os.path.join(loc, "referencia.json"), "w") as f: json.dump(ref, f, separators=(",", ":"))
    return nuevos, errores


def copias_diarias(carpeta_tmp, desde=None):
    """Un archivo por día cerrado (hora argentina). Por omisión revisa los últimos 3 días."""
    url = os.environ.get("ARCHIVO_DB_URL")
    if not url: print("copias diarias: sin ARCHIVO_DB_URL, se omiten"); return 0
    import psycopg
    hoy = dt.datetime.now(AR).date(); d0 = desde or hoy - dt.timedelta(days=3); n = 0
    with psycopg.connect(url, connect_timeout=30, options="-c default_transaction_read_only=on -c statement_timeout=120000") as con:
        for tipo, (col, sql) in CONSULTAS.items():
            ya = {}
            for k in range((hoy - d0).days):
                d = d0 + dt.timedelta(days=k); rel = f"{tipo}/{d:%Y/%m}"; arch = f"{tipo}_{d:%Y%m%d}.csv.gz"
                if rel not in ya: ya[rel] = en_destino(rel)
                if ya[rel].get(arch, 0) > 0: continue
                loc = os.path.join(carpeta_tmp, rel); os.makedirs(loc, exist_ok=True)
                a = dt.datetime.combine(d, dt.time(), AR); b = a + dt.timedelta(days=1)
                q = f"COPY ({sql} WHERE {col} >= '{a.isoformat()}' AND {col} < '{b.isoformat()}' ORDER BY {col}) TO STDOUT WITH CSV HEADER"
                with gzip.open(os.path.join(loc, arch), "wb") as f, con.cursor().copy(q) as cp:
                    for bloque in cp: f.write(bloque)
                n += 1
    return n


def radares_dia(d, carpeta):
    """Baja las imágenes originales de los radares de un día (por tandas, del servidor) y las deja en un ZIP por radar y producto."""
    zips, notas, despues, n = {}, {}, 0, 0
    while True:
        for intento in range(4):
            try:
                r = requests.get(f"{BACKEND}/api/radar/archivo", params={"dia": d.isoformat(), "despues": despues, "n": 150},
                                 headers={"X-Token": os.environ["MODELO3D_TOKEN"]}, timeout=120); r.raise_for_status(); break
            except requests.RequestException:
                if intento == 3: raise
                time.sleep(15)
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            ind = json.loads(z.read("indice.json"))
            if not ind: break
            for c in ind:
                k = f"{c['radar']}_{c['producto']}"; m = c["meta"] or {}
                try: t = dt.datetime.fromisoformat(m["observation_time"].replace("Z", "+00:00"))
                except (KeyError, ValueError): t = dt.datetime.fromisoformat(c["creado"])
                datos = z.read(str(c["id"]))
                try: ext = extension(datos)
                except ValueError: ext = "bin"
                nom = f"{k}_{t.astimezone(AR):%Y%m%d_%H%M}ar_{t.astimezone(UTC):%H%M}utc_{c['id']}.{ext}"
                if k not in zips: zips[k] = zipfile.ZipFile(os.path.join(carpeta, f"{k}_{d:%Y%m%d}.zip"), "w", zipfile.ZIP_STORED); notas[k] = {}
                zips[k].writestr(nom, datos); notas[k][nom] = m; n += 1
            despues = ind[-1]["id"]
    for k, z in zips.items(): z.writestr("datos.json", json.dumps(notas[k], ensure_ascii=False)); z.close()
    return n


def radares_imagenes(desde=None):
    """Un día cerrado por carpeta. `completo.json` se sube al final: si falta, el día se rehace. Devuelve (días, imágenes)."""
    if not os.environ.get("MODELO3D_TOKEN"): print("imágenes de radares: sin MODELO3D_TOKEN, se omiten"); return 0, 0
    hoy = dt.datetime.now(AR).date(); d = desde or hoy - dt.timedelta(days=3); dias = total = 0
    while d < hoy:
        rel = f"radares_imagenes/{d:%Y/%m/%d}"
        if "completo.json" not in en_destino(rel):
            loc = tempfile.mkdtemp()
            try:
                n = radares_dia(d, loc)
                if n:
                    rclone("copy", loc, f"{DESTINO}/{rel}", "--transfers", "4"); rclone("check", loc, f"{DESTINO}/{rel}", "--one-way")
                    arch = sorted(os.listdir(loc)); marca = os.path.join(loc, "completo.json")
                    with open(marca, "w") as f: json.dump({"dia": d.isoformat(), "imagenes": n, "archivos": arch}, f)
                    rclone("copyto", marca, f"{DESTINO}/{rel}/completo.json"); dias += 1; total += n
                print(f"imágenes de radares {d}: {n}", flush=True)
            finally: shutil.rmtree(loc, ignore_errors=True)
        d += dt.timedelta(days=1)
    return dias, total


def correr(desde=None):
    if not DESTINO: print("Archivo sin conectar: falta ARCHIVO_DESTINO. No se hace nada."); return
    fallas = []
    with tempfile.TemporaryDirectory() as tmp:
        for b in BANDAS:
            try:
                n, e = bajar_banda(b, tmp); print(f"{BANDAS[b]}: {n} nuevos" + (f", {e} con error" if e else ""))
                if e: fallas.append(f"{b}: {e} cuadros")
            except Exception as ex: fallas.append(f"{b}: {type(ex).__name__}: {ex}")
        try: print("copias diarias:", copias_diarias(tmp, desde))
        except Exception as ex: fallas.append(f"copias diarias: {type(ex).__name__}")     # sin detalle: podría traer datos de la conexión
        total = sum(len(f) for _, _, f in os.walk(tmp))
        if total:
            rclone("copy", tmp, DESTINO, "--transfers", "4")
            rclone("check", tmp, DESTINO, "--one-way")                                    # compara tamaño y huella de cada archivo subido
            mb = sum(os.path.getsize(os.path.join(d, x)) for d, _, f in os.walk(tmp) for x in f) / 1e6
            print(f"subidos y verificados: {total} archivos, {mb:.1f} MB")
        else: print("nada nuevo para subir")
    try: print("imágenes de radares (días, imágenes):", *radares_imagenes(desde))
    except Exception as ex: fallas.append(f"imágenes de radares: {type(ex).__name__}: {ex}")
    if fallas: print("FALLAS:", "; ".join(fallas)); raise SystemExit(1)                   # la corrida queda en rojo y GitHub avisa por correo


if __name__ == "__main__":
    correr(dt.date.fromisoformat(sys.argv[sys.argv.index("--desde") + 1]) if "--desde" in sys.argv else None)
