"""Respaldo del radar: abre https://www.smn.gob.ar/radar con un navegador (como cualquier visitante), toma la imagen del radar que la propia
página pide (ZH MAX, 240 km) y la sube al backend, que la procesa y la muestra mientras WebMet no responde.
Se corre desde GitHub Actions (workflow smn.yml). Solo para RMA11 (Termas de Río Hondo)."""
import base64, os, sys, time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import requests
from playwright.sync_api import sync_playwright

CODIGO = "RMA11"
PAGINA = "https://www.smn.gob.ar/radar"
CLAVE_URL = f"/v1/images/radar/{CODIGO}_240"
BACKEND = os.environ["BACKEND_URL"].rstrip("/")
TOKEN = os.environ.get("RADAR_SMN_TOKEN_INGRESO") or os.environ.get("MODELO3D_TOKEN", "")


def capturar():
    visto = {}
    with sync_playwright() as p:
        nav = p.chromium.launch()
        ctx = nav.new_context(locale="es-AR", timezone_id="America/Argentina/Buenos_Aires", viewport={"width": 1366, "height": 900})
        pag = ctx.new_page()

        def al_responder(r):
            if CLAVE_URL in r.url and r.status == 200 and "r" not in visto:
                visto["r"] = r
        pag.on("response", al_responder)
        pag.goto(PAGINA, wait_until="domcontentloaded", timeout=60000)
        fin = time.time() + 40
        while "r" not in visto and time.time() < fin:
            pag.wait_for_timeout(500)
        if "r" not in visto:        # la página puede abrir otro radar por defecto: se intenta elegir Termas de Río Hondo
            for txt in ("Termas de Río Hondo", "RMA11"):
                try:
                    pag.get_by_text(txt).first.click(timeout=4000)
                    break
                except Exception:
                    pass
            fin = time.time() + 25
            while "r" not in visto and time.time() < fin:
                pag.wait_for_timeout(500)
        if "r" not in visto:
            raise RuntimeError("la página del SMN no pidió la imagen del radar (cambió el sitio o bloqueó el acceso)")
        resp = visto["r"]
        cuerpo = resp.body()
        cab = {k.lower(): v for k, v in resp.headers.items()}
        nav.close()
    return cuerpo, cab


def hora_de(cab):
    try:
        if cab.get("last-modified"):
            return parsedate_to_datetime(cab["last-modified"]).astimezone(timezone.utc), False
        if cab.get("date"):
            return datetime.fromtimestamp(parsedate_to_datetime(cab["date"]).timestamp() - float(cab.get("age", 0) or 0), timezone.utc), True
    except Exception:
        pass
    return datetime.now(timezone.utc), True


def main():
    cuerpo, cab = capturar()
    if cuerpo[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError("lo recibido no es un PNG")
    ts, aprox = hora_de(cab)
    print(f"Imagen {CODIGO}: {len(cuerpo)} bytes, hora {ts.isoformat()} (aprox={aprox})")
    r = requests.post(f"{BACKEND}/api/radar_smn/ingreso", headers={"X-Token": TOKEN}, timeout=60,
                      json={"codigo": CODIGO, "ts": ts.isoformat(), "hora_aprox": aprox, "png_b64": base64.b64encode(cuerpo).decode()})
    print("Backend:", r.status_code, r.text[:300])
    r.raise_for_status()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERROR:", e)
        sys.exit(1)
