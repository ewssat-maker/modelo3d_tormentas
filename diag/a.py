"""Diagnóstico: qué publica la página de alertas del SMN (solo mira, no guarda nada)."""
import json
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch(); g = b.new_page(locale="es-AR", timezone_id="America/Argentina/Tucuman"); got = []
    def r(x):
        ct = x.headers.get("content-type", "")
        if "json" in ct and "smn" in x.url:
            try: got.append((x.url.split("?")[0], x.status, x.text()))
            except Exception as e: got.append((x.url.split("?")[0], x.status, "sin cuerpo"))
    g.on("response", r); q = g.goto("https://www.smn.gob.ar/alertas", wait_until="domcontentloaded", timeout=60000); print("PAG", q.status, g.title()); g.wait_for_timeout(20000)
    print("TXT", g.inner_text("body")[:1200].replace("\n", " | "))
    for u, s, t in got: print("RESP", s, u, len(t)); print("CUERPO", t[:3500])
    b.close()
