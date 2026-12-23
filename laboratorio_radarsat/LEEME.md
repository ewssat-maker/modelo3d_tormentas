# Laboratorio del radar satelital

Entrenamiento del radar satelital (GOES-19) contra los radares RMA20 (Las Lajitas) y RMA11 (Termas), 17–23/12/2026.

1. `extraer.py`: baja de NOAA (S3 público) C13, C08, C14, C15, ACHA y GLM y los recorta a la grilla 0,02° → `datos/`.
2. `entrenar.py`: arma pares píxel a píxel (rasgos del satélite → dBZ del radar en el lugar real, por paralaje).
3. `modelo.py` / `cv2.py`: validación dejando afuera un día por vez. `final.py`: guarda `modelo3d/radarsat_ml.pkl`.
4. `granizo.py`: núcleos frente a los reportes de granizo del 22/12. `eval_estaciones.py`, `eval_adveccion.py`, `figura.py`.

Resultados (día dejado afuera, tolerancia ~6 km), actual → entrenado:
CSI ≥20 0,40→0,51 · ≥30 0,26→0,43 · ≥40 0,30→0,50 · ≥45 0,14→0,41 · falsa alarma ~0,7→~0,35, área ≈ la del radar.
Estaciones (lluvia ya guardada en la base, sin consultar WU): ecos ≥30 dBZ sobre estaciones secas 208→65.
Corrimiento por movimiento: +20 min ≥40 dBZ 0,58→0,63; +30 min 0,42→0,47.
