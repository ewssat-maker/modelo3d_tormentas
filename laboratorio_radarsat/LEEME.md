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

## Versión 2 (24/12/2026)

La referencia pasa del barrido de 0,5° (DBZH, tapado por los cerros) a la máxima de columna (COLMAX, 236 km) de RMA11,
RMA20 y RMA15, y el modelo suma el enfriamiento del tope en 10 min y los rayos previos. `colmax.py` decodifica
`radar_frames_raw`; `entrenar_v2.py` valida por días y guarda el modelo.

Prueba con la tarde del 24/12 (días 16–23 para entrenar, 14:00–16:40 para probar), publicado → nuevo con ajuste:
CSI ≥20 0,40→0,54 · ≥30 0,35→0,53 · ≥40 0,25→0,32 · ≥45 0,18→0,21; área ≥30 0,48→0,82 de la del radar.
Falsas alarmas: ≥20 0,23→0,15 · ≥30 0,21→0,21 · ≥40 0,16→0,35 · ≥45 0,04→0,42 (suben en los núcleos).
Es una sola tarde: hay que repetir la prueba con más tormentas.

## Segunda capa y aprendizaje continuo (28/12/2026)

`modelo3d/fusion.py`: a la estimación del satélite le suma la última imagen del SINARAME corrida hasta la hora del satélite
(15–25 min después), sin esperarla nunca. Los puntos de 40 dBZ o más del satélite no cambian. Sale en la banda aparte
`radarvista` (solo dibujo, con `R.aspecto_radar`); la banda `radar` no cambia.
`aprender.py`: todos los días entrena un candidato y lo pone solo si mejora en los cuadros nuevos. `aspecto.py` mide la textura.

Días no vistos (25–28/12, 89 cuadros horarios contra COLMAX; un día afuera por vez), publicado → nuevo con radar de 25 min:
CSI ≥20 0,44→0,74 · ≥30 0,48→0,69 · ≥40 0,56→0,56 · ≥45 0,47→0,47. Con radar de 35 min: 0,64 / 0,55. Sin radar: 0,56 / 0,51.
