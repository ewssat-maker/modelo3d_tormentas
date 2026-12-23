import sys, numpy as np, cv2
sys.path.insert(0, '.')


def flujo(bt_prev, bt_act):
    """Movimiento (px por 10 min) de las nubes frías, entre dos barridos de C13."""
    def norm(b):
        b = np.nan_to_num(b, nan=300.0)
        return np.clip((300.0 - b) * 2.5, 0, 255).astype(np.uint8)
    f = cv2.calcOpticalFlowFarneback(norm(bt_prev), norm(bt_act), None, 0.5, 4, 31, 5, 7, 1.5, 0)
    # suavizado fuerte: el viento de la tormenta cambia poco en ~50 km
    return np.stack([cv2.GaussianBlur(f[..., i], (0, 0), 12) for i in (0, 1)], -1)


def adveccion(dz, fl, minutos):
    """Corre la imagen `minutos` hacia adelante (semi-lagrangiano hacia atrás)."""
    H, W = dz.shape
    k = minutos / 10.0
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(dz.astype(np.float32), gx - fl[..., 0] * k, gy - fl[..., 1] * k, cv2.INTER_LINEAR, borderValue=0)
