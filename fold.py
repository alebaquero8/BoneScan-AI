"""
Layout "fold": convierte una vista de cuerpo entero 256x1024 (ancho x alto) en una
imagen 512x576 colocando lado a lado la mitad superior y la inferior, con 128 px
de solapamiento. Asi YOLO trabaja a resolucion nativa (las lesiones miden pocos
pixeles) sin desperdiciar memoria en el relleno de un letterbox 1024x1024.

  original filas [0, 576)    -> composicion x en [0, 256)
  original filas [448, 1024) -> composicion x en [256, 512)
"""
import numpy as np

W, H = 256, 1024
HALF = 576            # alto de cada mitad
OFF = H - HALF        # 448: desplazamiento vertical de la mitad inferior
MIN_VIS = 0.5         # fraccion minima del alto de la caja visible en una mitad


def fold_image(img: np.ndarray) -> np.ndarray:
    assert img.shape[:2] == (H, W), img.shape
    return np.concatenate([img[:HALF], img[OFF:]], axis=1)


def fold_boxes(boxes):
    """boxes: lista de (cls, x1, y1, x2, y2) en pixeles del original -> lista en la composicion."""
    out = []
    for cls, x1, y1, x2, y2 in boxes:
        h = y2 - y1
        for y0, dx in ((0, 0), (OFF, W)):
            a, b = max(y1, y0), min(y2, y0 + HALF)
            if b - a >= max(1.0, MIN_VIS * h):
                out.append((cls, x1 + dx, a - y0, x2 + dx, b - y0))
    return out


def unfold_xyxy(xyxy: np.ndarray) -> np.ndarray:
    """Predicciones (N,4) en la composicion -> coordenadas del original 256x1024."""
    xyxy = np.asarray(xyxy, dtype=np.float32).copy()
    right = ((xyxy[:, 0] + xyxy[:, 2]) / 2) >= W
    xyxy[right, 0::2] -= W
    xyxy[right, 1::2] += OFF
    return xyxy
