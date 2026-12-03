"""
Nucleo de inferencia de BoneScan-AI SIN PyTorch (ONNX Runtime + NumPy + OpenCV).
Reproduce exactamente predict.py: normalizacion por percentiles, layout fold,
2 detectores YOLO26n (ONNX), NMS, desplegado de cajas y fusion logistica.

Formatos de entrada: JPG, PNG, BMP, TIFF y DICOM (.dcm). Cualquier tamano: la imagen
se rellena con negro hasta la proporcion 1:4 (ancho:alto) del entrenamiento y se
reescala a 256 x 1024 sin deformar el cuerpo.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

W, H = 256, 1024          # tamano de entrenamiento (ancho x alto)
HALF, OFF = 576, 448      # layout fold: filas [0,576) y [448,1024)
CONF, IOU_NMS, MAX_DET, DEDUP_IOU = 0.001, 0.7, 300, 0.5
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def resource_dir() -> Path:
    """Carpeta de recursos (funciona tambien dentro del .exe de PyInstaller)."""
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))


# ------------------------------------------------------------------ lectura y ajuste
def read_image(path):
    """Devuelve (imagen 2D float32, info). Admite DICOM y formatos de imagen comunes."""
    path = Path(path)
    info = {"archivo": path.name}
    if path.suffix.lower() in (".dcm", ".dicom") or path.suffix == "":
        import pydicom
        ds = pydicom.dcmread(str(path))
        arr = ds.pixel_array.astype(np.float32)
        if arr.ndim == 3 and arr.shape[-1] not in (3, 4):  # multi-cuadro
            info["nota"] = f"DICOM con {arr.shape[0]} cuadros: se uso el primero"
            arr = arr[0]
        slope, inter = float(getattr(ds, "RescaleSlope", 1)), float(getattr(ds, "RescaleIntercept", 0))
        arr = arr * slope + inter
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            arr = arr.max() - arr
    else:
        data = np.fromfile(str(path), np.uint8)  # admite rutas con tildes en Windows
        arr = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise ValueError(f"No se pudo leer la imagen: {path.name}")
        arr = arr.astype(np.float32)
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=2)
    info["tamano_original"] = f"{arr.shape[1]}x{arr.shape[0]}"
    return arr, info


def fit_to_model(img):
    """Rellena a proporcion 1:4 (centrado) y reescala a 256x1024 conservando la forma del cuerpo."""
    h, w = img.shape
    if (h, w) == (H, W):
        return img, False
    # recorta el fondo negro alrededor del cuerpo (margen 3%) para conservar su escala
    mask = img > (img.max() * 0.02)
    if mask.sum() > 100:
        rows, cols = np.where(mask.any(1))[0], np.where(mask.any(0))[0]
        my, mx = int(0.03 * h), int(0.03 * w)
        img = img[max(rows[0] - my, 0):rows[-1] + my + 1, max(cols[0] - mx, 0):cols[-1] + mx + 1]
        h, w = img.shape
    target_w = h / 4.0
    if w < target_w:      # demasiado angosta: relleno lateral
        pad = int(round(target_w - w))
        img = np.pad(img, ((0, 0), (pad // 2, pad - pad // 2)))
    elif w > target_w:    # demasiado ancha: relleno arriba/abajo
        pad = int(round(w * 4 - h))
        img = np.pad(img, ((pad // 2, pad - pad // 2), (0, 0)))
    interp = cv2.INTER_AREA if img.shape[0] > H else cv2.INTER_LINEAR
    return cv2.resize(img, (W, H), interpolation=interp), True


def to_uint8(img):
    """Imagenes de 16 bits o flotantes -> 0..255 (las de 8 bits quedan igual)."""
    if img.max() <= 255 and img.min() >= 0:
        return img.astype(np.uint8)
    lo, hi = float(img.min()), float(img.max())
    return ((img - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)


def prepare_view(path):
    arr, info = read_image(path)
    arr, resized = fit_to_model(arr)
    info["ajustada"] = resized
    info["tamano_modelo"] = f"{W}x{H}"
    return to_uint8(arr), info


def percentile_norm(img, p_low=1.0, p_high=99.5):
    img = img.astype(np.float32)
    body = img[img > 0]
    if body.size < 100:
        return img.astype(np.uint8)
    lo, hi = np.percentile(body, [p_low, p_high])
    hi = max(hi, lo + 1.0)
    return (np.clip((img - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


# ------------------------------------------------------------------ deteccion
def nms(boxes, scores, iou):
    order = scores.argsort()[::-1]
    keep = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        ov = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][ov <= iou]
    return np.array(keep, int)


def unfold(xyxy):
    xyxy = xyxy.copy()
    right = ((xyxy[:, 0] + xyxy[:, 2]) / 2) >= W
    xyxy[right, 0::2] -= W
    xyxy[right, 1::2] += OFF
    return xyxy


def merge_for_display(boxes, scores, gap=3.0):
    """Solo para MOSTRAR: une cajas solapadas o contiguas (la misma lesion detectada varias veces)
    en una caja envolvente con la confianza maxima. No cambia la probabilidad del paciente."""
    order = np.argsort(-scores)
    boxes, scores = boxes[order], scores[order]
    used = np.zeros(len(boxes), bool)
    out_b, out_s = [], []
    for i in range(len(boxes)):
        if used[i]:
            continue
        used[i] = True
        cur, changed = boxes[i].copy(), True
        while changed:
            changed = False
            for j in np.where(~used)[0]:
                b = boxes[j]
                if b[0] <= cur[2] + gap and b[2] >= cur[0] - gap and b[1] <= cur[3] + gap and b[3] >= cur[1] - gap:
                    used[j], changed = True, True
                    cur = np.array([min(cur[0], b[0]), min(cur[1], b[1]), max(cur[2], b[2]), max(cur[3], b[3])])
        out_b.append(cur)
        out_s.append(scores[i])
    return np.array(out_b, np.float32).reshape(-1, 4), np.array(out_s, np.float32)


def view_feats(s):
    s = np.sort(s)[::-1]
    top = np.pad(s[:3], (0, max(0, 3 - len(s[:3]))))
    return [s.max() if len(s) else 0.0, top.mean(), 1 - np.prod(1 - s),
            (s > 0.1).sum(), (s > 0.25).sum(), (s > 0.5).sum()]


class BoneScanCore:
    def __init__(self, models_dir=None):
        d = Path(models_dir) if models_dir else resource_dir() / "models"
        self.meta = json.loads((d / "fusion.json").read_text(encoding="utf-8"))
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sessions = [ort.InferenceSession(str(d / f), opts, providers=["CPUExecutionProvider"])
                         for f in self.meta["detectors"]]

    def detect(self, sess, gray):
        folded = np.concatenate([gray[:HALF], gray[OFF:]], axis=1)              # 576 x 512
        x = np.repeat(folded[None, None].astype(np.float32) / 255.0, 3, axis=1)  # 1x3x576x512
        out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]              # 5 x 6048
        sc = out[4]
        m = sc > CONF
        if not m.any():
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
        cx, cy, bw, bh = out[0, m], out[1, m], out[2, m], out[3, m]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        sc = sc[m]
        k = nms(boxes, sc, IOU_NMS)[:MAX_DET]
        boxes, sc = unfold(boxes[k]), sc[k]
        k = nms(boxes, sc, DEDUP_IOU)                                            # duplicados del solape
        return boxes[k], sc[k]

    def analyze(self, ant_u8, post_u8):
        views = {"ANT": percentile_norm(ant_u8), "POST": percentile_norm(post_u8)}
        feats, lesions = [], {}
        for k, sess in enumerate(self.sessions):
            for v, img in views.items():
                boxes, sc = self.detect(sess, img)
                feats += view_feats(sc)
                if k == len(self.sessions) - 1:
                    m = sc >= self.meta["lesion_threshold"]
                    bx, sx = merge_for_display(boxes[m], sc[m])
                    lesions[v] = {"boxes": bx.astype(float).round(1).tolist(),
                                  "scores": sx.astype(float).round(3).tolist()}
        f = (np.array(feats, float) - np.array(self.meta["mean"])) / np.array(self.meta["scale"])
        z = float(f @ np.array(self.meta["coef"]) + self.meta["intercept"])
        prob = 1.0 / (1.0 + np.exp(-z))
        return {"probability_abnormal": round(prob, 4),
                "decision": "ANORMAL" if prob >= self.meta["patient_threshold"] else "NORMAL",
                "threshold": self.meta["patient_threshold"], "lesions": lesions, "views": views}


def draw(result, scale=2):
    """Panel ANT | POST con las lesiones sospechosas (RGB uint8)."""
    panels = []
    for v in ("ANT", "POST"):
        img = cv2.cvtColor(result["views"][v], cv2.COLOR_GRAY2RGB)
        img = cv2.resize(img, (W * scale, H * scale), interpolation=cv2.INTER_LINEAR)
        for n, ((x1, y1, x2, y2), s) in enumerate(zip(result["lesions"][v]["boxes"], result["lesions"][v]["scores"]), 1):
            p = 4
            cv2.rectangle(img, (int(x1 * scale) - p, int(y1 * scale) - p), (int(x2 * scale) + p, int(y2 * scale) + p),
                          (255, 40, 40), 3)
            cv2.putText(img, f"{n}", (int(x2 * scale) + p + 3, int(y1 * scale) + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(img, v, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
        panels.append(img)
    gap = np.full((H * scale, 12, 3), 40, np.uint8)
    return np.concatenate([panels[0], gap, panels[1]], axis=1)
