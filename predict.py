"""
BoneScan-AI: inferencia sobre UN estudio de gammagrafia osea de cuerpo entero.
No necesita la base de datos: solo las imagenes del paciente y la carpeta models/.

Entrada : vista anterior (ANT) y posterior (POST), escala de grises, idealmente 256x1024.
Salida  : probabilidad de captacion osea anormal (paciente), decision con el umbral
          validado, y cajas de las lesiones sospechosas en cada vista.

Uso:
  python predict.py --ant ejemplos/1003_ANT.jpg --post ejemplos/1003_POST.jpg
  python predict.py --ant a.jpg --post p.jpg --out resultado.png --device cpu

Herramienta de APOYO al diagnostico: no reemplaza la lectura del medico nuclear.
"""
import argparse
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLO

from fold import H, W, fold_image, unfold_xyxy

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"


def percentile_norm(img, p_low=1.0, p_high=99.5):
    """Igual que en el entrenamiento (prepare_dataset.py): percentiles sobre el cuerpo."""
    img = img.astype(np.float32)
    body = img[img > 0]
    if body.size < 100:
        return img.astype(np.uint8)
    lo, hi = np.percentile(body, [p_low, p_high])
    hi = max(hi, lo + 1.0)
    return (np.clip((img - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def load_view(path_or_array):
    img = path_or_array
    if isinstance(img, (str, Path)):
        img = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(path_or_array)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if img.shape[:2] != (H, W):  # el modelo se entreno con 256 x 1024 (ancho x alto)
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    return img


def view_feats(s):
    s = np.sort(s)[::-1]
    top = np.pad(s[:3], (0, max(0, 3 - len(s[:3]))))
    return [s.max() if len(s) else 0.0, top.mean(), 1 - np.prod(1 - s),
            (s > 0.1).sum(), (s > 0.25).sum(), (s > 0.5).sum()]


class BoneScanAI:
    def __init__(self, device=None, models_dir=MODELS):
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.meta = joblib.load(Path(models_dir) / "patient_fusion.joblib")
        self.detectors = [YOLO(str(Path(models_dir) / f)) for f in self.meta["detectors"]]

    def detect(self, model, gray):
        folded = cv2.cvtColor(fold_image(percentile_norm(gray)), cv2.COLOR_GRAY2BGR)
        b = model.predict(folded, imgsz=576, conf=0.001, max_det=300, device=self.device, verbose=False)[0].boxes
        if not len(b):
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
        xyxy, sc = unfold_xyxy(b.xyxy.cpu().numpy()), b.conf.cpu().numpy()
        keep = nms(torch.from_numpy(xyxy), torch.from_numpy(sc), 0.5).numpy()  # duplicados del solape
        return xyxy[keep], sc[keep]

    def __call__(self, ant, post):
        views = {"ANT": load_view(ant), "POST": load_view(post)}
        feats, dets = [], {}
        for k, model in enumerate(self.detectors):
            for v, img in views.items():
                xyxy, sc = self.detect(model, img)
                feats += view_feats(sc)
                if k == len(self.detectors) - 1:  # cajas mostradas: detector COCO (mejor mAP)
                    m = sc >= self.meta["lesion_threshold"]
                    dets[v] = {"boxes": xyxy[m].astype(float).round(1).tolist(),
                               "scores": sc[m].astype(float).round(3).tolist()}
        prob = float(self.meta["model"].predict_proba(np.array([feats], float))[0, 1])
        return {"probability_abnormal": round(prob, 4),
                "decision": "ANORMAL" if prob >= self.meta["patient_threshold"] else "NORMAL",
                "threshold": round(self.meta["patient_threshold"], 4),
                "lesions": dets, "views": views}


def draw(result):
    """Imagen ANT | POST con las lesiones sospechosas en rojo (RGB)."""
    panels = []
    for v in ("ANT", "POST"):
        img = cv2.cvtColor(percentile_norm(result["views"][v]), cv2.COLOR_GRAY2BGR)
        img = cv2.resize(img, (W * 2, H * 2), interpolation=cv2.INTER_LINEAR)  # x2 para ver mejor
        for (x1, y1, x2, y2), s in zip(result["lesions"][v]["boxes"], result["lesions"][v]["scores"]):
            p = 4  # margen para que lesiones pequenas se vean
            cv2.rectangle(img, (int(x1 * 2) - p, int(y1 * 2) - p), (int(x2 * 2) + p, int(y2 * 2) + p),
                          (0, 0, 255), 3)
            cv2.putText(img, f"{s:.2f}", (int(x1 * 2) - p, max(14, int(y1 * 2) - p - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, v, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
        panels.append(img)
    return cv2.cvtColor(np.concatenate(panels, axis=1), cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ant", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--out", default="resultado.png")
    ap.add_argument("--device", default=None, help="cpu | cuda:0 (por defecto, GPU si existe)")
    args = ap.parse_args()
    res = BoneScanAI(args.device)(args.ant, args.post)
    cv2.imwrite(args.out, cv2.cvtColor(draw(res), cv2.COLOR_RGB2BGR))
    print(json.dumps({k: v for k, v in res.items() if k != "views"}, indent=2))
    print(f"Imagen anotada: {args.out}")


if __name__ == "__main__":
    main()
