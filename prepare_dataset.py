"""
Prepara el dataset BS-80K (solo wholeBodyANT y wholeBodyPOST) en formato YOLO.

- Division POR PACIENTE: el mismo id (p. ej. 1000.jpg) en ANT y POST es el mismo
  paciente, asi que ambas vistas caen siempre en el mismo split (sin fuga de datos).
- Split estratificado por la etiqueta de paciente (1 si alguna vista es anormal).
- Preprocesamiento base (experimento A de la tesis): normalizacion por percentiles.
- Etiquetas: XML Pascal VOC -> txt YOLO "clase xc yc w h" normalizado.
  --classes abnormal : una sola clase "abnormal" (por defecto, como en la tesis).
                       Las cajas "Normal" se descartan.
  --classes both     : dos clases (0=abnormal, 1=normal).

Uso:
  python prepare_dataset.py --data-root .. --out datasets/bs80k_pct
"""
import argparse
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from fold import fold_boxes, fold_image

VIEWS = {"ANT": ("wholeBodyANT", "ant"), "POST": ("wholeBodyPOST", "post")}


def read_labels_txt(path: Path) -> dict:
    labels = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            labels[parts[0]] = int(parts[1])
    return labels


def percentile_norm(img: np.ndarray, p_low=1.0, p_high=99.5) -> np.ndarray:
    """Normalizacion por percentiles calculados sobre el cuerpo (pixeles > 0)."""
    img = img.astype(np.float32)
    body = img[img > 0]
    if body.size < 100:
        return img.astype(np.uint8)
    lo, hi = np.percentile(body, [p_low, p_high])
    if hi <= lo:
        hi = lo + 1.0
    out = np.clip((img - lo) / (hi - lo), 0, 1) * 255.0
    return out.astype(np.uint8)


def parse_xml(path: Path, class_mode: str):
    """Devuelve (w, h, [(cls, x1, y1, x2, y2), ...]) en pixeles."""
    root = ET.parse(path).getroot()
    w = float(root.find("size/width").text)
    h = float(root.find("size/height").text)
    boxes = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip().lower()
        if name == "abnormal":
            cls = 0
        elif name == "normal" and class_mode == "both":
            cls = 1
        else:
            continue
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        boxes.append((cls, x1, y1, x2, y2))
    return w, h, boxes


def to_yolo(boxes, w, h):
    return [f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
            for c, x1, y1, x2, y2 in boxes]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "datasets" / "bs80k_pct"))
    ap.add_argument("--classes", choices=["abnormal", "both"], default="abnormal")
    ap.add_argument("--split", default="0.7,0.15,0.15")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--layout", choices=["fold", "full"], default="fold",
                    help="fold: 512x576 (mitades lado a lado); full: 256x1024 original")
    args = ap.parse_args()

    root = Path(args.data_root)
    out = Path(args.out)
    fr = [float(x) for x in args.split.split(",")]

    # Etiquetas de paciente (normal/anormal) por vista
    view_labels = {v: read_labels_txt(root / d / f"{d}.txt") for v, (d, _) in VIEWS.items()}
    ids = sorted(set(view_labels["ANT"]) & set(view_labels["POST"]), key=lambda s: int(Path(s).stem))
    patient_label = {i: int(view_labels["ANT"][i] or view_labels["POST"][i]) for i in ids}

    # Split estratificado por paciente
    rng = random.Random(args.seed)
    split_of = {}
    for lab in (0, 1):
        group = [i for i in ids if patient_label[i] == lab]
        rng.shuffle(group)
        n_tr = round(len(group) * fr[0])
        n_va = round(len(group) * fr[1])
        for k, i in enumerate(group):
            split_of[i] = "train" if k < n_tr else ("val" if k < n_tr + n_va else "test")

    stats = {s: {"patients": 0, "images": 0, "boxes": 0, "empty": 0} for s in ("train", "val", "test")}
    manifest = []
    for i in ids:
        s = split_of[i]
        stats[s]["patients"] += 1
        stem = Path(i).stem
        for v, (d, sub) in VIEWS.items():
            img = cv2.imread(str(root / d / i), cv2.IMREAD_GRAYSCALE)
            if img is None:
                print("No se pudo leer", root / d / i)
                continue
            img = percentile_norm(img)
            name = f"{stem}_{v}"
            (out / "images" / s).mkdir(parents=True, exist_ok=True)
            (out / "labels" / s).mkdir(parents=True, exist_ok=True)
            xml = root / d / sub / f"{stem}.xml"
            boxes = parse_xml(xml, args.classes)[2] if xml.exists() else []
            n_orig = len(boxes)
            if args.layout == "fold":
                img = fold_image(img)
                boxes = fold_boxes(boxes)
            cv2.imwrite(str(out / "images" / s / f"{name}.png"), img)
            rows = to_yolo(boxes, img.shape[1], img.shape[0])
            (out / "labels" / s / f"{name}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
            stats[s]["images"] += 1
            stats[s]["boxes"] += len(rows)
            stats[s]["empty"] += int(not rows)
            manifest.append({"patient": stem, "view": v, "split": s,
                             "image_label": view_labels[v][i], "patient_label": patient_label[i],
                             "n_boxes": n_orig})

    names = {0: "abnormal"} if args.classes == "abnormal" else {0: "abnormal", 1: "normal"}
    yaml = [f"path: {out.resolve().as_posix()}", "train: images/train", "val: images/val",
            "test: images/test", "names:"] + [f"  {k}: {v}" for k, v in names.items()]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=0))
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print("data.yaml ->", out / "data.yaml")


if __name__ == "__main__":
    main()
