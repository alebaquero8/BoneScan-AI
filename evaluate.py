"""
Evaluacion clinica de un detector YOLO sobre BS-80K (layout fold).

Las predicciones se hacen sobre las imagenes dobladas (512x576), se devuelven a
coordenadas de la vista original (256x1024), se eliminan duplicados de la zona de
solapamiento (NMS) y se comparan con las cajas "Abnormal" originales del XML.
Asi cada lesion cuenta UNA sola vez (a diferencia del mAP de Ultralytics).

Metricas (tesis, seccion 2.6):
  1. Por captacion: precision, recall y F1. El umbral de confianza se elige en
     VALIDACION (max F1) y se aplica tal cual a PRUEBA.
  2. FROC: sensibilidad a 0.125, 0.25, 0.5, 1, 2, 4, 8 falsos positivos por imagen.
  3. Por paciente: AUC usando como puntaje la confianza maxima de ambas vistas;
     la etiqueta es la oficial de BS-80K (wholeBodyANT.txt / wholeBodyPOST.txt).
     Sensibilidad/especificidad con umbral de Youden elegido en validacion.

Criterio de acierto (definirlo ANTES de ver resultados):
  --match iou     : IoU >= --iou (por defecto 0.5, igual que mAP50)
  --match center  : el centro de la prediccion cae dentro de la caja del especialista

Uso:
  python evaluate.py --weights runs/coco_pct/weights/best.pt
  python evaluate.py --weights runs/scratch_pct/weights/best.pt --match center --device cpu
"""
import argparse
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLO

from fold import unfold_xyxy
from prepare_dataset import VIEWS, parse_xml

HERE = Path(__file__).resolve().parent
FP_RATES = [0.125, 0.25, 0.5, 1, 2, 4, 8]


# ----------------------------------------------------------------- utilidades
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def center_in(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """1.0 si el centro de la prediccion a_i cae dentro de la caja b_j."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    cx = (a[:, 0] + a[:, 2]) / 2
    cy = (a[:, 1] + a[:, 3]) / 2
    return ((cx[:, None] >= b[None, :, 0]) & (cx[:, None] <= b[None, :, 2]) &
            (cy[:, None] >= b[None, :, 1]) & (cy[:, None] <= b[None, :, 3])).astype(float)


def match_image(pred_boxes, pred_scores, gt_boxes, mode, iou_thr):
    """Emparejamiento voraz por puntaje descendente. Devuelve flags TP (1) / FP (0).
    Una segunda prediccion sobre una lesion ya encontrada cuenta como FP."""
    order = np.argsort(-pred_scores)
    sim = iou_matrix(pred_boxes, gt_boxes) if mode == "iou" else center_in(pred_boxes, gt_boxes)
    thr = iou_thr if mode == "iou" else 0.5
    used = np.zeros(len(gt_boxes), bool)
    tp = np.zeros(len(pred_boxes), int)
    for i in order:
        if len(gt_boxes) == 0:
            break
        cand = np.where((sim[i] >= thr) & ~used)[0]
        if len(cand):
            j = cand[np.argmax(sim[i, cand])]
            used[j] = True
            tp[i] = 1
    return tp


def auc_score(y: np.ndarray, s: np.ndarray) -> float:
    """AUC ROC (Mann-Whitney, con empates)."""
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = np.empty(len(s))
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def bootstrap_auc_ci(y, s, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        vals.append(auc_score(y[idx], s[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ----------------------------------------------------------------- inferencia
def predict_split(model, split, data_root, ds, args):
    manifest = [m for m in json.loads((ds / "manifest.json").read_text()) if m["split"] == split]
    records = []
    for k in range(0, len(manifest), args.batch):
        chunk = manifest[k:k + args.batch]
        imgs = [cv2.imread(str(ds / "images" / split / f"{m['patient']}_{m['view']}.png")) for m in chunk]
        results = model.predict(imgs, imgsz=args.imgsz, conf=args.conf, max_det=300,
                                device=args.device, augment=args.augment, verbose=False)
        for m, r in zip(chunk, results):
            b = r.boxes
            xyxy = unfold_xyxy(b.xyxy.cpu().numpy()) if len(b) else np.zeros((0, 4), np.float32)
            sc = b.conf.cpu().numpy() if len(b) else np.zeros(0, np.float32)
            if len(sc):  # duplicados en la zona de solapamiento
                keep = nms(torch.from_numpy(xyxy), torch.from_numpy(sc), args.dedup_iou).numpy()
                xyxy, sc = xyxy[keep], sc[keep]
            d, sub = VIEWS[m["view"]]
            xml = data_root / d / sub / f"{m['patient']}.xml"
            gt = parse_xml(xml, "abnormal")[2] if xml.exists() else []
            gt = np.array([g[1:] for g in gt], np.float32).reshape(-1, 4)
            records.append({**m, "pred": xyxy, "score": sc, "gt": gt})
        print(f"  {split}: {min(k + args.batch, len(manifest))}/{len(manifest)}", end="\r")
    print()
    return records


# ----------------------------------------------------------------- metricas
def lesion_tables(records, args):
    scores, tps = [], []
    n_gt = 0
    for r in records:
        tp = match_image(r["pred"], r["score"], r["gt"], args.match, args.iou)
        scores.append(r["score"])
        tps.append(tp)
        n_gt += len(r["gt"])
    scores = np.concatenate(scores) if scores else np.zeros(0)
    tps = np.concatenate(tps) if tps else np.zeros(0, int)
    order = np.argsort(-scores)
    return scores[order], tps[order], n_gt, len(records)


def at_threshold(scores, tps, n_gt, thr):
    sel = scores >= thr
    tp = int(tps[sel].sum())
    fp = int(sel.sum() - tp)
    p = tp / max(tp + fp, 1)
    r = tp / max(n_gt, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    return {"thr": float(thr), "TP": tp, "FP": fp, "FN": n_gt - tp, "precision": p, "recall": r, "F1": f1}


def best_f1_threshold(scores, tps, n_gt):
    cand = np.unique(np.round(scores, 4))
    best = max((at_threshold(scores, tps, n_gt, t) for t in cand), key=lambda d: d["F1"])
    return best["thr"]


def froc(scores, tps, n_gt, n_img):
    ctp = np.cumsum(tps)
    cfp = np.cumsum(1 - tps)
    sens = ctp / max(n_gt, 1)
    fpi = cfp / max(n_img, 1)
    out = {}
    for rate in FP_RATES:
        idx = np.where(fpi <= rate)[0]
        out[str(rate)] = float(sens[idx[-1]]) if len(idx) else 0.0
    return out, fpi, sens


def patient_scores(records):
    pat = {}
    for r in records:
        s = float(r["score"].max()) if len(r["score"]) else 0.0
        p = pat.setdefault(r["patient"], {"label": r["patient_label"], "score": 0.0})
        p["score"] = max(p["score"], s)
    y = np.array([v["label"] for v in pat.values()])
    s = np.array([v["score"] for v in pat.values()])
    return y, s


def youden_threshold(y, s):
    best, thr = -1, 0.5
    for t in np.unique(s):
        pred = s >= t
        sens = (pred & (y == 1)).sum() / max((y == 1).sum(), 1)
        spec = (~pred & (y == 0)).sum() / max((y == 0).sum(), 1)
        if sens + spec - 1 > best:
            best, thr = sens + spec - 1, t
    return float(thr)


def sens_spec(y, s, thr):
    pred = s >= thr
    return {"thr": thr,
            "sensitivity": float((pred & (y == 1)).sum() / max((y == 1).sum(), 1)),
            "specificity": float((~pred & (y == 0)).sum() / max((y == 0).sum(), 1))}


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--dataset", default=str(HERE / "datasets" / "bs80k_pct"))
    ap.add_argument("--data-root", default=str(HERE.parent))
    ap.add_argument("--match", choices=["iou", "center"], default="iou")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--dedup-iou", type=float, default=0.5)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--imgsz", type=int, default=576)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--augment", action="store_true", help="test-time augmentation de Ultralytics")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    weights = Path(args.weights)
    tag = f"eval_{args.match}" + ("_tta" if args.augment else "")
    out = Path(args.out) if args.out else weights.parent.parent / tag
    out.mkdir(parents=True, exist_ok=True)
    ds, data_root = Path(args.dataset), Path(args.data_root)

    # Las predicciones se guardan para reutilizarlas (paso A: puntaje por paciente, fusion)
    cache = weights.parent.parent / ("preds_tta.pkl" if args.augment else "preds.pkl")
    if cache.exists():
        recs = pickle.loads(cache.read_bytes())
    else:
        model = YOLO(str(weights))
        recs = {s: predict_split(model, s, data_root, ds, args) for s in ("val", "test")}
        cache.write_bytes(pickle.dumps(recs))

    # --- por captacion (umbral elegido en validacion)
    sv, tv, gv, _ = lesion_tables(recs["val"], args)
    st, tt, gt_, nimg = lesion_tables(recs["test"], args)
    thr = best_f1_threshold(sv, tv, gv)
    lesion_val = at_threshold(sv, tv, gv, thr)
    lesion_test = at_threshold(st, tt, gt_, thr)

    # --- FROC (prueba)
    froc_test, fpi, sens = froc(st, tt, gt_, nimg)

    # --- por paciente
    yv, pv = patient_scores(recs["val"])
    yt, pt = patient_scores(recs["test"])
    pthr = youden_threshold(yv, pv)
    auc = auc_score(yt, pt)
    ci = bootstrap_auc_ci(yt, pt)

    report = {
        "weights": str(weights), "match": args.match, "iou": args.iou if args.match == "iou" else None,
        "lesion_val_at_val_thr": lesion_val,
        "lesion_test_at_val_thr": lesion_test,
        "froc_test_sensitivity_at_fp_per_image": froc_test,
        "test_images": nimg, "test_lesions": gt_,
        "patient_test_auc": auc, "patient_test_auc_95ci": ci,
        "patient_test_at_val_youden": sens_spec(yt, pt, pthr),
        "patient_test_n": {"total": int(len(yt)), "abnormal": int(yt.sum()), "normal": int((yt == 0).sum())},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))

    # --- graficos
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].plot(fpi, sens)
    ax[0].set_xscale("log")
    ax[0].set_xlim(0.1, 10)
    ax[0].set_ylim(0, 1)
    ax[0].set_xlabel("Falsos positivos por imagen")
    ax[0].set_ylabel("Sensibilidad por captacion")
    ax[0].set_title(f"FROC (prueba, criterio {args.match})")
    ax[0].grid(alpha=.3)
    ts = np.unique(np.concatenate([[0, 1.01], pt]))
    tpr = [((pt >= t) & (yt == 1)).sum() / max(yt.sum(), 1) for t in ts]
    fpr = [((pt >= t) & (yt == 0)).sum() / max((yt == 0).sum(), 1) for t in ts]
    ax[1].plot(fpr, tpr)
    ax[1].plot([0, 1], [0, 1], "--", color="gray")
    ax[1].set_xlabel("1 - especificidad")
    ax[1].set_ylabel("Sensibilidad")
    ax[1].set_title(f"ROC por paciente (prueba) AUC={auc:.3f}")
    ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "froc_roc.png", dpi=130)

    lt = lesion_test
    print(f"\n== {weights}  (criterio: {args.match}{'@' + str(args.iou) if args.match == 'iou' else ''})")
    print(f"Por captacion (prueba, umbral {thr:.3f} elegido en val): "
          f"P={lt['precision']:.3f}  R={lt['recall']:.3f}  F1={lt['F1']:.3f}  (TP={lt['TP']} FP={lt['FP']} FN={lt['FN']})")
    print("FROC prueba (FP/imagen -> sensibilidad): " +
          "  ".join(f"{k}:{v:.3f}" for k, v in froc_test.items()))
    ss = report["patient_test_at_val_youden"]
    print(f"Por paciente (prueba, n={len(yt)}): AUC={auc:.3f} [IC95 {ci[0]:.3f}-{ci[1]:.3f}]  "
          f"Sens={ss['sensitivity']:.3f}  Esp={ss['specificity']:.3f}")
    print("Guardado en", out)


if __name__ == "__main__":
    main()
