"""
Exporta los modelos finales a models/ para que la inferencia NO necesite la base de datos.

  models/yolo26n_scratch.pt     detector YOLO26n entrenado desde cero
  models/yolo26n_coco.pt        detector YOLO26n con transfer learning (COCO)
  models/patient_fusion.joblib  regresion logistica que combina ambos detectores
                                (paso A, ajustada en validacion) + umbrales

Se ejecuta UNA vez en la computadora de entrenamiento (necesita runs/*/preds.pkl).
  python export_models.py
"""
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from patient_score import best_acc_threshold, build

HERE = Path(__file__).resolve().parent
OUT = HERE / "models"
RUNS = ["scratch_pct", "coco_pct"]


def main():
    OUT.mkdir(exist_ok=True)
    shutil.copy2(HERE / "runs" / "scratch_pct" / "weights" / "best.pt", OUT / "yolo26n_scratch.pt")
    shutil.copy2(HERE / "runs" / "coco_pct" / "weights" / "best.pt", OUT / "yolo26n_coco.pt")

    _, yv, Xv, _, _ = build("val", RUNS, False)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
    sv = cross_val_predict(clf, Xv, yv, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                           method="predict_proba")[:, 1]
    clf.fit(Xv, yv)
    thr = best_acc_threshold(yv, sv)
    lesion_thr = json.loads((HERE / "runs" / "coco_pct" / "eval_center" / "report.json").read_text())[
        "lesion_val_at_val_thr"]["thr"]
    joblib.dump({"model": clf, "patient_threshold": float(thr), "lesion_threshold": float(lesion_thr),
                 "detectors": ["yolo26n_scratch.pt", "yolo26n_coco.pt"],
                 "features": "por detector y vista (ANT, POST): max, media top3, noisy-OR, n>0.1, n>0.25, n>0.5"},
                OUT / "patient_fusion.joblib")
    print(f"Guardado en {OUT}: umbral paciente {thr:.3f}, umbral lesion {lesion_thr:.3f}")


if __name__ == "__main__":
    main()
