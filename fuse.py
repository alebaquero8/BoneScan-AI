"""
Fusion a nivel de paciente: caracteristicas de los detectores YOLO (paso A) +
probabilidades de los clasificadores de estudio completo (pasos B y C).

Todo se ajusta SOLO en validacion (regresion logistica, umbral de max. accuracy con
validacion cruzada 5-fold en val) y se evalua una unica vez en prueba.

Uso:
  python fuse.py
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import auc_score, bootstrap_auc_ci
from patient_score import best_acc_threshold, build

HERE = Path(__file__).resolve().parent
DET = ["scratch_pct", "coco_pct"]
CLS = {"effb0": "efficientnet_b0", "swin": "swin_t"}


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def cls_probs(arch, split, ids):
    d = np.load(HERE / "runs" / f"cls_{arch}" / "probs.npz")
    m = dict(zip(d[f"{split}_ids"].astype(str), d[f"{split}_p"]))
    return np.array([m[str(i)] for i in ids])


def regional_feats(split, ids, run="reg_effb0"):
    """Caracteristicas del clasificador regional (paso D) por paciente; mask = tiene recortes."""
    d = np.load(HERE / "runs" / run / "regional_probs.npz")
    m = {str(i): P for i, P in zip(d[f"{split}_ids"], d[f"{split}_P"])}
    F, mask = [], []
    for i in ids:
        P = m.get(str(i))
        mask.append(P is not None)
        if P is None:
            F.append(np.zeros(5))
            continue
        s = np.sort(P.ravel())[::-1]
        noisy_or = 1 - np.prod(1 - np.clip(s, 0, 0.999))
        F.append([logit(s[0]), logit(s[:3]).mean(), logit(noisy_or), (s > 0.5).sum(), s.sum()])
    return np.array(F, float), np.array(mask)


def features(split, det, cls, reg=False):
    ids, y, X, _, _ = build(split, DET, False)
    cols = [X] if det else []
    for c in cls:
        cols.append(logit(cls_probs(CLS[c], split, ids))[:, None])
    mask = np.ones(len(y), bool)
    if reg:
        R, mask = regional_feats(split, ids)
        cols.append(R)
    return y, np.hstack(cols), mask


def fit_predict(Xv, yv, Xt, C):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    sv = cross_val_predict(clf, Xv, yv, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                           method="predict_proba")[:, 1]
    clf.fit(Xv, yv)
    return sv, clf.predict_proba(Xt)[:, 1]


def evaluate(name, det, cls, reg=False, C=0.5):
    """Con reg=True: pacientes con recortes usan el modelo fusionado; los 'sin recortes'
    (no incluidos en temp/) usan el mismo modelo sin las caracteristicas regionales."""
    yv, Xv, mv = features("val", det, cls, reg)
    yt, Xt, mt = features("test", det, cls, reg)
    if reg and Xv.shape[1] == 5:  # regional solo: solo pacientes con recortes
        yv, Xv, yt, Xt = yv[mv], Xv[mv], yt[mt], Xt[mt]
        sv, st = fit_predict(Xv, yv, Xt, C)
    elif reg:
        sv, st = np.zeros(len(yv)), np.zeros(len(yt))
        sv[mv], st[mt] = fit_predict(Xv[mv], yv[mv], Xt[mt], C)
        sv0, st0 = fit_predict(Xv[:, :-5], yv, Xt[:, :-5], C)
        sv[~mv], st[~mt] = sv0[~mv], st0[~mt]
    else:
        sv, st = fit_predict(Xv, yv, Xt, C)
    thr = best_acc_threshold(yv, sv)
    pred = st >= thr
    lo, hi = bootstrap_auc_ci(yt, st)
    return {"method": name, "auc": auc_score(yt, st), "auc_ci": [lo, hi], "thr": thr,
            "accuracy": float((pred == yt).mean()),
            "sensitivity": float(pred[yt == 1].mean()),
            "specificity": float((~pred)[yt == 0].mean()), "n_test": int(len(yt)),
            "n_test_pos": int(yt.sum())}


def main():
    combos = [
        ("detectores (logreg, paso A)", True, []),
        ("EfficientNet-B0 solo", False, ["effb0"]),
        ("Swin-T solo", False, ["swin"]),
        ("EffB0 + Swin-T", False, ["effb0", "swin"]),
        ("detectores + EffB0", True, ["effb0"]),
        ("detectores + Swin-T", True, ["swin"]),
        ("detectores + EffB0 + Swin-T", True, ["effb0", "swin"]),
        ("Regional solo (paso D)", False, [], True),
        ("detectores + Regional (paso E)", True, [], True),
        ("detectores + Swin-T + Regional", True, ["swin"], True),
        ("detectores + EffB0 + Swin-T + Regional", True, ["effb0", "swin"], True),
    ]
    rows = [evaluate(*c) for c in combos]
    out = HERE / "runs" / "fusion.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"{'metodo':32s} {'AUC':>6s} {'IC95':>13s} {'Acc':>6s} {'Sens':>6s} {'Esp':>6s}")
    for r in rows:
        print(f"{r['method']:32s} {r['auc']:6.3f} {r['auc_ci'][0]:.3f}-{r['auc_ci'][1]:.3f} "
              f"{r['accuracy']:6.3f} {r['sensitivity']:6.3f} {r['specificity']:6.3f}")
    print(f"\nPrueba: {rows[0]['n_test']} pacientes ({rows[0]['n_test_pos']} anormales). Guardado en {out}")


if __name__ == "__main__":
    main()
