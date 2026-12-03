"""
Paso A: mejor puntaje por paciente a partir de los detectores ya entrenados.
No reentrena YOLO: usa las predicciones guardadas por evaluate.py (preds.pkl).

Metodos comparados (todos se ajustan SOLO con validacion y se evaluan en prueba):
  max        : confianza maxima de ambas vistas (linea base de evaluate.py)
  noisy_or   : 1 - prod(1 - s) sobre todas las detecciones (acumula evidencia)
  top3       : media de las 3 confianzas mas altas
  ensemble   : promedio del 'max' de varios detectores
  logreg     : regresion logistica sobre caracteristicas por vista y por modelo
               (max, top3, noisy-OR, n de detecciones > 0.1 / 0.25 / 0.5)

Accuracy, sensibilidad y especificidad usan el umbral que maximiza la accuracy en
validacion (para logreg, con predicciones de validacion cruzada en val).

Uso:
  python patient_score.py --runs scratch_pct coco_pct
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import auc_score, bootstrap_auc_ci

HERE = Path(__file__).resolve().parent
VIEWS = ("ANT", "POST")


def load(run, tta=False):
    return pickle.loads((HERE / "runs" / run / ("preds_tta.pkl" if tta else "preds.pkl")).read_bytes())


def per_patient(records):
    """{patient: {'label': y, 'ANT': scores, 'POST': scores}}"""
    out = {}
    for r in records:
        p = out.setdefault(r["patient"], {"label": r["patient_label"]})
        p[r["view"]] = np.sort(r["score"])[::-1]
    return out


def view_feats(s):
    s = s if s is not None else np.zeros(0)
    top = np.pad(s[:3], (0, max(0, 3 - len(s[:3]))))
    return [s.max() if len(s) else 0.0, top.mean(), 1 - np.prod(1 - s),
            (s > 0.1).sum(), (s > 0.25).sum(), (s > 0.5).sum()]


def build(split, runs, tta):
    pats = [per_patient(load(r, tta)[split]) for r in runs]
    ids = sorted(pats[0], key=int)
    y = np.array([pats[0][i]["label"] for i in ids])
    X, simple = [], {"max": [], "noisy_or": [], "top3": []}
    for i in ids:
        row = []
        for p in pats:
            for v in VIEWS:
                row += view_feats(p[i].get(v))
        X.append(row)
        p0 = pats[0][i]
        allsc = np.sort(np.concatenate([p0.get(v, np.zeros(0)) for v in VIEWS]))[::-1]
        simple["max"].append(allsc.max() if len(allsc) else 0.0)
        simple["noisy_or"].append(1 - np.prod(1 - allsc))
        simple["top3"].append(np.pad(allsc[:3], (0, max(0, 3 - len(allsc[:3])))).mean())
    ens = np.mean([[max((p[i].get(v, np.zeros(1)).max() if len(p[i].get(v, [])) else 0.0) for v in VIEWS)
                    for i in ids] for p in pats], axis=0)
    return ids, y, np.array(X, float), {k: np.array(v) for k, v in simple.items()}, ens


def best_acc_threshold(y, s):
    cand = np.unique(s)
    accs = [((s >= t) == y).mean() for t in cand]
    return float(cand[int(np.argmax(accs))])


def summarize(name, yv, sv, yt, st):
    thr = best_acc_threshold(yv, sv)
    pred = st >= thr
    auc = auc_score(yt, st)
    lo, hi = bootstrap_auc_ci(yt, st)
    return {"method": name, "auc": auc, "auc_ci": [lo, hi], "thr": thr,
            "accuracy": float((pred == yt).mean()),
            "sensitivity": float(pred[yt == 1].mean()), "specificity": float((~pred)[yt == 0].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["scratch_pct", "coco_pct"])
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--out", default=str(HERE / "runs" / "patient_scores.json"))
    args = ap.parse_args()

    rows = []
    for run in args.runs:  # metodos simples por detector
        _, yv, _, sv, _ = build("val", [run], args.tta)
        _, yt, _, st, _ = build("test", [run], args.tta)
        for k in sv:
            rows.append(summarize(f"{run}:{k}", yv, sv[k], yt, st[k]))

    _, yv, Xv, _, ev = build("val", args.runs, args.tta)
    _, yt, Xt, _, et = build("test", args.runs, args.tta)
    if len(args.runs) > 1:
        rows.append(summarize("ensemble:max", yv, ev, yt, et))

    for runs in [[r] for r in args.runs] + ([args.runs] if len(args.runs) > 1 else []):
        _, yv_, Xv_, _, _ = build("val", runs, args.tta)
        _, yt_, Xt_, _, _ = build("test", runs, args.tta)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        sv_cv = cross_val_predict(clf, Xv_, yv_, cv=cv, method="predict_proba")[:, 1]
        clf.fit(Xv_, yv_)
        st_ = clf.predict_proba(Xt_)[:, 1]
        thr = best_acc_threshold(yv_, sv_cv)
        pred = st_ >= thr
        lo, hi = bootstrap_auc_ci(yt_, st_)
        rows.append({"method": f"logreg[{'+'.join(runs)}]", "auc": auc_score(yt_, st_), "auc_ci": [lo, hi],
                     "thr": thr, "accuracy": float((pred == yt_).mean()),
                     "sensitivity": float(pred[yt_ == 1].mean()),
                     "specificity": float((~pred)[yt_ == 0].mean())})

    Path(args.out).write_text(json.dumps(rows, indent=2))
    print(f"{'metodo':42s} {'AUC':>6s} {'IC95':>13s} {'Acc':>6s} {'Sens':>6s} {'Esp':>6s}")
    for r in rows:
        print(f"{r['method']:42s} {r['auc']:6.3f} {r['auc_ci'][0]:.3f}-{r['auc_ci'][1]:.3f} "
              f"{r['accuracy']:6.3f} {r['sensitivity']:6.3f} {r['specificity']:6.3f}")
    print(f"\nPrueba: {len(yt)} pacientes ({int(yt.sum())} anormales). Guardado en {args.out}")


if __name__ == "__main__":
    main()
