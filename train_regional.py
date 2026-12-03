"""
Paso D: clasificador REGIONAL (normal vs. anormal por region anatomica).

Datos: recortes de BS-80K en DATA/temp (13 regiones x 2 vistas = 26 carpetas, 2925
pacientes). Los recortes son sub-imagenes exactas de wholeBodyANT/POST (verificado por
correlacion de plantilla = 1.0), asi que se usa EXACTAMENTE la misma division por
paciente que el detector (datasets/bs80k_pct/manifest.json).

Entrada de 3 canales por muestra (region r, vista v), como lee un medico nuclear:
  c0: la region
  c1: la region contralateral espejada (rodilla izq. vs der.); en regiones de linea
      media (craneo, columna, pelvis) la misma region espejada -> asimetria
  c2: la misma region en la otra vista (ANT <-> POST), espejada para alinear lados
Cada recorte se normaliza con los percentiles (p1-p99.5) del cuerpo COMPLETO del mismo
paciente y vista, para conservar la intensidad relativa al resto del esqueleto.

Modelo: EfficientNet-B0 (ImageNet) compartido + embedding de la region (26) -> 1 logit.

Salida: runs/<name>/regional_probs.npz con la probabilidad por paciente x region-vista
(val y test), que luego se fusiona con los detectores (fuse.py).

Uso:
  python train_regional.py
  python train_regional.py --max-steps 30 --epochs 1 --name reg_smoke   # prueba rapida
"""
import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(HERE / "weights" / "torch"))

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from evaluate import auc_score, bootstrap_auc_ci

PARTS = ["head", "vertbra", "pelvis", "shoL", "shoR", "elbowL", "elbowR",
         "chestL", "chestR", "kneeL", "kneeR", "ankleL", "ankleR"]
VIEWS = ["ANT", "POST"]
CONTRA = [PARTS.index(p[:-1] + {"L": "R", "R": "L"}[p[-1]]) if p[-1] in "LR" else i
          for i, p in enumerate(PARTS)]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ----------------------------------------------------------------- datos
def body_range(img, p_low=1.0, p_high=99.5):
    body = img[img > 0].astype(np.float32)
    if body.size < 100:
        return 0.0, 255.0
    lo, hi = np.percentile(body, [p_low, p_high])
    return float(lo), float(max(hi, lo + 1.0))


def build_cache(data_root: Path, ds: Path, S: int):
    f = ds / f"regional_cache_{S}.npz"
    if f.exists():
        d = np.load(f)
        return {k: d[k] for k in d.files}
    temp = data_root / "temp"
    lab = {}
    for p in PARTS:
        for v in VIEWS:
            r = p + v
            lab[r] = {ln.split()[0].rsplit(".", 1)[0]: int(ln.split()[1])
                      for ln in open(temp / r / f"{r}.txt") if len(ln.split()) >= 2}
    man = json.loads((ds / "manifest.json").read_text())
    split = {m["patient"]: m["split"] for m in man}
    plab = {m["patient"]: m["patient_label"] for m in man}
    ids = sorted(set(lab[PARTS[0] + "ANT"]) & set(split), key=int)
    X = np.zeros((len(ids), len(PARTS), 2, S, S), np.uint8)
    Y = np.zeros((len(ids), len(PARTS), 2), np.int64)
    for k, i in enumerate(ids):
        for vi, v in enumerate(VIEWS):
            lo, hi = body_range(cv2.imread(str(data_root / f"wholeBody{v}" / f"{i}.jpg"), cv2.IMREAD_GRAYSCALE))
            for pi, p in enumerate(PARTS):
                c = cv2.imread(str(temp / (p + v) / f"{i}.jpg"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
                c = np.clip((c - lo) / (hi - lo), 0, 1) * 255
                X[k, pi, vi] = cv2.resize(c, (S, S), interpolation=cv2.INTER_LINEAR).astype(np.uint8)
                Y[k, pi, vi] = lab[p + v][i]
        if k % 500 == 0:
            print(f"  cache {k}/{len(ids)}", flush=True)
    out = {"X": X, "Y": Y, "ids": np.array(ids), "split": np.array([split[i] for i in ids]),
           "patient_label": np.array([plab[i] for i in ids], np.int64)}
    np.savez(f, **out)
    return out


def make_batch(X, pidx, ridx, vidx):
    """Indices (paciente, region, vista) -> tensor uint8 (B,3,S,S) en CPU."""
    c0 = X[pidx, ridx, vidx]
    c1 = X[pidx, np.array(CONTRA)[ridx], vidx][..., ::-1]
    c2 = X[pidx, ridx, 1 - vidx][..., ::-1]
    return torch.from_numpy(np.ascontiguousarray(np.stack([c0, c1, c2], 1)))


def augment(x):
    """(B,3,S,S) en [0,1]; mismo desplazamiento geometrico en los 3 canales."""
    B, dev = x.shape[0], x.device
    r = lambda a: (torch.rand(B, device=dev) * 2 - 1) * a
    ang, sc, tx, ty = r(math.radians(5)), 1 + r(0.10), r(0.06), r(0.06)
    theta = torch.stack([torch.stack([torch.cos(ang) / sc, -torch.sin(ang) / sc, tx], 1),
                         torch.stack([torch.sin(ang) / sc, torch.cos(ang) / sc, ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False)
    c, b = (1 + r(0.15)).view(B, 1, 1, 1), r(0.08).view(B, 1, 1, 1)
    x = (x - 0.5) * c + 0.5 + b + torch.randn_like(x) * 0.02
    return x.clamp(0, 1)


def norm(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


# ----------------------------------------------------------------- modelo
class RegionNet(nn.Module):
    def __init__(self, n_regions=len(PARTS) * 2, emb=16):
        super().__init__()
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features, self.pool = m.features, nn.AdaptiveAvgPool2d(1)
        self.emb = nn.Embedding(n_regions, emb)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280 + emb, 1))

    def forward(self, x, rv):
        f = self.pool(self.features(x)).flatten(1)
        return self.head(torch.cat([f, self.emb(rv)], 1)).squeeze(1)


def all_samples(n):
    p, r, v = np.meshgrid(np.arange(n), np.arange(len(PARTS)), np.arange(2), indexing="ij")
    return p.ravel(), r.ravel(), v.ravel()


@torch.no_grad()
def predict(model, X, dev, batch=256):
    """Probabilidad para todas las (paciente, region, vista) -> (N, 13, 2)."""
    model.eval()
    p, r, v = all_samples(len(X))
    out = []
    for k in range(0, len(p), batch):
        sl = slice(k, k + batch)
        x = norm(make_batch(X, p[sl], r[sl], v[sl]).to(dev).float().div(255))
        rv = torch.from_numpy(r[sl] * 2 + v[sl]).to(dev)
        out.append(torch.sigmoid(model(x, rv)).cpu())
    return torch.cat(out).numpy().reshape(len(X), len(PARTS), 2)


def patient_auc(P, ypat):
    return auc_score(ypat, P.reshape(len(P), -1).max(1))


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--max-pos-weight", type=float, default=10.0)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--name", default="reg_effb0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dataset", default=str(HERE / "datasets" / "bs80k_pct"))
    ap.add_argument("--data-root", default=str(HERE.parent))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda"
    out = HERE / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)

    d = build_cache(Path(args.data_root), Path(args.dataset), args.size)
    S = {s: d["split"] == s for s in ("train", "val", "test")}
    Xtr, Ytr = d["X"][S["train"]], d["Y"][S["train"]]
    Xva, Yva, Pva = d["X"][S["val"]], d["Y"][S["val"]], d["patient_label"][S["val"]]
    ptr, rtr, vtr = all_samples(len(Xtr))
    ytr = Ytr[ptr, rtr, vtr]
    print(f"train {len(Xtr)} pacientes, {len(ytr)} recortes ({ytr.mean():.3f} anormal); "
          f"val {len(Xva)}; test {int(S['test'].sum())}", flush=True)

    torch.backends.cudnn.benchmark = True
    model = RegionNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    nb = math.ceil(len(ytr) / args.batch)
    total, warm = nb * args.epochs, nb // 2
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    pw = min(args.max_pos_weight, (1 - ytr.mean()) / ytr.mean())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=dev))
    print(f"pos_weight {pw:.1f}", flush=True)

    log = open(out / "log.csv", "w", newline="")
    wr = csv.writer(log)
    wr.writerow(["epoch", "train_loss", "val_region_auc", "val_patient_auc_max", "lr", "sec"])
    best, bad = -1.0, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, perm, losses = time.time(), rng.permutation(len(ytr)), []
        for k in range(nb):
            idx = perm[k * args.batch:(k + 1) * args.batch]
            x = make_batch(Xtr, ptr[idx], rtr[idx], vtr[idx]).to(dev, non_blocking=True).float().div(255)
            x = norm(augment(x))
            rv = torch.from_numpy(rtr[idx] * 2 + vtr[idx]).to(dev)
            yb = torch.from_numpy(ytr[idx]).float().to(dev)
            loss = lossf(model(x, rv), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
            if k % 200 == 0:
                print(f"  ep{ep} {k}/{nb} loss {np.mean(losses[-200:]):.4f}  ({time.time() - t0:.0f}s)", flush=True)
            if args.max_steps and k >= args.max_steps:
                break
        Pv = predict(model, Xva, dev)
        rauc = auc_score(Yva.ravel(), Pv.ravel())
        pauc = patient_auc(Pv, Pva)
        sec = time.time() - t0
        wr.writerow([ep, f"{np.mean(losses):.4f}", f"{rauc:.4f}", f"{pauc:.4f}", f"{opt.param_groups[0]['lr']:.2e}", f"{sec:.0f}"])
        log.flush()
        print(f"epoca {ep}: loss {np.mean(losses):.4f}  val AUC region {rauc:.4f}  "
              f"val AUC paciente(max) {pauc:.4f}  ({sec:.0f}s)", flush=True)
        if rauc > best:
            best, bad = rauc, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print("Parada temprana")
                break
        if args.max_steps:
            break

    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    res, probs = {"best_val_region_auc": best}, {}
    for s in ("val", "test"):
        P = predict(model, d["X"][S[s]], dev)
        Y, yp = d["Y"][S[s]], d["patient_label"][S[s]]
        probs.update({f"{s}_ids": d["ids"][S[s]], f"{s}_P": P, f"{s}_Y": Y, f"{s}_ypat": yp})
        res[f"{s}_region_auc"] = auc_score(Y.ravel(), P.ravel())
        res[f"{s}_patient_auc_max"] = patient_auc(P, yp)
        if s == "test":
            res["test_patient_auc_max_95ci"] = list(bootstrap_auc_ci(yp, P.reshape(len(P), -1).max(1)))
            res["test_region_auc_by_part"] = {
                p: auc_score(Y[:, i].ravel(), P[:, i].ravel()) if 0 < Y[:, i].sum() < Y[:, i].size else None
                for i, p in enumerate(PARTS)}
    np.savez(out / "regional_probs.npz", **probs)
    (out / "report.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
