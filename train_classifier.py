"""
Paso B/C: clasificador del ESTUDIO COMPLETO (normal vs. anormal por paciente).

Entrada: vista anterior y posterior lado a lado (1024 x 512, normalizacion por
percentiles), reescaladas a --height x --width. Etiqueta: la oficial de BS-80K
(paciente anormal si cualquiera de las dos vistas es anormal). Usa EXACTAMENTE la
misma division por paciente que el detector (datasets/bs80k_pct/manifest.json).

Transfer learning: red preentrenada en ImageNet (torchvision); se reemplaza la
ultima capa por una salida binaria y se ajusta toda la red.
  --arch efficientnet_b0 | resnet50 | convnext_tiny   (CNN, paso B)
  --arch swin_t                                       (transformer, paso C)

Aumentos (en GPU): pequenas rotaciones/escalas/traslaciones, brillo/contraste,
ruido y volteo horizontal. El volteo es valido AQUI porque la etiqueta es
"estudio anormal si/no" (no depende del lado); el detector no lo usa.

Uso:
  python train_classifier.py --arch efficientnet_b0
  python train_classifier.py --arch swin_t --batch 4 --accum 6
"""
import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(HERE / "weights" / "torch"))  # pesos en D:

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from evaluate import auc_score, bootstrap_auc_ci
from prepare_dataset import VIEWS, percentile_norm

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ----------------------------------------------------------------- datos
def build_cache(data_root: Path, ds: Path, H: int, W: int):
    f = ds / f"cls_cache_{H}x{W}.npz"
    if f.exists():
        d = np.load(f)
        return {k: d[k] for k in d.files}
    man = json.loads((ds / "manifest.json").read_text())
    pats = {}
    for m in man:
        pats.setdefault(m["patient"], {"split": m["split"], "label": m["patient_label"]})
    ids = sorted(pats, key=int)
    X = np.zeros((len(ids), H, W), np.uint8)
    for k, i in enumerate(ids):
        views = [percentile_norm(cv2.imread(str(data_root / d / f"{i}.jpg"), cv2.IMREAD_GRAYSCALE))
                 for d, _ in VIEWS.values()]  # ANT, POST
        X[k] = cv2.resize(np.concatenate(views, axis=1), (W, H), interpolation=cv2.INTER_AREA)
        if k % 500 == 0:
            print(f"  cache {k}/{len(ids)}")
    out = {"X": X, "ids": np.array(ids), "y": np.array([pats[i]["label"] for i in ids], np.int64),
           "split": np.array([pats[i]["split"] for i in ids])}
    np.savez(f, **out)
    return out


def to_input(xb: torch.Tensor) -> torch.Tensor:
    """uint8 (B,H,W) -> float normalizado (B,3,H,W)."""
    x = xb.float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def augment(xb: torch.Tensor) -> torch.Tensor:
    """Aumentos en GPU sobre (B,H,W) en [0,1]."""
    B, dev = xb.shape[0], xb.device
    x = xb.unsqueeze(1)
    r = lambda a: (torch.rand(B, device=dev) * 2 - 1) * a
    ang, sc, tx, ty = r(math.radians(3)), 1 + r(0.08), r(0.04), r(0.03)
    theta = torch.stack([torch.stack([torch.cos(ang) / sc, -torch.sin(ang) / sc, tx], 1),
                         torch.stack([torch.sin(ang) / sc, torch.cos(ang) / sc, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")
    flip = torch.rand(B, device=dev) < 0.5
    x = torch.where(flip.view(B, 1, 1, 1), x.flip(-1), x)
    c, b = (1 + r(0.15)).view(B, 1, 1, 1), r(0.08).view(B, 1, 1, 1)
    x = (x - 0.5) * c + 0.5 + b
    x = x + torch.randn_like(x) * 0.02
    return x.clamp(0, 1).squeeze(1)


# ----------------------------------------------------------------- modelo
def build_model(arch: str) -> nn.Module:
    if arch == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    elif arch == "resnet50":
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, 1))
    elif arch == "convnext_tiny":
        m = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, 1)
    elif arch == "swin_t":
        m = tvm.swin_t(weights=tvm.Swin_T_Weights.IMAGENET1K_V1)
        m.head = nn.Linear(m.head.in_features, 1)
    else:
        raise ValueError(arch)
    return m


@torch.no_grad()
def predict(model, X, dev, batch, amp):
    model.eval()
    out = []
    for k in range(0, len(X), batch):
        xb = torch.from_numpy(X[k:k + batch]).to(dev)
        x = to_input(xb)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            p = (torch.sigmoid(model(x)) + torch.sigmoid(model(x.flip(-1)))) / 2  # TTA: volteo
        out.append(p.float().squeeze(1).cpu())
    return torch.cat(out).numpy()


def best_acc_threshold(y, s):
    cand = np.unique(s)
    return float(cand[int(np.argmax([((s >= t) == y).mean() for t in cand]))])


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=6, help="acumulacion de gradiente (lote efectivo = batch x accum)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--amp", action="store_true", help="precision mixta fp16 (en GTX 16xx dio NaN con ConvNeXt; usar fp32)")
    ap.add_argument("--max-steps", type=int, default=0, help="solo para pruebas rapidas")
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dataset", default=str(HERE / "datasets" / "bs80k_pct"))
    ap.add_argument("--data-root", default=str(HERE.parent))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda"
    out = HERE / "runs" / (args.name or f"cls_{args.arch}")
    out.mkdir(parents=True, exist_ok=True)

    d = build_cache(Path(args.data_root), Path(args.dataset), args.height, args.width)
    S = {s: d["split"] == s for s in ("train", "val", "test")}
    Xtr, ytr = d["X"][S["train"]], d["y"][S["train"]]
    Xva, yva = d["X"][S["val"]], d["y"][S["val"]]
    Xte, yte = d["X"][S["test"]], d["y"][S["test"]]
    print(f"train {len(ytr)} ({ytr.mean():.2f} anormal)  val {len(yva)}  test {len(yte)}")

    torch.backends.cudnn.benchmark = True
    model = build_model(args.arch).to(dev)  # sin channels_last: en la GTX 1650 era ~10x mas lento
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = math.ceil(len(ytr) / (args.batch * args.accum))
    total = steps_per_epoch * args.epochs
    warm = steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    pos_weight = torch.tensor([(1 - ytr.mean()) / ytr.mean()], device=dev)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    log = open(out / "log.csv", "w", newline="")
    wr = csv.writer(log)
    wr.writerow(["epoch", "train_loss", "val_auc", "val_acc", "lr", "sec"])
    best, bad = -1.0, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, perm, losses = time.time(), np.random.permutation(len(ytr)), []
        opt.zero_grad(set_to_none=True)
        nb = math.ceil(len(perm) / args.batch)
        for k in range(nb):
            idx = perm[k * args.batch:(k + 1) * args.batch]
            xb = torch.from_numpy(Xtr[idx]).to(dev, non_blocking=True)
            yb = torch.from_numpy(ytr[idx]).float().to(dev)
            x = augment(xb.float().div(255))
            x = ((x.unsqueeze(1).repeat(1, 3, 1, 1) - MEAN.to(dev)) / STD.to(dev))
            with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
                loss = lossf(model(x).squeeze(1), yb) / args.accum
            scaler.scale(loss).backward()
            if (k + 1) % args.accum == 0 or k + 1 == nb:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            losses.append(loss.item() * args.accum)
            if k % 50 == 0:
                print(f"  ep{ep} {k}/{nb} loss {np.mean(losses[-50:]):.4f}", flush=True)
            if args.max_steps and k >= args.max_steps:
                break
        pv = predict(model, Xva, dev, args.batch * 2, args.amp)
        vauc = auc_score(yva, pv)
        vacc = ((pv >= best_acc_threshold(yva, pv)) == yva).mean()
        sec = time.time() - t0
        wr.writerow([ep, f"{np.mean(losses):.4f}", f"{vauc:.4f}", f"{vacc:.4f}", f"{opt.param_groups[0]['lr']:.2e}", f"{sec:.0f}"])
        log.flush()
        print(f"epoca {ep}: loss {np.mean(losses):.4f}  val AUC {vauc:.4f}  val acc {vacc:.4f}  ({sec:.0f}s)", flush=True)
        if not np.isfinite(np.mean(losses)):
            print("Perdida NaN: detener (probar sin --amp)")
            break
        if vauc > best:
            best, bad = vauc, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print("Parada temprana")
                break
        if args.max_steps:
            break

    # ---------------- evaluacion final con el mejor modelo
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    pv = predict(model, Xva, dev, args.batch * 2, args.amp)
    pt = predict(model, Xte, dev, args.batch * 2, args.amp)
    thr = best_acc_threshold(yva, pv)
    pred = pt >= thr
    lo, hi = bootstrap_auc_ci(yte, pt)
    rep = {"arch": args.arch, "input": [args.height, args.width], "best_val_auc": best,
           "test_auc": auc_score(yte, pt), "test_auc_95ci": [lo, hi], "thr_from_val": thr,
           "test_accuracy": float((pred == yte).mean()),
           "test_sensitivity": float(pred[yte == 1].mean()),
           "test_specificity": float((~pred)[yte == 0].mean())}
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    np.savez(out / "probs.npz", val_ids=d["ids"][S["val"]], val_y=yva, val_p=pv,
             test_ids=d["ids"][S["test"]], test_y=yte, test_p=pt)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
