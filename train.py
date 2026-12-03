"""
Entrena YOLO sobre BS-80K (ANT + POST).

  --arch yolo26n.yaml  -> DESDE CERO: arquitectura con pesos aleatorios (pretrained=False)
  --arch yolo26n.pt    -> TRANSFER LEARNING: parte de los pesos preentrenados en COCO

Uso:
  python train.py --name scratch_pct                         # desde cero
  python train.py --arch yolo26n.pt --name coco_pct          # preentrenado COCO
  python train.py --epochs 1 --fraction 0.05 --name smoke    # prueba rapida
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent


def build_model(arch: str) -> YOLO:
    try:
        if arch.endswith(".pt") and not Path(arch).is_absolute():
            arch = str(HERE / arch)  # los pesos se descargan/guardan junto al codigo (D:)
        return YOLO(arch)  # .yaml => arquitectura sin pesos; .pt => pesos preentrenados
    except Exception as e:  # versiones de ultralytics sin YOLO26
        print(f"No se pudo crear {arch} ({e}); usando yolo11n.yaml")
        return YOLO("yolo11n.yaml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "datasets" / "bs80k_pct" / "data.yaml"))
    ap.add_argument("--arch", default="yolo26n.yaml")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=576)   # layout fold 512x576 = resolucion nativa
    ap.add_argument("--batch", type=int, default=8)     # GTX 1650 (4 GB)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="scratch_pct")
    ap.add_argument("--cache", default="ram", help="ram | disk | False")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if args.resume:
        last = HERE / "runs" / args.name / "weights" / "last.pt"
        YOLO(str(last)).train(resume=True)
        return

    model = build_model(args.arch)
    model.train(
        data=args.data,
        pretrained=args.arch.endswith(".pt"),  # .yaml = desde cero; .pt = pesos COCO
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        fraction=args.fraction,
        workers=args.workers,
        project=str(HERE / "runs"),
        name=args.name,
        exist_ok=True,
        seed=42,
        deterministic=True,
        patience=40,
        cos_lr=True,
        close_mosaic=15,
        # Aumentos seguros para gammagrafia (sin volteos: la lateralidad importa)
        fliplr=0.0,
        flipud=0.0,
        degrees=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.3,
        translate=0.1,
        scale=0.3,
        mosaic=1.0,
        mixup=0.0,
        plots=True,
        cache=args.cache,
    )

    best = HERE / "runs" / args.name / "weights" / "best.pt"
    if best.exists():
        m = YOLO(str(best))
        res = m.val(data=args.data, split="test", imgsz=args.imgsz, batch=args.batch,
                    project=str(HERE / "runs"), name=f"{args.name}_test", exist_ok=True)
        print("TEST  mAP50=%.4f  mAP50-95=%.4f  P=%.4f  R=%.4f" % (
            res.box.map50, res.box.map, res.box.mp, res.box.mr))


if __name__ == "__main__":
    main()
