# BoneScan-AI

**Deep Learning for Automated Localization of Abnormal Bone Uptake in Whole-Body Scintigraphy**
Proyecto de titulación, Yachay Tech.

BoneScan-AI es un software de **apoyo al diagnóstico** para medicina nuclear. Recibe la gammagrafía ósea de cuerpo entero de un paciente (99mTc-MDP, vistas anterior y posterior) y devuelve:

- la probabilidad de que el estudio tenga captación ósea anormal,
- la decisión NORMAL o ANORMAL, con un umbral fijado en validación,
- las lesiones sospechosas marcadas con cajas en ambas vistas.

> Herramienta académica de apoyo. **No reemplaza** la interpretación del médico especialista.

![app de escritorio](capturas/app_escritorio_paciente12.png)

## Aplicación de escritorio para Windows (sin instalar nada)

`BoneScanAI_App/BoneScanAI.exe` es un solo archivo (~94 MB) que se abre con doble clic. No necesita Python, GPU ni internet; tarda unos 10 s en abrir.

1. **Cargar ANT…** y **Cargar POST…** aceptan JPG, PNG, BMP, TIFF o DICOM (`.dcm`) de cualquier tamaño. La imagen se recorta al cuerpo, se completa a la proporción 1:4 y se ajusta a **256 × 1024 px**, sin deformarla.
2. Pulsa **Analizar**. En unos 0.2 s en CPU muestra la probabilidad, la decisión y las lesiones sospechosas marcadas.
3. **Guardar informe (PNG)** genera una imagen con el resultado completo.

La app usa los mismos modelos convertidos a **ONNX** (carpeta `desktop/models/`). En los 487 pacientes de prueba da exactamente las mismas decisiones que la versión en PyTorch (AUC 0.889). Para reconstruir el `.exe`:

```powershell
cd desktop
pip install -r requirements-desktop.txt
.\build_exe.ps1
```

## Uso con Python (no necesita la base de datos)

```bash
git clone https://github.com/alebaquero8/BoneScan-AI.git && cd BoneScan-AI
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt  # ver requirements.txt para la version con GPU
```

**Demo web:**
```bash
python app.py                    # abre http://127.0.0.1:7860
```

**Línea de comandos:**
```bash
python predict.py --ant ejemplos/12_ANT.jpg --post ejemplos/12_POST.jpg --out resultado.png
python predict.py --ant a.jpg --post p.jpg --device cpu     # sin GPU
```

Los modelos entrenados están en `models/` (unos 11 MB en total). Las imágenes de `ejemplos/` son 3 pacientes del conjunto de **prueba** de BS-80K, que el modelo nunca vio al entrenar.

## Cómo funciona

1. **Preprocesamiento:** normalización de intensidad por percentiles (p1–p99.5) sobre los píxeles del cuerpo.
2. **Formato "fold":** la imagen de 256×1024 se reordena en 512×576, con la mitad superior y la inferior lado a lado. Así YOLO trabaja a resolución nativa en una GPU de 4 GB.
3. **Detección de lesiones:** dos detectores **YOLO26n** (Ultralytics). Uno se entrenó desde cero (pesos aleatorios) y el otro desde pesos COCO (transfer learning).
4. **Puntaje del paciente:** se calculan características por detector y por vista (máximo, media del top 3, noisy-OR y conteos). Una regresión logística ajustada en validación las combina en la probabilidad final.

## Resultados (conjunto de prueba: 487 pacientes, 211 anormales)

| Modelo | AUC paciente (IC 95%) | Accuracy | Sens. | Esp. |
|---|---|---|---|---|
| YOLO26n desde cero | 0.874 (0.842–0.905) | 0.79 | 0.78 | 0.79 |
| YOLO26n pesos COCO | 0.874 | 0.80 | 0.75 | 0.83 |
| **Fusión de ambos detectores (modelo de la app)** | **0.889 (0.859–0.918)** | **0.834** | 0.72 | 0.92 |
| EfficientNet-B0, CNN de estudio completo | 0.821 | 0.75 | 0.58 | 0.89 |
| Swin-T, transformer de estudio completo | 0.836 | 0.76 | 0.64 | 0.85 |
| Detectores + clasificador regional | 0.895 (0.866–0.923) | 0.82 | 0.72 | 0.90 |

- **Lesiones** (detector COCO, umbral elegido en validación): F1 0.62 si el centro de la predicción cae dentro de la lesión, F1 0.52 si se exige IoU ≥ 0.5. Con el criterio del centro, encuentra el 70% de las lesiones con 1 falso positivo por imagen.
- **Clasificador regional** (13 regiones anatómicas × 2 vistas): AUC por región de **0.938**.

## Reproducir el entrenamiento (sí necesita la base de datos)

Primero hay que descargar **BS-80K** (base pública) y colocar `wholeBodyANT/`, `wholeBodyPOST/` y `temp/` en la carpeta padre del repositorio.

**Opción 1, notebook:** [`entrenamiento_BoneScanAI.ipynb`](entrenamiento_BoneScanAI.ipynb) contiene todo el proceso por secciones. Cada celda explica qué hace y qué errores o cambios hubo, y los resultados ya están ejecutados.

- **Sin la base y sin GPU:** el repositorio incluye los resultados del entrenamiento (`runs/`, unos 12 MB) y la división por paciente (`datasets/bs80k_pct/manifest.json`). Con eso, el notebook corre completo en menos de un minuto y regenera todas las tablas.
- **En Google Colab:** sube la carpeta `BoneScan-AI` completa a Google Drive, abre el notebook desde ahí y activa la GPU T4. La primera celda instala `ultralytics`, conecta Drive y entra a la carpeta.
- **Para entrenar todo de nuevo:** pon `ENTRENAR_DE_CERO = True` en la primera celda de código. La base puede estar junto a la carpeta del repositorio, en la ruta que se escriba en `BS80K` o, en Colab, en Drive como `BS-80K.zip`. Lo nuevo se guarda en `runs_nuevo/` y `models_nuevo/`, sin tocar los modelos originales. Si Colab se desconecta, los YOLO siguen desde la última época guardada.

**Opción 2, scripts:**

```bash
python prepare_dataset.py                               # division por paciente 70/15/15, semilla 42
python train.py --name scratch_pct --cache disk --workers 2              # YOLO desde cero
python train.py --arch yolo26n.pt --name coco_pct --cache disk --workers 2  # YOLO con pesos COCO
python evaluate.py --weights runs/scratch_pct/weights/best.pt --match center
python evaluate.py --weights runs/coco_pct/weights/best.pt --match center
python patient_score.py                                 # fusion de detectores (paso A)
python train_classifier.py --arch efficientnet_b0       # CNN (paso B)
python train_classifier.py --arch swin_t --lr 1e-4 --wd 0.05   # transformer (paso C)
python train_regional.py                                # clasificador regional (paso D)
python fuse.py                                          # tabla comparativa (paso E)
python export_models.py                                 # copia los modelos finales a models/
```

Hardware usado: Intel i5-11300H, 16 GB de RAM y NVIDIA GTX 1650 de 4 GB. Cada YOLO tardó unas 5 h, Swin-T unas 2.7 h y el clasificador regional unos 25 min.

## Estructura

| Archivo | Para qué sirve |
|---|---|
| `entrenamiento_BoneScanAI.ipynb` | Todo el entrenamiento y la evaluación en un notebook |
| `app.py`, `predict.py` | Demo web e inferencia (lo que usa el usuario final) |
| `desktop/` | App de escritorio (`BoneScanAI.py`, núcleo ONNX `bonescan_core.py`, `build_exe.ps1` y `BoneScanAI_onefile.spec`) |
| `models/` | Pesos entrenados y fusión (`.pt` y `.joblib`) |
| `runs/`, `datasets/bs80k_pct/` | Resultados del entrenamiento y división por paciente (para el notebook) |
| `prepare_dataset.py`, `fold.py` | Preparación de datos y formato fold |
| `train.py`, `train_classifier.py`, `train_regional.py` | Entrenamiento |
| `evaluate.py`, `patient_score.py`, `fuse.py` | Evaluación clínica y fusión |
| `ejemplos/`, `capturas/` | Imágenes de ejemplo y capturas de la app |
