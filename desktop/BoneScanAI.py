"""
BoneScan-AI: aplicacion de escritorio (Windows) para analizar gammagrafias oseas
de cuerpo entero. No necesita Python ni internet una vez empaquetada (.exe).

  python BoneScanAI.py                 -> abre la ventana
  python BoneScanAI.py --selftest x.json -> analiza los ejemplos y guarda el resultado (pruebas)
"""
import datetime as dt
import json
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from bonescan_core import BoneScanCore, draw, prepare_view, resource_dir

APP = "BoneScan-AI"
NAVY, RED, GREEN, BG, CARD, MUTED = "#1F2A5C", "#C0392B", "#1E8449", "#F3F5F9", "#FFFFFF", "#5F6B7A"
FILETYPES = [("Gammagrafias", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.dcm"), ("DICOM", "*.dcm"),
             ("Imagenes", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("Todos", "*.*")]
DISCLAIMER = ("Herramienta académica de APOYO al diagnóstico. No reemplaza la interpretación "
              "del médico especialista en medicina nuclear.")


def font(size, bold=False):
    for name in (("segoeuib.ttf" if bold else "segoeui.ttf"), ("arialbd.ttf" if bold else "arial.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


class App(tk.Tk):
    def __init__(self):
        try:  # nitidez en pantallas con escala 125-150 % (Windows)
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
        super().__init__()
        self.title(f"{APP}  |  Asistente de gammagrafía ósea")
        self.geometry("1200x780")
        self.minsize(1000, 640)
        self.after(50, lambda: self.state("zoomed"))  # maximizada: se ajusta a cualquier pantalla
        self.configure(bg=BG)
        ico = resource_dir() / "bonescan.ico"
        if ico.exists():
            self.iconbitmap(str(ico))
        self.core, self.views, self.infos, self.result, self._imgs = None, {}, {}, None, {}
        self._style()
        self._layout()
        self.set_status("Cargando modelos…")
        threading.Thread(target=self._load_models, daemon=True).start()

    # ------------------------------------------------------------ interfaz
    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, font=("Segoe UI", 10))
        s.configure("Card.TFrame", background=CARD)
        s.configure("Card.TLabel", background=CARD)
        s.configure("Muted.TLabel", background=CARD, foreground=MUTED, font=("Segoe UI", 9))
        s.configure("H.TLabel", background=CARD, foreground=NAVY, font=("Segoe UI Semibold", 12))
        s.configure("Accent.TButton", font=("Segoe UI Semibold", 12), padding=10, foreground="white", background=NAVY)
        s.map("Accent.TButton", background=[("disabled", "#9AA3B5"), ("active", "#2E3D7A")])
        s.configure("TButton", padding=6)
        s.configure("Treeview", rowheight=24, font=("Segoe UI", 10))
        s.configure("Treeview.Heading", font=("Segoe UI Semibold", 10))
        s.configure("Prob.Horizontal.TProgressbar", thickness=16)

    def _layout(self):
        top = tk.Frame(self, bg=NAVY, height=64)
        top.pack(fill="x")
        tk.Label(top, text=APP, bg=NAVY, fg="white", font=("Segoe UI Semibold", 20)).pack(side="left", padx=(18, 10), pady=10)
        tk.Label(top, text="Localización automática de captación ósea anormal en gammagrafía de cuerpo entero (99mTc-MDP)",
                 bg=NAVY, fg="#CADCFC", font=("Segoe UI", 11)).pack(side="left", pady=10)

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=14, pady=12)

        # -------- columna izquierda: carga de imagenes
        left = ttk.Frame(body, style="Card.TFrame", padding=14)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="1. Cargar el estudio", style="H.TLabel").pack(anchor="w")
        ttk.Label(left, text="JPG, PNG, BMP, TIFF o DICOM. El tamaño se ajusta\nautomáticamente a 256 x 1024 px.",
                  style="Muted.TLabel").pack(anchor="w", pady=(2, 10))
        thumbs = ttk.Frame(left, style="Card.TFrame")
        thumbs.pack()
        self.thumb, self.thumb_info = {}, {}
        for col, v, name in ((0, "ANT", "Anterior"), (1, "POST", "Posterior")):
            f = ttk.Frame(thumbs, style="Card.TFrame")
            f.grid(row=0, column=col, padx=6)
            ttk.Label(f, text=f"Vista {name} ({v})", style="Card.TLabel", font=("Segoe UI Semibold", 10)).pack()
            c = tk.Canvas(f, width=100, height=400, bg="#0B0B0B", highlightthickness=1, highlightbackground="#C9CED8")
            c.pack(pady=4)
            c.create_text(50, 200, text="sin imagen", fill="#888888", font=("Segoe UI", 9))
            self.thumb[v] = c
            ttk.Button(f, text=f"Cargar {v}…", command=lambda v=v: self.load(v)).pack(fill="x")
            info = ttk.Label(f, text="", style="Muted.TLabel", wraplength=130, justify="center")
            info.pack(pady=(4, 0))
            self.thumb_info[v] = info
        ex = ttk.Frame(left, style="Card.TFrame")
        ex.pack(fill="x", pady=(10, 0))
        ttk.Label(ex, text="Ejemplos:", style="Muted.TLabel").pack(side="left")
        for pid in self._examples():
            ttk.Button(ex, text=f"Paciente {pid}", width=11, command=lambda p=pid: self.load_example(p)).pack(side="left", padx=2)
        self.btn = ttk.Button(left, text="2. Analizar", style="Accent.TButton", command=self.analyze, state="disabled")
        self.btn.pack(fill="x", pady=(14, 6))
        self.btn_save = ttk.Button(left, text="Guardar informe (PNG)…", command=self.save_report, state="disabled")
        self.btn_save.pack(fill="x")

        # -------- columna derecha: resultado
        right = ttk.Frame(body, style="Card.TFrame", padding=14)
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))
        head = ttk.Frame(right, style="Card.TFrame")
        head.pack(fill="x")
        ttk.Label(head, text="Resultado", style="H.TLabel").grid(row=0, column=0, sticky="w")
        self.lbl_dec = tk.Label(head, text="-", bg=CARD, fg=MUTED, font=("Segoe UI Semibold", 26))
        self.lbl_dec.grid(row=1, column=0, sticky="w", padx=(0, 30))
        pf = ttk.Frame(head, style="Card.TFrame")
        pf.grid(row=1, column=1, sticky="w")
        self.lbl_prob = ttk.Label(pf, text="Probabilidad de captación anormal: -", style="Card.TLabel",
                                  font=("Segoe UI", 12))
        self.lbl_prob.pack(anchor="w")
        self.bar = ttk.Progressbar(pf, length=360, maximum=100, style="Prob.Horizontal.TProgressbar")
        self.bar.pack(anchor="w", pady=4)
        self.lbl_thr = ttk.Label(pf, text="", style="Muted.TLabel")
        self.lbl_thr.pack(anchor="w")

        mid = ttk.Frame(right, style="Card.TFrame")
        mid.pack(fill="both", expand=True, pady=(10, 0))
        self.canvas = tk.Canvas(mid, bg="#0B0B0B", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self._show_result_image())
        side = ttk.Frame(mid, style="Card.TFrame", padding=(12, 0, 0, 0))
        side.pack(side="left", fill="y")
        ttk.Label(side, text="Lesiones sospechosas", style="H.TLabel").pack(anchor="w")
        ttk.Label(side, text="Ordenadas por confianza del detector", style="Muted.TLabel").pack(anchor="w", pady=(0, 6))
        self.tree = ttk.Treeview(side, columns=("v", "n", "c", "pos"), show="headings", height=18)
        for c, t, w in (("v", "Vista", 56), ("n", "#", 32), ("c", "Confianza", 96), ("pos", "Centro (x, y) px", 120)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="center")
        self.tree.pack(fill="y", expand=True)

        foot = tk.Frame(self, bg=BG)
        foot.pack(fill="x", padx=14, pady=(0, 8))
        self.status = tk.Label(foot, text="", bg=BG, fg=MUTED, font=("Segoe UI", 9), anchor="w")
        self.status.pack(side="left")
        tk.Label(foot, text=DISCLAIMER, bg=BG, fg=MUTED, font=("Segoe UI", 9, "italic")).pack(side="right")

    def set_status(self, t):
        self.status.config(text=t)

    def _examples(self):
        d = resource_dir() / "ejemplos"
        return sorted({p.stem.split("_")[0] for p in d.glob("*_ANT.jpg")}, key=int) if d.exists() else []

    # ------------------------------------------------------------ acciones
    def _load_models(self):
        try:
            self.core = BoneScanCore()
            self.after(0, lambda: (self.set_status("Modelos listos (2 detectores YOLO26n + fusión)."), self._ready()))
        except Exception as e:
            self.after(0, lambda: messagebox.showerror(APP, f"No se pudieron cargar los modelos:\n{e}"))

    def _ready(self):
        ok = self.core is not None and all(v in self.views for v in ("ANT", "POST"))
        self.btn.config(state="normal" if ok else "disabled")

    def load(self, v, path=None):
        path = path or filedialog.askopenfilename(title=f"Vista {v}", filetypes=FILETYPES)
        if not path:
            return
        try:
            img, info = prepare_view(path)
        except Exception as e:
            messagebox.showerror(APP, f"No se pudo abrir la imagen:\n{e}")
            return
        self.views[v], self.infos[v] = img, info
        im = Image.fromarray(img).resize((100, 400))
        self._imgs[v] = ImageTk.PhotoImage(im)
        c = self.thumb[v]
        c.delete("all")
        c.create_image(0, 0, anchor="nw", image=self._imgs[v])
        txt = f"{info['archivo']}\n{info['tamano_original']} px"
        txt += f" → {info['tamano_modelo']}" if info["ajustada"] else " (tamaño correcto)"
        if "nota" in info:
            txt += f"\n{info['nota']}"
        self.thumb_info[v].config(text=txt)
        self._clear_result()
        self._ready()

    def load_example(self, pid):
        d = resource_dir() / "ejemplos"
        self.load("ANT", str(d / f"{pid}_ANT.jpg"))
        self.load("POST", str(d / f"{pid}_POST.jpg"))

    def analyze(self):
        self.btn.config(state="disabled")
        self.set_status("Analizando…")

        def work():
            try:
                t = dt.datetime.now()
                r = self.core.analyze(self.views["ANT"], self.views["POST"])
                r["segundos"] = (dt.datetime.now() - t).total_seconds()
                self.after(0, lambda: self._show(r))
            except Exception as e:
                self.after(0, lambda: messagebox.showerror(APP, f"Error en el análisis:\n{e}"))
            finally:
                self.after(0, self._ready)
        threading.Thread(target=work, daemon=True).start()

    def _clear_result(self):
        self.result = None
        self.lbl_dec.config(text="-", fg=MUTED)
        self.lbl_prob.config(text="Probabilidad de captación anormal: -")
        self.bar["value"] = 0
        self.lbl_thr.config(text="")
        self.tree.delete(*self.tree.get_children())
        self.canvas.delete("all")
        self.btn_save.config(state="disabled")

    def _show(self, r):
        self.result = r
        self.result["panel"] = draw(r, scale=2)
        p = r["probability_abnormal"]
        ab = r["decision"] == "ANORMAL"
        self.lbl_dec.config(text=r["decision"], fg=RED if ab else GREEN)
        self.lbl_prob.config(text=f"Probabilidad de captación anormal: {p:.1%}")
        ttk.Style(self).configure("Prob.Horizontal.TProgressbar", background=RED if ab else GREEN)
        self.bar["value"] = p * 100
        n = {v: len(r["lesions"][v]["boxes"]) for v in ("ANT", "POST")}
        self.lbl_thr.config(text=f"Umbral de decisión {r['threshold']:.1%} (validado)  |  "
                                 f"Lesiones: {n['ANT']} en ANT, {n['POST']} en POST  |  {r['segundos']:.1f} s")
        self.tree.delete(*self.tree.get_children())
        for v in ("ANT", "POST"):
            for k, (b, s) in enumerate(zip(r["lesions"][v]["boxes"], r["lesions"][v]["scores"]), 1):
                self.tree.insert("", "end", values=(v, k, f"{s:.2f}", f"({(b[0] + b[2]) / 2:.0f}, {(b[1] + b[3]) / 2:.0f})"))
        self._show_result_image()
        self.btn_save.config(state="normal")
        self.set_status(f"Análisis completado: {self.infos['ANT']['archivo']} / {self.infos['POST']['archivo']}")

    def _show_result_image(self):
        if not self.result:
            return
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if cw < 10 or ch < 10:
            return
        im = Image.fromarray(self.result["panel"])
        s = min(cw / im.width, ch / im.height)
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
        self._imgs["res"] = ImageTk.PhotoImage(im)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._imgs["res"])

    def save_report(self):
        if not self.result:
            return
        path = filedialog.asksaveasfilename(title="Guardar informe", defaultextension=".png",
                                            initialfile=f"informe_{Path(self.infos['ANT']['archivo']).stem}.png",
                                            filetypes=[("PNG", "*.png")])
        if path:
            report_image(self.result, self.infos).save(path)
            self.set_status(f"Informe guardado: {path}")


def report_image(r, infos):
    """Informe en una sola imagen: encabezado + panel ANT|POST + tabla de lesiones."""
    panel = Image.fromarray(r["panel"] if "panel" in r else draw(r, 2))
    panel = panel.resize((panel.width * 900 // panel.height, 900))
    W_ = panel.width + 520
    im = Image.new("RGB", (W_, 1080), "white")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W_, 70], fill=NAVY)
    d.text((24, 16), f"{APP}  |  Informe de apoyo al diagnóstico", fill="white", font=font(28, True))
    im.paste(panel, (20, 90))
    x, y = panel.width + 50, 100
    ab = r["decision"] == "ANORMAL"
    d.text((x, y), r["decision"], fill=RED if ab else GREEN, font=font(44, True))
    y += 70
    for line in (f"Probabilidad de captación anormal: {r['probability_abnormal']:.1%}",
                 f"Umbral de decisión (validación): {r['threshold']:.1%}",
                 f"Fecha: {dt.datetime.now():%Y-%m-%d %H:%M}",
                 f"ANT: {infos['ANT']['archivo']} ({infos['ANT']['tamano_original']} px)",
                 f"POST: {infos['POST']['archivo']} ({infos['POST']['tamano_original']} px)"):
        d.text((x, y), line, fill="#222222", font=font(19))
        y += 32
    y += 16
    d.text((x, y), "Lesiones sospechosas (confianza)", fill=NAVY, font=font(21, True))
    y += 36
    for v in ("ANT", "POST"):
        sc = r["lesions"][v]["scores"]
        txt = ", ".join(f"#{k} {s:.2f}" for k, s in enumerate(sc[:12], 1)) or "ninguna"
        if len(sc) > 12:
            txt += f" ... (+{len(sc) - 12})"
        d.text((x, y), f"{v}:", fill="#222222", font=font(19, True))
        words, line, yy = txt.split(" "), "", y
        for w in words:  # ajuste de linea simple
            if d.textlength(line + w, font=font(18)) > 400:
                d.text((x + 70, yy), line, fill="#222222", font=font(18))
                line, yy = "", yy + 26
            line += w + " "
        d.text((x + 70, yy), line, fill="#222222", font=font(18))
        y = yy + 40
    d.text((x, 1000), DISCLAIMER[:64], fill=MUTED, font=font(15))
    d.text((x, 1022), DISCLAIMER[64:].strip(), fill=MUTED, font=font(15))
    return im


def selftest(out):
    core = BoneScanCore()
    d = resource_dir() / "ejemplos"
    res = {}
    for a in sorted(d.glob("*_ANT.jpg")):
        A, ia = prepare_view(a)
        P, ip = prepare_view(str(a).replace("_ANT", "_POST"))
        r = core.analyze(A, P)
        res[a.stem.split("_")[0]] = {k: r[k] for k in ("probability_abnormal", "decision")} | {
            "lesions": {v: len(r["lesions"][v]["boxes"]) for v in ("ANT", "POST")}}
        report_image(r, {"ANT": ia, "POST": ip}).save(Path(out).with_name(f"informe_{a.stem.split('_')[0]}.png"))
    Path(out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--selftest":
        selftest(sys.argv[2])
    else:
        app = App()
        if len(sys.argv) == 3 and sys.argv[1] == "--demo":  # abre un ejemplo ya analizado
            def demo():
                if app.core is None:
                    return app.after(300, demo)
                app.load_example(sys.argv[2])
                app.analyze()
            app.after(300, demo)
        app.mainloop()
