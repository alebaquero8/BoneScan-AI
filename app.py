"""
BoneScan-AI: demo web (Gradio) del asistente de diagnostico para gammagrafia osea.

  python app.py            -> abre http://127.0.0.1:7860 en el navegador

Sube la vista anterior y posterior de cuerpo entero (99mTc-MDP) y obtienes:
probabilidad de captacion osea anormal, decision con el umbral validado y las
lesiones sospechosas marcadas en ambas vistas.
"""
from pathlib import Path

import gradio as gr

from predict import BoneScanAI, draw

HERE = Path(__file__).resolve().parent
EX = HERE / "ejemplos"
ai = BoneScanAI()

DISCLAIMER = ("Herramienta de APOYO al diagnostico con fines academicos. "
              "No reemplaza la interpretacion del medico especialista en medicina nuclear.")


def analizar(ant, post):
    if ant is None or post is None:
        raise gr.Error("Sube la vista anterior y la posterior.")
    r = ai(ant, post)
    n_ant, n_post = len(r["lesions"]["ANT"]["boxes"]), len(r["lesions"]["POST"]["boxes"])
    p = r["probability_abnormal"]
    color = "#c0392b" if r["decision"] == "ANORMAL" else "#1e8449"
    resumen = (f"<div style='font-size:1.1rem'>Resultado: <b style='color:{color}'>{r['decision']}</b><br>"
               f"Probabilidad de captacion anormal: <b>{p:.1%}</b> (umbral {r['threshold']:.1%})<br>"
               f"Lesiones sospechosas: {n_ant} en ANT, {n_post} en POST</div>")
    tabla = [[v, i + 1, round(s, 3), [round(c) for c in b]]
             for v in ("ANT", "POST")
             for i, (b, s) in enumerate(zip(r["lesions"][v]["boxes"], r["lesions"][v]["scores"]))]
    return draw(r), resumen, tabla


ejemplos = [[str(a), str(a).replace("_ANT", "_POST")] for a in sorted(EX.glob("*_ANT.jpg"))]

with gr.Blocks(title="BoneScan-AI") as demo:
    gr.Markdown("# BoneScan-AI\nLocalizacion automatica de captacion osea anormal en gammagrafia de cuerpo entero")
    with gr.Row():
        with gr.Column(scale=1):
            ant = gr.Image(label="Vista anterior (ANT)", type="numpy", image_mode="L", height=420)
            post = gr.Image(label="Vista posterior (POST)", type="numpy", image_mode="L", height=420)
            btn = gr.Button("Analizar", variant="primary")
            if ejemplos:
                gr.Examples(ejemplos, [ant, post], label="Ejemplos (conjunto de prueba BS-80K)")
        with gr.Column(scale=2):
            resumen = gr.HTML()
            out = gr.Image(label="Lesiones sospechosas (rojo)", height=760)
            tabla = gr.Dataframe(headers=["Vista", "#", "Confianza", "Caja [x1, y1, x2, y2]"], label="Detalle")
    gr.Markdown(f"*{DISCLAIMER}*")
    btn.click(analizar, [ant, post], [out, resumen, tabla])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
