"""Convierte el notebook ejecutado a HTML y captura cada celda como PNG (Playwright + Microsoft Edge).

Genera informe/capturas/celda_XX.png (XX = índice de la celda en el notebook, desde 0).
"""
from pathlib import Path
import nbformat
from nbconvert import HTMLExporter
from playwright.sync_api import sync_playwright

BASE = Path(__file__).resolve().parent.parent
NOTEBOOK = BASE / "M11TF_ALA-PEGGY_TFIDF_Audio.ipynb"
SALIDA = BASE / "informe" / "capturas"
SALIDA.mkdir(parents=True, exist_ok=True)

nb = nbformat.read(NOTEBOOK, as_version=4)
# Los reproductores de audio y widgets no se renderizan en una captura estática: se sustituyen por una etiqueta
for celda in nb.cells:
    for salida in celda.get("outputs", []):
        datos = salida.get("data", {})
        if "text/html" in datos and "<audio" in datos["text/html"]:
            salida["data"] = {"text/html": "<div style='padding:6px 10px;border:1px solid #c9d6e3;border-radius:6px;"
                                           "display:inline-block;background:#f4f8fb;font-family:sans-serif;font-size:13px'>"
                                           "&#9654;&nbsp; Reproductor de audio (16 kHz) &nbsp;&#9644;&#9644;&#9644;&#9644;&#9644;&#9644; 0:00</div>"}
        if "application/vnd.jupyter.widget-view+json" in datos:
            salida["data"] = {"text/html": "<div style='padding:10px;border:1px dashed #1F4E79;border-radius:6px;"
                                           "font-family:sans-serif;font-size:13px;background:#f7f9fc'>"
                                           "<b>Clasificador de comentarios por voz (Whisper + TF-IDF)</b><br><br>"
                                           "<span style='border:1px solid #999;padding:3px 8px;border-radius:3px'>&#8682; Subir audio (0)</span>&nbsp;&nbsp;"
                                           "Whisper: <span style='border:1px solid #999;padding:3px 8px'>small &#9662;</span>&nbsp;&nbsp;"
                                           "<span style='background:#2196f3;color:white;padding:4px 10px;border-radius:3px'>&#127908; Analizar audio</span>"
                                           "<br><i style='color:#666;font-size:11px'>(widget interactivo: se activa al ejecutar el notebook en Jupyter o Colab)</i></div>"}

exportador = HTMLExporter(template_name="lab")
html, _ = exportador.from_notebook_node(nb)
html = html.replace("</head>", "<style>body{background:white} .jp-Notebook{padding:8px 14px !important}"
                    " .jp-Cell{margin-bottom:6px} .jp-InputPrompt,.jp-OutputPrompt{min-width:64px}</style></head>")
ruta_html = BASE / "informe" / "notebook_ejecutado.html"
ruta_html.write_text(html, encoding="utf-8")

with sync_playwright() as p:
    navegador = p.chromium.launch(channel="msedge")
    pagina = navegador.new_page(viewport={"width": 1180, "height": 900}, device_scale_factor=2)
    pagina.goto(ruta_html.as_uri())
    pagina.wait_for_timeout(2500)  # MathJax y estilos
    celdas = pagina.locator(".jp-Notebook-cell")
    total = celdas.count()
    for i in range(total):
        celda = celdas.nth(i)
        celda.screenshot(path=str(SALIDA / f"celda_{i:02d}.png"))
        salida = celda.locator(".jp-Cell-outputWrapper")
        if salida.count():
            salida.first.screenshot(path=str(SALIDA / f"celda_{i:02d}_salida.png"))
    navegador.close()
print(f"Capturadas {total} celdas en {SALIDA}")
