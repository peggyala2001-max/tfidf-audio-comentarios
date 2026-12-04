"""Construye el informe final (Word) sobre la plantilla del informe del Módulo 9.

Conserva portada, logo, estilos, encabezado/pie y márgenes de la plantilla; reemplaza el cuerpo.
Las cifras se leen de resultados/ para que el informe coincida con el notebook ejecutado.
"""
from pathlib import Path
import copy, json, re
import pandas as pd
import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm, RGBColor

BASE = Path(__file__).resolve().parent.parent
PLANTILLA = Path(r"D:\Maestria\Modulo 9\M09TF_ACHA-SARA&ALA-PEGGY&MOSCOSO-FRANZ_CineData.docx")
RES = BASE / "resultados"
CAP = BASE / "informe" / "capturas"
FIG = BASE / "informe" / "figuras"
DESTINO = BASE / "informe" / "M11TF_ALA-PEGGY_TFIDF_Audio.docx"
REPO = "https://github.com/peggyala2001-max/tfidf-audio-comentarios"
NOTEBOOK = "M11TF_ALA-PEGGY_TFIDF_Audio.ipynb"
COLAB = f"https://colab.research.google.com/github/peggyala2001-max/tfidf-audio-comentarios/blob/main/{NOTEBOOK}"

# --------------------------------------------------------------------------- datos
from importlib import import_module
D = import_module("datos_informe").cargar(RES)   # scripts/datos_informe.py

doc = docx.Document(PLANTILLA)
cuerpo = doc.element.body

# --------------------------------------------------------------------------- portada
pars = doc.paragraphs
def poner_texto(p, texto):
    runs = p.runs
    runs[0].text = texto
    for r in runs[1:]:
        r._r.getparent().remove(r._r)

poner_texto(pars[5], "MÓDULO 11: GESTIÓN DE DATOS NO ESTRUCTURADOS Y MULTIMEDIA")
poner_texto(pars[7], "Trabajo Final: Adaptación de un modelo de predicción con TF-IDF para datos multimedia (audio)")
poner_texto(pars[9], "Alumna: ")
for idx in (11, 10):
    pars[idx]._p.getparent().remove(pars[idx]._p)

# Elimina todo el cuerpo después de la portada ("Gestión 2026" y el párrafo vacío siguiente se conservan)
pars = doc.paragraphs
indice_gestion = next(i for i, p in enumerate(pars) if p.text.strip() == "Gestión 2026")
ultimo_portada = pars[indice_gestion + 1]._p
sect = cuerpo.find(qn("w:sectPr"))
eliminar, despues = [], False
for el in list(cuerpo):
    if despues and el is not sect:
        eliminar.append(el)
    if el is ultimo_portada:
        despues = True
for el in eliminar:
    cuerpo.remove(el)

# Encabezado: cambia el nombre del proyecto y el módulo
for seccion in doc.sections:
    for p in seccion.header.paragraphs:
        for r in p.runs:
            r.text = (r.text.replace("CineData", "TF-IDF Multimedia").replace("Intelligence", "(Audio)")
                      .replace("Proyecto Final", "Trabajo Final"))
            if r.text.strip() == "9":
                r.text = r.text.replace("9", "11")

# --------------------------------------------------------------------------- utilidades
AZUL = RGBColor(0x1F, 0x4E, 0x79)
figura_n = [0]
tabla_n = [0]

def salto_pagina():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

def h1(texto): doc.add_paragraph(texto, style="Heading 1")
def h2(texto): doc.add_paragraph(texto, style="Heading 2")
def h3(texto): doc.add_paragraph(texto, style="Heading 3")

def _runs(p, texto, tam=None):
    # **negrita**, *cursiva* y `código`
    for parte in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", texto):
        if not parte:
            continue
        if parte.startswith("**"):
            r = p.add_run(parte[2:-2]); r.bold = True
        elif parte.startswith("`"):
            r = p.add_run(parte[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9.5)
            r._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:hAnsi"), "Consolas")
        elif parte.startswith("*"):
            r = p.add_run(parte[1:-1]); r.italic = True
        else:
            r = p.add_run(parte)
        if tam and not parte.startswith("`"):
            r.font.size = Pt(tam)
    return p

def par(texto, alinear=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    p.alignment = alinear
    return _runs(p, texto)

def vineta(texto, estilo="List Bullet"):
    p = doc.add_paragraph(style=estilo)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return _runs(p, texto)

def numerada(n, texto):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(0.9)
    p.paragraph_format.first_line_indent = Cm(-0.5)
    return _runs(p, f"{n}.  " + texto)

def codigo(texto):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.6)
    p.paragraph_format.space_after = Pt(8)
    sombra = OxmlElement("w:shd"); sombra.set(qn("w:val"), "clear"); sombra.set(qn("w:fill"), "F2F4F7")
    p._p.get_or_add_pPr().append(sombra)
    for i, linea in enumerate(texto.strip("\n").split("\n")):
        r = p.add_run(linea); r.font.name = "Consolas"; r.font.size = Pt(8.5)
        r._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:hAnsi"), "Consolas")
        if i < len(texto.strip("\n").split("\n")) - 1:
            r.add_break()

def figura(ruta, pie, ancho_cm=16.5, alto_max_cm=20.5):
    from PIL import Image
    with Image.open(ruta) as im:
        w, h = im.size
    ancho_cm = min(ancho_cm, alto_max_cm * w / h)
    figura_n[0] += 1
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(4)
    p.add_run().add_picture(str(ruta), width=Cm(ancho_cm))
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    c.paragraph_format.space_after = Pt(14)
    r = c.add_run(f"Figura {figura_n[0]}. "); r.bold = True; r.italic = True; r.font.size = Pt(9)
    _runs(c, pie, tam=9)
    for run in c.runs[1:]:
        run.italic = True
    return figura_n[0]

SOLO_SALIDA = {5, 11, 18, 21, 23, 29, 33}   # celdas con mucho código: se muestra el resultado ampliado

def captura(celda, pie, ancho_cm=16.5):
    if celda in SOLO_SALIDA:
        pie += f" (Salida de la celda {celda}; el código completo está en el notebook.)"
        return figura(CAP / f"celda_{celda:02d}_salida.png", pie, ancho_cm)
    return figura(CAP / f"celda_{celda:02d}.png", pie, ancho_cm)

def _celda_fondo(celda, color):
    tcPr = celda._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), color)
    tcPr.append(shd)

def tabla(encabezados, filas, titulo=None, anchos=None, tam=9):
    if titulo:
        tabla_n[0] += 1
        t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.LEFT
        t.paragraph_format.keep_with_next = True; t.paragraph_format.space_after = Pt(4)
        r = t.add_run(f"Tabla {tabla_n[0]}. "); r.bold = True; r.font.size = Pt(9)
        r2 = t.add_run(titulo); r2.italic = True; r2.font.size = Pt(9)
    tb = doc.add_table(rows=1, cols=len(encabezados))
    tb.style = doc.styles["Table Grid"]
    tb.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, texto in enumerate(encabezados):
        c = tb.rows[0].cells[j]
        _celda_fondo(c, "1F4E79")
        p = c.paragraphs[0]; r = p.add_run(texto); r.bold = True; r.font.size = Pt(tam)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    trPr = tb.rows[0]._tr.get_or_add_trPr()
    h = OxmlElement("w:tblHeader"); trPr.append(h)
    for i, fila in enumerate(filas):
        celdas = tb.add_row().cells
        for j, valor in enumerate(fila):
            p = celdas[j].paragraphs[0]
            _runs(p, str(valor), tam=tam)
            if i % 2 == 1:
                _celda_fondo(celdas[j], "EEF3F8")
    if anchos:
        for fila in tb.rows:
            for j, a in enumerate(anchos):
                fila.cells[j].width = Cm(a)
    esp = doc.add_paragraph(); esp.paragraph_format.space_after = Pt(4)
    return tb

def pct(x, d=1):
    return f"{x * 100:.{d}f} %".replace(".", ",")

def num(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")

# --------------------------------------------------------------------------- contenido
import contenido_informe as C   # scripts/contenido_informe.py
C.escribir(globals())

doc.save(DESTINO)
print("Informe guardado:", DESTINO, f"· {figura_n[0]} figuras · {tabla_n[0]} tablas")
