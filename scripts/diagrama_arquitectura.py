"""Dibuja el diagrama de arquitectura del sistema para el informe."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

SALIDA = Path(__file__).resolve().parent.parent / "informe" / "figuras"
SALIDA.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(13, 5.2), dpi=170)
ax.set_xlim(0, 13); ax.set_ylim(0.85, 6.2); ax.axis("off")

AZUL, AZUL_CL, NARANJA, GRIS, VERDE = "#1F4E79", "#DCE8F4", "#F6E3CF", "#EFEFEF", "#E2F0D9"

def caja(x, y, w, h, titulo, detalle, fondo, borde=AZUL):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=fondo, ec=borde, lw=1.4))
    ax.text(x + w / 2, y + h - 0.28, titulo, ha="center", va="top", fontsize=10.5, weight="bold", color="#1b1b1b")
    ax.text(x + w / 2, y + h - 0.62, detalle, ha="center", va="top", fontsize=8.3, color="#333333", linespacing=1.35)

def flecha(x1, y1, x2, y2, texto=None):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#444444", mutation_scale=14))
    if texto:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.13, texto, ha="center", fontsize=7.8, color="#555555")

# Fila superior: entrada multimedia (nuevo)
ax.text(0.2, 6.0, "NUEVO · front-end multimedia", fontsize=9, weight="bold", color="#9a5a1c")
caja(0.2, 4.25, 2.3, 1.45, "Entrada de audio", "WAV · FLAC · MP3 · M4A\ncorpus TTS (3 voces)\ngrabaciones propias\nwidget de subida", NARANJA, "#9a5a1c")
caja(2.95, 4.25, 2.3, 1.45, "Preprocesamiento", "mono · 16 kHz\nruido rosa 5 / 0 / −5 dB\nvoces de fondo · teléfono\nsemilla por audio", NARANJA, "#9a5a1c")
caja(5.7, 4.25, 2.3, 1.45, "ASR · Whisper", "faster-whisper int8\nlog-Mel 80 bandas\nencoder-decoder\nlanguage='es', beam=5", NARANJA, "#9a5a1c")
caja(8.45, 4.25, 2.0, 1.45, "Texto transcrito", "normalización\nWER / CER vs\ncomentario original", NARANJA, "#9a5a1c")
flecha(2.5, 4.95, 2.95, 4.95); flecha(5.25, 4.95, 5.7, 4.95); flecha(8.0, 4.95, 8.45, 4.95)

# Fila inferior: núcleo TF-IDF reutilizado
ax.text(0.2, 3.0, "REUTILIZADO · núcleo de la Tarea Práctica N.º 2", fontsize=9, weight="bold", color=AZUL)
caja(0.2, 1.0, 2.3, 1.75, "Corpus de texto", "10 000 comentarios\nentrenamiento 6 587\nvalidación 1 715\nprueba 1 698", AZUL_CL)
caja(2.95, 1.0, 2.3, 1.75, "TF-IDF", "uni + bigramas\n1 423 términos\ntf sublineal · L2\nIDF del entrenamiento", AZUL_CL)
caja(5.7, 1.0, 2.3, 1.75, "Clasificadores", "Regresión Logística\n(C elegido en validación)\nsentimiento (3 clases)\naspecto (5 clases)", AZUL_CL)
caja(8.45, 1.0, 2.0, 1.75, "Predicción", "clase + probabilidad\ncomentarios similares\n(coseno TF-IDF)", VERDE, "#38761d")
caja(10.85, 1.0, 1.95, 1.75, "Persistencia", "MySQL / SQLite\nCSV · JSON\njoblib", GRIS, "#666666")
flecha(2.5, 1.85, 2.95, 1.85, "fit"); flecha(5.25, 1.85, 5.7, 1.85); flecha(8.0, 1.85, 8.45, 1.85)
flecha(10.45, 1.85, 10.85, 1.85)
flecha(9.45, 4.25, 4.1, 2.75, "transform()")
ax.text(10.85, 5.45, "Evaluación", fontsize=10, weight="bold", color="#1b1b1b")
ax.text(10.85, 5.15, "• F1 macro y exactitud\n• matrices de confusión\n• F1 por condición (6)\n• 5 configuraciones TF-IDF\n• Whisper tiny / base / small",
        fontsize=8.3, va="top", color="#333333", linespacing=1.45)

plt.tight_layout()
plt.savefig(SALIDA / "arquitectura.png", bbox_inches="tight", facecolor="white")
print("Diagrama guardado en", SALIDA / "arquitectura.png")
