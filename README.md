# Tarea Final: predicción con TF-IDF a partir de comentarios en audio

**Universidad Amazónica de Pando · Maestría en Big Data y Analítica de Datos**
Módulo XI: Gestión de datos no estructurados y multimedia · Estudiante: Peggy Alá · Gestión 2026

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/peggyala2001-max/tfidf-audio-comentarios/blob/main/M11TF_ALA-PEGGY_TFIDF_Audio.ipynb)

Este proyecto adapta el clasificador de comentarios de cursos de la Tarea Práctica N.º 2 (TF-IDF + Regresión Logística)
para que reciba **audio**. Cada comentario hablado se transcribe con **Whisper**, el texto se vectoriza con **TF-IDF** y
los clasificadores predicen el **sentimiento** (positivo, neutro, negativo) y el **aspecto** del curso (explicaciones,
ejercicios, materiales, evaluación, plataforma).

```
audio (.wav/.flac/.mp3) → Whisper (faster-whisper, int8) → texto → TF-IDF (1 423 términos) → Regresión Logística → sentimiento + aspecto
```

## Resultados principales

| Indicador | Valor |
|---|---|
| Audios evaluados | 299 comentarios del conjunto de prueba (47,6 min de habla) |
| Condiciones acústicas | limpio · ruido rosa 5 / 0 / −5 dB · voces de fondo 5 dB · teléfono + ruido 5 dB |
| WER / CER global (Whisper small) | 5,74 % / 2,74 % |
| F1 sentimiento: texto → audio | 1,000 → 0,985 |
| F1 aspecto: texto → audio | 1,000 → 0,997 |
| WER según el tamaño de Whisper (tiny / base / small) | 29,5 % / 15,6 % / 7,0 % |
| F1 de sentimiento según el tamaño de Whisper (tiny / base / small) | 0,851 / 0,967 / 0,984 |

## Archivos

| Ruta | Contenido |
|---|---|
| `M11TF_ALA-PEGGY_TFIDF_Audio.ipynb` | Notebook ejecutado (36 celdas, con resultados visibles) |
| `comentarios_cursos.txt` | Corpus de 10 000 comentarios (entrada del pipeline original) |
| `audios/corpus/` | 299 comentarios hablados (FLAC, 16 kHz, voces Helena, Laura y Pablo) |
| `audios/externos/` | 8 opiniones nuevas que no existen en el dataset |
| `audios/propios/` | Carpeta para grabaciones reales (WAV, FLAC, MP3, M4A, OGG) |
| `resultados/` | Transcripciones (tiny, base, small), métricas, comparaciones, vocabulario IDF, base SQLite |
| `scripts/tts_windows.ps1` | Síntesis de voz con las voces en español de Windows |
| `scripts/construir_notebook.py` | Genera el notebook a partir de sus celdas |
| `scripts/ejecutar_notebook.py` | Ejecuta el notebook de principio a fin |
| `env.example` | Plantilla de credenciales MySQL (opcional; sin MySQL se usa SQLite) |

## Cómo ejecutar

**Google Colab:** abre el enlace de arriba y ejecuta todas las celdas. La primera celda instala las dependencias y
clona este repositorio. La primera transcripción descarga Whisper small (≈ 480 MB).

**Local:**

```bash
git clone https://github.com/peggyala2001-max/tfidf-audio-comentarios.git
cd tfidf-audio-comentarios
python -m venv .venv && .venv\Scripts\activate      # en Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook M11TF_ALA-PEGGY_TFIDF_Audio.ipynb
```

Las transcripciones ya calculadas están en `resultados/`. Si las borras, el notebook las regenera (≈ 35 min en CPU).
Para analizar tus propias grabaciones, cópialas en `audios/propios/` o usa el widget de la sección 7.3.
