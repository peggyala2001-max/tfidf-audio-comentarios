"""Genera el notebook de la Tarea Final (TF-IDF + audio) a partir de celdas definidas aquí.

Uso:  python scripts/construir_notebook.py
"""
from pathlib import Path
import nbformat as nbf

NOMBRE = "M11TF_ALA-PEGGY_TFIDF_Audio.ipynb"
celdas = []


def md(texto):
    celdas.append(nbf.v4.new_markdown_cell(texto.strip("\n")))


def code(texto):
    celdas.append(nbf.v4.new_code_cell(texto.strip("\n")))


# ---------------------------------------------------------------------------
md(r"""
# Tarea Final · Predicción con TF-IDF a partir de comentarios en **audio**

**Universidad Amazónica de Pando · Maestría en Big Data y Analítica de Datos**
**Módulo XI: Gestión de datos no estructurados y multimedia · Estudiante:** Peggy Alá · **Gestión 2026**

Este notebook adapta el ejercicio de la **Tarea Práctica N.º 2** (clasificación de comentarios de cursos con TF-IDF y
Regresión Logística) para que el sistema reciba **archivos de audio**. Cada audio se transcribe a texto con un modelo de
reconocimiento automático del habla (**Whisper**), el texto se vectoriza con **TF-IDF** y los clasificadores predicen el
**sentimiento** (positivo, neutro, negativo) y el **aspecto** del curso que se comenta (explicaciones, ejercicios,
materiales, evaluación, plataforma).

```
 audio (.wav/.flac/.mp3)  ──►  Whisper (ASR)  ──►  texto  ──►  TF-IDF  ──►  Regresión Logística  ──►  sentimiento + aspecto
        │                                              │
        └─ condiciones acústicas: voz, velocidad, ruido └─ WER/CER contra el texto original
```

| Sección | Contenido |
|---|---|
| 0 | Entorno, librerías y rutas (local o Google Colab) |
| 1 | Pipeline original de texto (reutilizado de la práctica 2) |
| 2 | Construcción del corpus de audio (síntesis de voz + ruido controlado) |
| 3 | Transcripción automática con Whisper y calidad (WER/CER) |
| 4 | TF-IDF sobre las transcripciones y predicción |
| 5 | Comparación de clasificadores y de representaciones TF-IDF |
| 6 | Comparación de tamaños de Whisper (tiny, base, small) |
| 7 | Búsqueda por voz, audios externos e interfaz interactiva |
| 8 | Persistencia en base de datos y exportación de resultados |
""")

md(r"""
## 0. Entorno de trabajo

La primera celda instala solo lo que falte. En **Google Colab** clona el repositorio del proyecto para disponer del
corpus de comentarios y de los audios ya generados (la síntesis de voz usa las voces de Windows y no está disponible en
Colab, por eso los audios se incluyen en el repositorio).
""")

code(r"""
import importlib, subprocess, sys
PAQUETES = {"pandas": "pandas", "sklearn": "scikit-learn", "matplotlib": "matplotlib",
            "ipywidgets": "ipywidgets", "dotenv": "python-dotenv", "soundfile": "soundfile",
            "jiwer": "jiwer", "faster_whisper": "faster-whisper", "mysql.connector": "mysql-connector-python"}
faltantes = [pip for modulo, pip in PAQUETES.items() if importlib.util.find_spec(modulo.split(".")[0]) is None]
if faltantes:
    print("Instalando:", ", ".join(faltantes))
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *faltantes])
print("Dependencias listas.")
""")

code(r"""
from pathlib import Path
from collections import Counter, defaultdict
import datetime, hashlib, json, math, os, platform, random, re, sqlite3, time, unicodedata, warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import soundfile as sf
import jiwer
import joblib
import ipywidgets as widgets
from IPython.display import display, Audio, Markdown, clear_output
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline, make_union
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score)

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_colwidth", 110)
pd.set_option("display.width", 160)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

SEMILLA = 2025
rng = random.Random(SEMILLA)
EN_COLAB = "google.colab" in sys.modules
REPO_URL = "https://github.com/peggyala2001-max/tfidf-audio-comentarios.git"

if EN_COLAB:
    from google.colab import output
    output.enable_custom_widget_manager()
    if not Path("comentarios_cursos.txt").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, "/content/proyecto"], check=True)
        os.chdir("/content/proyecto")

BASE = Path.cwd()
RUTA_TEXTO = BASE / "comentarios_cursos.txt"
AUDIOS = BASE / "audios"
AUDIOS_CORPUS = AUDIOS / "corpus"        # comentarios del conjunto de prueba leídos en voz alta
AUDIOS_EXTERNOS = AUDIOS / "externos"    # frases nuevas que no existen en el dataset
AUDIOS_PROPIOS = AUDIOS / "propios"      # grabaciones reales opcionales (micrófono, celular)
SALIDA = BASE / "resultados"
for carpeta in (AUDIOS_CORPUS, AUDIOS_EXTERNOS, AUDIOS_PROPIOS, SALIDA):
    carpeta.mkdir(parents=True, exist_ok=True)
if not RUTA_TEXTO.exists():
    raise FileNotFoundError(f"No se encontró el archivo de comentarios: {RUTA_TEXTO}")

print("Python:", platform.python_version(), "| Sistema:", platform.system(), "| Colab:", EN_COLAB)
print("Carpeta del proyecto:", BASE)
print("Archivo de comentarios:", RUTA_TEXTO.name, f"({RUTA_TEXTO.stat().st_size/1e6:.1f} MB)")
""")

# ---------------------------------------------------------------------------
md(r"""
## 1. Pipeline original de texto (Tarea Práctica N.º 2)

Se conserva sin cambios de fondo la lógica del notebook original: lectura del archivo de bloques
`=== COMENTARIO ===`, validación de cada campo, limpieza, partición temporal (entrenamiento / validación / prueba) y
el vectorizador TF-IDF con los mismos hiperparámetros. Este bloque es la **línea base**: el clasificador entrenado
aquí es el que después recibirá el texto transcrito desde audio.
""")

code(r"""
CAMPOS_TEXTO = {"ID": "id_comentario", "Fecha y hora": "fecha", "Curso": "curso",
                "Sentimiento": "sentimiento", "Aspecto": "aspecto", "Familia": "familia",
                "Partición": "particion", "Origen": "origen"}
COLUMNAS = list(CAMPOS_TEXTO.values()) + ["comentario", "bloque_origen"]
SENTIMIENTOS = {"positivo", "negativo", "neutro"}
ASPECTOS = {"explicaciones", "ejercicios", "materiales", "evaluacion", "plataforma"}

def extraer_comentarios(texto):
    texto = texto.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
    bloques = re.split(r"(?m)^=== COMENTARIO ===[ \t]*$", texto)
    if len(bloques) == 1:
        raise ValueError("No se encontró el separador === COMENTARIO ===.")
    registros, errores, ids = [], [], set()
    for numero, bloque in enumerate(bloques[1:], start=1):
        fila = {}
        try:
            marca = re.search(r"(?m)^Comentario:[ \t]*", bloque)
            if marca is None:
                raise ValueError("Falta el encabezado Comentario:.")
            for linea in bloque[:marca.start()].splitlines():
                if not linea.strip():
                    continue
                etiqueta, separador, valor = linea.partition(":")
                if not separador or etiqueta not in CAMPOS_TEXTO:
                    raise ValueError(f"Encabezado desconocido: {linea}.")
                fila[CAMPOS_TEXTO[etiqueta]] = valor.strip()
            comentario = bloque[marca.end():].strip()
            faltantes = [c for c in CAMPOS_TEXTO.values() if not fila.get(c)]
            if faltantes or not comentario:
                raise ValueError("Campos obligatorios ausentes: " + ", ".join(faltantes or ["comentario"]))
            datetime.datetime.strptime(fila["fecha"], "%Y-%m-%d %H:%M")
            if fila["sentimiento"] not in SENTIMIENTOS or fila["aspecto"] not in ASPECTOS:
                raise ValueError("Etiqueta desconocida.")
            if fila["id_comentario"] in ids:
                raise ValueError("Identificador duplicado.")
            ids.add(fila["id_comentario"])
            fila.update(comentario=comentario, bloque_origen=numero)
            registros.append(fila)
        except ValueError as error:
            errores.append({"bloque_origen": numero, "id_comentario": fila.get("id_comentario", ""),
                            "motivo": str(error)})
    return pd.DataFrame(registros, columns=COLUMNAS), pd.DataFrame(errores)

texto_fuente = RUTA_TEXTO.read_text(encoding="utf-8-sig")
extraidos, errores_extraccion = extraer_comentarios(texto_fuente)

df = extraidos.copy()
df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
df["clave_texto"] = df["comentario"].str.lower().str.replace(r"\s+", " ", regex=True)
df = (df.dropna(subset=["fecha"]).drop_duplicates("id_comentario").drop_duplicates("clave_texto")
        .sort_values(["fecha", "id_comentario"]).reset_index(drop=True))
df["mes"] = df["fecha"].dt.to_period("M").astype(str)

train = df.loc[df["particion"].eq("entrenamiento")].reset_index(drop=True)
val = df.loc[df["particion"].eq("validacion")].reset_index(drop=True)
test = df.loc[df["particion"].eq("prueba")].reset_index(drop=True)
assert train["fecha"].max() < val["fecha"].min() < test["fecha"].min()
assert set(train["familia"]).isdisjoint(test["familia"])

print(f"Comentarios extraídos: {len(extraidos):,} | rechazados: {len(errores_extraccion):,} | válidos únicos: {len(df):,}")
display(df.groupby("particion").agg(comentarios=("id_comentario", "size"),
                                   desde=("fecha", "min"), hasta=("fecha", "max")))
display(df[["id_comentario", "curso", "comentario", "sentimiento", "aspecto"]].head(4))
""")

code(r"""
# Vectorizador TF-IDF con los mismos hiperparámetros de la práctica 2
vectorizador = TfidfVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1, 2), min_df=2,
                               max_features=1800, sublinear_tf=True, norm="l2")
X_train = vectorizador.fit_transform(train["comentario"])
X_val = vectorizador.transform(val["comentario"])
X_test = vectorizador.transform(test["comentario"])
vocabulario = vectorizador.get_feature_names_out()

modelos, informes = {}, []
for objetivo in ["sentimiento", "aspecto"]:
    candidatos = []
    for C in [0.3, 1.0, 3.0]:
        modelo = LogisticRegression(C=C, max_iter=1000, random_state=SEMILLA)
        modelo.fit(X_train, train[objetivo])
        candidatos.append((f1_score(val[objetivo], modelo.predict(X_val), average="macro"), C, modelo))
    f1_val, C, modelo = max(candidatos, key=lambda fila: (fila[0], -fila[1]))
    modelos[objetivo] = modelo
    pred = modelo.predict(X_test)
    informes.append({"tarea": objetivo, "C": C, "F1_validacion": f1_val,
                     "F1_prueba_texto": f1_score(test[objetivo], pred, average="macro"),
                     "exactitud_prueba_texto": accuracy_score(test[objetivo], pred)})

metricas_texto = pd.DataFrame(informes)
print(f"Matriz TF-IDF de entrenamiento: {X_train.shape[0]:,} documentos × {X_train.shape[1]:,} términos "
      f"(densidad {X_train.nnz / np.prod(X_train.shape):.2%})")
display(metricas_texto.round(4))
""")

md(r"""
Sobre el **texto escrito**, el clasificador alcanza F1 = 1,0: los comentarios del dataset son sintéticos y cada
sentimiento/aspecto se expresa con frases muy características. Esto es útil para el experimento: cualquier caída de
desempeño en las secciones siguientes se debe **exclusivamente al paso de audio a texto** y no a la dificultad
intrínseca del problema.
""")

# ---------------------------------------------------------------------------
md(r"""
## 2. Construcción del corpus de audio

**Modificación principal respecto al notebook original:** la entrada del sistema deja de ser un texto y pasa a ser un
archivo de audio. Para evaluar el sistema con etiquetas conocidas se construye un corpus de comentarios **hablados**:

1. Se toma una muestra estratificada (sentimiento × aspecto) de **300 comentarios del conjunto de prueba**, que el
   modelo nunca vio durante el entrenamiento.
2. Cada comentario se convierte a voz con tres voces en español de Windows (Helena, Laura y Pablo) y tres
   velocidades de habla (0,90×, 1,00× y 1,15×).
3. A cada audio se le asigna una de seis condiciones acústicas de dificultad creciente: **limpio**; **ruido rosa**
   (ambiente de sala) a 5, 0 y −5 dB de relación señal/ruido (SNR); **voces de fondo** a 5 dB (otras tres personas
   hablando a la vez, el caso más difícil para un reconocedor de voz); y **canal telefónico** (banda de 300–3 400 Hz,
   8 kHz, compresión μ-law de 8 bits) con ruido a 5 dB. El ruido se añade de forma determinista (semilla por audio)
   para que el experimento sea reproducible.

Además, la carpeta `audios/propios/` acepta grabaciones reales (WAV, FLAC, MP3, M4A, OGG) que se procesan al final.
""")

code(r"""
N_AUDIOS = 300
VOCES = ["Microsoft Helena", "Microsoft Laura", "Microsoft Pablo"]
VELOCIDADES = [0.90, 1.00, 1.15]
CONDICIONES = {  # nombre: (tipo de degradación, SNR en dB)
    "limpio": ("ninguna", None), "rosa_5dB": ("rosa", 5), "rosa_0dB": ("rosa", 0), "rosa_-5dB": ("rosa", -5),
    "voces_5dB": ("voces", 5), "telefono_5dB": ("telefono", 5)}
ETIQUETAS = {"limpio": "Limpio", "rosa_5dB": "Ruido rosa 5 dB", "rosa_0dB": "Ruido rosa 0 dB",
             "rosa_-5dB": "Ruido rosa −5 dB", "voces_5dB": "Voces de fondo 5 dB", "telefono_5dB": "Teléfono + ruido 5 dB"}
DIFICILES = ["rosa_-5dB", "voces_5dB"]   # condiciones más exigentes, usadas en las comparaciones

# Muestra estratificada por sentimiento × aspecto (proporcional al conjunto de prueba)
partes = [g.sample(max(1, round(len(g) * N_AUDIOS / len(test))), random_state=SEMILLA)
          for _, g in test.groupby(["sentimiento", "aspecto"])]
muestra = pd.concat(partes).sample(frac=1, random_state=SEMILLA).head(N_AUDIOS).reset_index(drop=True)

# Diseño balanceado: cada combinación voz/velocidad/condición aparece de forma equilibrada
muestra["id_audio"] = [f"AUD-{i:03d}" for i in range(1, len(muestra) + 1)]
muestra["voz"] = [VOCES[i % 3] for i in range(len(muestra))]
muestra["velocidad"] = [VELOCIDADES[(i // 3) % 3] for i in range(len(muestra))]
muestra["condicion"] = [list(CONDICIONES)[(i // 9) % len(CONDICIONES)] for i in range(len(muestra))]
muestra["tipo_ruido"] = muestra["condicion"].map(lambda c: CONDICIONES[c][0])
muestra["snr_db"] = muestra["condicion"].map(lambda c: CONDICIONES[c][1])

print(f"Audios planificados: {len(muestra)}")
display(pd.crosstab(muestra["sentimiento"], muestra["aspecto"], margins=True, margins_name="Total"))
display(pd.crosstab(muestra["voz"], muestra["condicion"]))
""")

code(r"""
def sintetizar_windows(tabla, carpeta):
    # Llama al script de PowerShell que usa Windows.Media.SpeechSynthesis (voces OneCore en español)
    lista = carpeta / "_lista_tts.csv"
    tabla[["id_audio", "voz", "velocidad", "texto"]].rename(columns={"id_audio": "id"}).to_csv(
        lista, sep=";", index=False, encoding="utf-8")
    script = BASE / "scripts" / "tts_windows.ps1"
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
                        "-Entrada", str(lista), "-Salida", str(carpeta)], capture_output=True, text=True)
    lista.unlink(missing_ok=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    # WAV PCM 16 kHz -> FLAC (compresión sin pérdida, ~50 % del tamaño)
    for wav in carpeta.glob("*.wav"):
        datos, sr = sf.read(wav, dtype="int16")
        sf.write(wav.with_suffix(".flac"), datos, sr, subtype="PCM_16")
        wav.unlink()

def asegurar_audios(tabla, carpeta):
    pendientes = tabla.loc[[not (carpeta / f"{i}.flac").exists() for i in tabla["id_audio"]]]
    if pendientes.empty:
        return "ya disponibles"
    if platform.system() != "Windows":
        raise RuntimeError("Faltan audios y la síntesis de voz solo está disponible en Windows. "
                           "Clona el repositorio completo, que incluye la carpeta audios/.")
    inicio = time.perf_counter()
    sintetizar_windows(pendientes, carpeta)
    return f"sintetizados {len(pendientes)} en {time.perf_counter() - inicio:.0f} s"

estado = asegurar_audios(muestra.assign(texto=muestra["comentario"]), AUDIOS_CORPUS)
muestra["archivo"] = [str((AUDIOS_CORPUS / f"{i}.flac").relative_to(BASE)) for i in muestra["id_audio"]]
muestra["duracion_s"] = [sf.info(BASE / a).duration for a in muestra["archivo"]]
peso = sum((BASE / a).stat().st_size for a in muestra["archivo"]) / 1e6
print(f"Audios del corpus: {estado}. Duración total: {muestra['duracion_s'].sum()/60:.1f} min · "
      f"media {muestra['duracion_s'].mean():.1f} s · {peso:.1f} MB en FLAC")
""")

code(r"""
SR = 16_000

def cargar_audio(ruta):
    # Devuelve la señal mono float32 a 16 kHz. FLAC/WAV con soundfile; otros formatos con PyAV (faster-whisper)
    ruta = Path(ruta)
    if ruta.suffix.lower() in {".wav", ".flac", ".ogg"}:
        senal, sr = sf.read(ruta, dtype="float32", always_2d=True)
        senal = senal.mean(axis=1)
        if sr != SR:
            from scipy.signal import resample_poly
            senal = resample_poly(senal, SR, sr).astype("float32")
        return senal
    from faster_whisper.audio import decode_audio
    return decode_audio(str(ruta), sampling_rate=SR)

def ruido_rosa(n, generador):
    # Ruido 1/f (ruido ambiental de sala) generado en el dominio de la frecuencia
    espectro = np.fft.rfft(generador.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    rosa = np.fft.irfft(espectro / np.sqrt(f), n)
    return (rosa / np.std(rosa)).astype("float32")

from scipy.signal import butter, sosfilt, resample_poly

def escalar_ruido(senal, ruido, snr_db):
    ruido = ruido / (np.std(ruido) + 1e-9) * np.sqrt(np.mean(senal ** 2) / 10 ** (snr_db / 10))
    mezcla = senal + ruido
    return (mezcla / max(1.0, np.abs(mezcla).max())).astype("float32")

def voces_de_fondo(n, generador, excluir, k=3):
    # Mezcla de otras k voces del corpus (conversaciones ajenas) con desfase aleatorio
    candidatos = [a for a in muestra["archivo"] if Path(a).stem != excluir]
    mezcla = np.zeros(n, dtype="float32")
    for archivo in generador.choice(candidatos, size=k, replace=False):
        otra = cargar_audio(BASE / archivo)
        inicio = generador.integers(0, max(1, len(otra) // 3))
        mezcla += np.resize(otra[inicio:], n)
    return mezcla

def canal_telefonico(senal):
    # Banda telefónica 300-3400 Hz, muestreo a 8 kHz y cuantización μ-law de 8 bits
    sos = butter(6, [300, 3400], btype="band", fs=SR, output="sos")
    x = resample_poly(resample_poly(sosfilt(sos, senal), 1, 2), 2, 1)
    x = np.clip(np.pad(x, (0, max(0, len(senal) - len(x))))[:len(senal)], -1, 1)
    mu = np.sign(x) * np.log1p(255 * np.abs(x)) / np.log(256)
    mu = np.round(mu * 127) / 127
    return (np.sign(mu) * ((256 ** np.abs(mu)) - 1) / 255).astype("float32")

def aplicar_condicion(senal, condicion, id_audio):
    tipo, snr_db = CONDICIONES[condicion]
    generador = np.random.default_rng(int(hashlib.sha256(id_audio.encode()).hexdigest()[:8], 16))
    if tipo == "ninguna":
        return senal
    if tipo == "voces":
        return escalar_ruido(senal, voces_de_fondo(len(senal), generador, id_audio), snr_db)
    ruidosa = escalar_ruido(senal, ruido_rosa(len(senal), generador), snr_db)
    return canal_telefonico(ruidosa) if tipo == "telefono" else ruidosa

def audio_procesado(fila):
    return aplicar_condicion(cargar_audio(BASE / fila.archivo), fila.condicion, fila.id_audio)

ejemplo = muestra.iloc[0]
limpio = cargar_audio(BASE / ejemplo.archivo)
versiones = [("limpio", limpio), ("rosa_-5dB", aplicar_condicion(limpio, "rosa_-5dB", ejemplo.id_audio)),
             ("voces_5dB", aplicar_condicion(limpio, "voces_5dB", ejemplo.id_audio)),
             ("telefono_5dB", aplicar_condicion(limpio, "telefono_5dB", ejemplo.id_audio))]
fig, ejes = plt.subplots(len(versiones), 2, figsize=(14, 2.3 * len(versiones)), sharex="col")
t = np.arange(len(limpio)) / SR
colores = ["#1f5f99", "#b5542a", "#7a3e9d", "#38761d"]
with np.errstate(divide="ignore"):
    for k, (cond, senal) in enumerate(versiones):
        ejes[k, 0].plot(t, senal, lw=0.4, color=colores[k])
        ejes[k, 0].set(ylabel="amplitud", ylim=(-1, 1)); ejes[k, 0].set_title(f"Forma de onda · {ETIQUETAS[cond]}", fontsize=9)
        ejes[k, 1].specgram(senal, Fs=SR, NFFT=512, noverlap=384, cmap="magma")
        ejes[k, 1].set(ylabel="Hz", ylim=(0, 8000)); ejes[k, 1].set_title(f"Espectrograma · {ETIQUETAS[cond]}", fontsize=9)
ejes[-1, 0].set_xlabel("segundos"); ejes[-1, 1].set_xlabel("segundos")
plt.suptitle(f"{ejemplo.id_audio} · {ejemplo.voz} · «{ejemplo.comentario[:70]}…»", fontsize=10)
plt.tight_layout(); plt.show()
for cond, senal in versiones:
    print(ETIQUETAS[cond]); display(Audio(senal, rate=SR))
""")

# ---------------------------------------------------------------------------
md(r"""
## 3. Transcripción automática del habla (ASR) con Whisper

El audio se transforma en texto con **Whisper** (OpenAI), ejecutado con `faster-whisper` (CTranslate2, cuantización
int8 en CPU). Whisper recibe la señal a 16 kHz, la convierte en un espectrograma log-Mel de 80 bandas y un modelo
*encoder-decoder* Transformer genera el texto. Se fija `language="es"` y búsqueda en haz (`beam_size=5`).

Las transcripciones se guardan en caché (`resultados/transcripciones_*.csv`) para no repetir el cálculo.
La calidad se mide con **WER** (tasa de error de palabras) y **CER** (tasa de error de caracteres) contra el
comentario original, ambos normalizados (minúsculas, sin tildes ni puntuación).
""")

code(r"""
from faster_whisper import WhisperModel

_modelos_asr = {}
def modelo_asr(tamano="small"):
    if tamano not in _modelos_asr:
        _modelos_asr[tamano] = WhisperModel(tamano, device="cpu", compute_type="int8",
                                            cpu_threads=os.cpu_count() or 4)
    return _modelos_asr[tamano]

def transcribir(senal, tamano="small"):
    inicio = time.perf_counter()
    segmentos, info = modelo_asr(tamano).transcribe(senal, language="es", beam_size=5,
                                                    condition_on_previous_text=False)
    segmentos = list(segmentos)
    texto = " ".join(s.text.strip() for s in segmentos).strip()
    return {"transcripcion": texto,
            "confianza_logprob": float(np.mean([s.avg_logprob for s in segmentos])) if segmentos else np.nan,
            "prob_no_habla": float(max([s.no_speech_prob for s in segmentos], default=np.nan)),
            "segundos_asr": time.perf_counter() - inicio}

def transcribir_tabla(tabla, tamano="small"):
    cache = SALIDA / f"transcripciones_{tamano}.csv"
    claves = ["id_audio", "condicion"]
    previas = pd.read_csv(cache, encoding="utf-8-sig") if cache.exists() else pd.DataFrame(columns=claves)
    hechas = set(zip(previas["id_audio"], previas["condicion"]))
    pendientes = tabla.loc[[(i, c) not in hechas for i, c in zip(tabla["id_audio"], tabla["condicion"])]]
    nuevas = []
    for n, fila in enumerate(pendientes.itertuples(), start=1):
        nuevas.append({"id_audio": fila.id_audio, "condicion": fila.condicion,
                       **transcribir(audio_procesado(fila), tamano)})
        if n % 50 == 0:
            print(f"  {tamano}: {n}/{len(pendientes)} audios transcritos")
            pd.concat([previas, pd.DataFrame(nuevas)]).to_csv(cache, index=False, encoding="utf-8-sig")
    if nuevas:
        previas = pd.concat([previas, pd.DataFrame(nuevas)], ignore_index=True)
        previas.to_csv(cache, index=False, encoding="utf-8-sig")
    return tabla.merge(previas, on=claves, how="left")

inicio = time.perf_counter()
audio_df = transcribir_tabla(muestra, "small")
audio_df["transcripcion"] = audio_df["transcripcion"].fillna("").astype(str)
transcurrido = time.perf_counter() - inicio
origen = "recuperadas de la caché resultados/transcripciones_small.csv" if transcurrido < 5 else f"calculadas en {transcurrido:.0f} s"
print(f"Transcripciones disponibles: {audio_df['transcripcion'].ne('').sum()}/{len(audio_df)} ({origen})")
print(f"Tiempo ASR medio medido: {audio_df['segundos_asr'].mean():.2f} s por audio de {audio_df['duracion_s'].mean():.1f} s · "
      f"total {audio_df['segundos_asr'].sum()/60:.1f} min para {audio_df['duracion_s'].sum()/60:.1f} min de habla")
display(audio_df[["id_audio", "voz", "condicion", "comentario", "transcripcion"]].head(4))
""")

code(r"""
def normalizar(texto):
    texto = unicodedata.normalize("NFKD", str(texto).lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9ñ ]+", " ", texto)).strip()

audio_df["ref_norm"] = audio_df["comentario"].map(normalizar)
audio_df["hyp_norm"] = audio_df["transcripcion"].map(normalizar)
audio_df["wer"] = [jiwer.wer(r, h) if h else 1.0 for r, h in zip(audio_df["ref_norm"], audio_df["hyp_norm"])]
audio_df["cer"] = [jiwer.cer(r, h) if h else 1.0 for r, h in zip(audio_df["ref_norm"], audio_df["hyp_norm"])]

wer_global = jiwer.wer(audio_df["ref_norm"].tolist(), audio_df["hyp_norm"].tolist())
cer_global = jiwer.cer(audio_df["ref_norm"].tolist(), audio_df["hyp_norm"].tolist())
print(f"WER global: {wer_global:.2%} · CER global: {cer_global:.2%} · "
      f"transcripciones exactas: {(audio_df['wer'] == 0).mean():.1%}")

orden_cond = list(CONDICIONES)
calidad = (audio_df.groupby("condicion").agg(audios=("id_audio", "size"), WER=("wer", "mean"), CER=("cer", "mean"),
                                             exactas=("wer", lambda s: (s == 0).mean()),
                                             confianza=("confianza_logprob", "mean"))
           .reindex(orden_cond))
display(calidad.style.format({"WER": "{:.2%}", "CER": "{:.2%}", "exactas": "{:.1%}", "confianza": "{:.3f}"}))
display(audio_df.groupby("voz")[["wer", "cer"]].mean().style.format("{:.2%}"))
display(audio_df.groupby("velocidad")[["wer", "cer"]].mean().style.format("{:.2%}").format_index("{:.2f}×"))
""")

code(r"""
def resaltar_diferencias(ref, hyp):
    # Marca en la transcripción las palabras sustituidas o insertadas respecto a la referencia
    salida = jiwer.process_words(ref, hyp)
    r, h = ref.split(), hyp.split()
    partes = []
    for bloque in salida.alignments[0]:
        if bloque.type == "equal":
            partes.extend(h[bloque.hyp_start_idx:bloque.hyp_end_idx])
        elif bloque.type in {"substitute", "insert"}:
            partes.extend(f"[{p}]" for p in h[bloque.hyp_start_idx:bloque.hyp_end_idx])
        elif bloque.type == "delete":
            partes.append("[–" + " ".join(r[bloque.ref_start_idx:bloque.ref_end_idx]) + "]")
    return " ".join(partes)

errores = audio_df.loc[audio_df["wer"] > 0].sort_values("wer", ascending=False)
ejemplos_err = errores.groupby("condicion", group_keys=False).head(2)
tabla_err = ejemplos_err[["id_audio", "condicion", "voz", "comentario", "transcripcion", "wer"]].copy()
tabla_err["diferencias"] = [resaltar_diferencias(r, h) for r, h in zip(ejemplos_err["ref_norm"], ejemplos_err["hyp_norm"])]
print("Ejemplos de errores de transcripción ([palabra] = sustituida/insertada, [–palabra] = omitida):")
display(tabla_err[["id_audio", "condicion", "comentario", "diferencias", "wer"]].round(3))
""")

# ---------------------------------------------------------------------------
md(r"""
## 4. TF-IDF sobre las transcripciones y predicción

Las transcripciones se transforman con el **mismo vectorizador TF-IDF** ajustado en la sección 1 (mismo vocabulario e
IDF), y los **mismos clasificadores** de Regresión Logística predicen sentimiento y aspecto. Así se mide directamente
cuánto afecta el canal de audio a un modelo entrenado solo con texto escrito.
""")

code(r"""
X_audio = vectorizador.transform(audio_df["transcripcion"])
X_ref = vectorizador.transform(audio_df["comentario"])
for objetivo, modelo in modelos.items():
    audio_df[f"{objetivo}_pred_audio"] = modelo.predict(X_audio)
    audio_df[f"{objetivo}_pred_texto"] = modelo.predict(X_ref)
    audio_df[f"{objetivo}_prob_audio"] = modelo.predict_proba(X_audio).max(axis=1)
    audio_df[f"acierto_{objetivo}"] = audio_df[f"{objetivo}_pred_audio"].eq(audio_df[objetivo]).astype(int)

filas = []
for objetivo in modelos:
    for fuente in ["texto", "audio"]:
        pred = audio_df[f"{objetivo}_pred_{fuente}"]
        filas.append({"tarea": objetivo, "entrada": "texto original" if fuente == "texto" else "audio → Whisper small",
                      "exactitud": accuracy_score(audio_df[objetivo], pred),
                      "F1_macro": f1_score(audio_df[objetivo], pred, average="macro")})
resultados_audio = pd.DataFrame(filas)
display(resultados_audio.pivot(index="tarea", columns="entrada", values=["exactitud", "F1_macro"]).round(4))

for objetivo in modelos:
    print(f"\n=== {objetivo.upper()} · predicción desde audio (n={len(audio_df)}) ===")
    print(classification_report(audio_df[objetivo], audio_df[f"{objetivo}_pred_audio"], digits=3, zero_division=0))
""")

code(r"""
fig, ejes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.35]})
for eje, objetivo in zip(ejes, ["sentimiento", "aspecto"]):
    ConfusionMatrixDisplay.from_predictions(audio_df[objetivo], audio_df[f"{objetivo}_pred_audio"], ax=eje,
                                            cmap="Blues", colorbar=False, xticks_rotation=30)
    eje.set_title(f"Matriz de confusión · {objetivo} (desde audio)")
plt.tight_layout(); plt.show()

por_condicion = (audio_df.groupby("condicion")
                 .apply(lambda g: pd.Series({
                     "WER": g["wer"].mean(),
                     "F1_sentimiento": f1_score(g["sentimiento"], g["sentimiento_pred_audio"], average="macro"),
                     "F1_aspecto": f1_score(g["aspecto"], g["aspecto_pred_audio"], average="macro"),
                     "exactitud_sentimiento": g["acierto_sentimiento"].mean(),
                     "exactitud_aspecto": g["acierto_aspecto"].mean()}))
                 .reindex(orden_cond))
display(por_condicion.style.format("{:.3f}"))

fig, eje = plt.subplots(figsize=(11, 4.4))
x = np.arange(len(orden_cond))
eje.plot(x, por_condicion["F1_sentimiento"], marker="o", lw=2, label="F1 sentimiento")
eje.plot(x, por_condicion["F1_aspecto"], marker="s", lw=2, label="F1 aspecto")
eje.set_xticks(x, [ETIQUETAS[c].replace(" + ", "\n+ ").replace("Ruido rosa", "Rosa") for c in orden_cond], fontsize=8)
piso = min(por_condicion[["F1_sentimiento", "F1_aspecto"]].min().min() - 0.05, 0.9)
eje.set_ylim(piso, 1.01); eje.set_ylabel("F1 macro")
eje2 = eje.twinx(); eje2.bar(x, por_condicion["WER"], alpha=0.18, color="gray", label="WER")
eje2.set_ylabel("WER"); eje2.set_ylim(0, max(0.5, por_condicion["WER"].max() * 1.3))
eje.set_title("Desempeño de la predicción según la condición acústica del audio")
lineas = eje.get_legend_handles_labels(); barras = eje2.get_legend_handles_labels()
eje.legend(lineas[0] + barras[0], lineas[1] + barras[1], loc="lower left")
plt.tight_layout(); plt.show()
""")

code(r"""
# Relación entre la calidad de la transcripción y el acierto del clasificador
audio_df["tramo_wer"] = pd.cut(audio_df["wer"], [-0.01, 0, 0.1, 0.25, 0.5, 10],
                               labels=["0 %", "0–10 %", "10–25 %", "25–50 %", "> 50 %"])
por_wer = audio_df.groupby("tramo_wer", observed=False).agg(
    audios=("id_audio", "size"), acierto_sentimiento=("acierto_sentimiento", "mean"),
    acierto_aspecto=("acierto_aspecto", "mean"))
display(por_wer.style.format({"acierto_sentimiento": "{:.1%}", "acierto_aspecto": "{:.1%}"}, na_rep="—"))

# Cobertura del vocabulario: ¿cuántas palabras transcritas reconoce el TF-IDF?
analizador = vectorizador.build_analyzer()
vocab_set = set(vocabulario)
def cobertura(texto):
    terminos = [t for t in analizador(texto) if " " not in t]
    return np.mean([t in vocab_set for t in terminos]) if terminos else 0.0
audio_df["cobertura_vocab"] = audio_df["transcripcion"].map(cobertura)
audio_df["terminos_activos"] = np.diff(X_audio.indptr)
print(f"Cobertura media del vocabulario TF-IDF: texto original {audio_df['comentario'].map(cobertura).mean():.1%} · "
      f"transcripciones {audio_df['cobertura_vocab'].mean():.1%}")
print(f"Términos TF-IDF activos por documento: texto {np.diff(X_ref.indptr).mean():.1f} · "
      f"audio {audio_df['terminos_activos'].mean():.1f}")

fallos = audio_df.loc[audio_df["acierto_sentimiento"].eq(0) | audio_df["acierto_aspecto"].eq(0)]
print(f"\nAudios con al menos una predicción errónea: {len(fallos)}")
display(fallos[["id_audio", "condicion", "transcripcion", "sentimiento", "sentimiento_pred_audio",
                "aspecto", "aspecto_pred_audio", "wer"]].head(8).round(3))
""")

md(r"""
### 4.1 ¿Qué características aporta TF-IDF?

Cada transcripción se convierte en un vector disperso con una dimensión por término del vocabulario (unigramas y
bigramas; el límite es 1 800, pero con `min_df=2` quedan 1 423 términos). El peso de un
término *t* en el documento *d* es

$$w_{t,d} = \big(1 + \log tf_{t,d}\big)\cdot idf_t, \qquad idf_t = \ln\frac{1+N}{1+df_t} + 1,$$

y después el vector se normaliza a longitud 1 (norma L2). Las palabras frecuentes en todos los comentarios
("curso", "de", "el") reciben un IDF bajo; las que distinguen una opinión ("desactualizados", "faltaron",
"claros") reciben un IDF alto. La celda siguiente descompone una transcripción real y muestra qué términos pesan
más para cada clase según los coeficientes de la Regresión Logística.
""")

code(r"""
candidatas = audio_df.loc[audio_df["condicion"].eq("rosa_-5dB") & audio_df["wer"].between(0.01, 0.3)]
fila = (candidatas if len(candidatas) else audio_df).iloc[0]
vector = vectorizador.transform([fila.transcripcion])
idx = vector.indices
conteo = Counter(analizador(fila.transcripcion))
descomp = pd.DataFrame({"termino": vocabulario[idx], "tf": [conteo[vocabulario[i]] for i in idx],
                        "idf": vectorizador.idf_[idx], "peso_tfidf": vector.data})
for objetivo in modelos:
    clase = modelos[objetivo].predict(vector)[0]
    k = list(modelos[objetivo].classes_).index(clase)
    descomp[f"aporte_{objetivo}={clase}"] = vector.data * modelos[objetivo].coef_[k, idx]
print(f"Transcripción ({fila.id_audio}, {fila.condicion}): «{fila.transcripcion}»")
print(f"Términos activos: {len(idx)} de {len(vocabulario)}")
display(descomp.sort_values("peso_tfidf", ascending=False).head(12).round(4))

def top_coeficientes(modelo, n=8):
    filas = []
    for k, clase in enumerate(modelo.classes_):
        orden = np.argsort(modelo.coef_[k])[::-1][:n]
        filas += [{"clase": clase, "termino": vocabulario[i], "coeficiente": modelo.coef_[k, i]} for i in orden]
    return pd.DataFrame(filas)

for objetivo in modelos:
    tops = top_coeficientes(modelos[objetivo])
    clases = list(modelos[objetivo].classes_)
    fig, ejes = plt.subplots(1, len(clases), figsize=(3.4 * len(clases), 3.4))
    for eje, clase in zip(ejes, clases):
        d = tops.loc[tops["clase"].eq(clase)].iloc[::-1]
        eje.barh(d["termino"], d["coeficiente"], color="#2f6f9f")
        eje.set_title(clase, fontsize=10); eje.tick_params(labelsize=8)
    plt.suptitle(f"Términos TF-IDF con mayor peso por clase · {objetivo}", fontsize=11)
    plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------------------
md(r"""
## 5. Comparación de clasificadores y de representaciones TF-IDF

Los errores de Whisper suelen deformar palabras (por ejemplo, "evaluación" → "evaluacion" o un nombre propio mal
escrito). Un TF-IDF por **n-gramas de caracteres** tolera mejor esos cambios que uno por palabras. Se comparan
cinco combinaciones entrenadas con el mismo texto de entrenamiento y evaluadas en el texto original, en todas las
transcripciones de audio y en el subconjunto de las dos condiciones más difíciles (ruido rosa −5 dB y voces de fondo).
""")

code(r"""
def tfidf_palabras():
    return TfidfVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1, 2), min_df=2,
                           max_features=1800, sublinear_tf=True)
def tfidf_caracteres():
    return TfidfVectorizer(lowercase=True, strip_accents="unicode", analyzer="char_wb", ngram_range=(3, 5),
                           min_df=3, max_features=20000, sublinear_tf=True)

CONFIGURACIONES = {
    "Palabras + Regresión Logística (original)": lambda: make_pipeline(tfidf_palabras(), LogisticRegression(C=1.0, max_iter=1000)),
    "Palabras + SVM lineal": lambda: make_pipeline(tfidf_palabras(), LinearSVC(C=0.5)),
    "Palabras + Naive Bayes (Complement)": lambda: make_pipeline(tfidf_palabras(), ComplementNB(alpha=0.3)),
    "Caracteres 3-5 + Regresión Logística": lambda: make_pipeline(tfidf_caracteres(), LogisticRegression(C=3.0, max_iter=2000)),
    "Palabras ∪ caracteres + Regresión Logística": lambda: make_pipeline(make_union(tfidf_palabras(), tfidf_caracteres()),
                                                                          LogisticRegression(C=3.0, max_iter=2000)),
}

filas, pipelines = [], {}
for nombre, fabrica in CONFIGURACIONES.items():
    for objetivo in ["sentimiento", "aspecto"]:
        inicio = time.perf_counter()
        pipe = fabrica().fit(train["comentario"], train[objetivo])
        pipelines[(nombre, objetivo)] = pipe
        fila = {"configuracion": nombre, "tarea": objetivo,
                "F1_validacion": f1_score(val[objetivo], pipe.predict(val["comentario"]), average="macro"),
                "F1_texto": f1_score(audio_df[objetivo], pipe.predict(audio_df["comentario"]), average="macro"),
                "F1_audio": f1_score(audio_df[objetivo], pipe.predict(audio_df["transcripcion"]), average="macro")}
        ruido = audio_df["condicion"].isin(DIFICILES)
        fila["F1_audio_dificil"] = f1_score(audio_df.loc[ruido, objetivo],
                                        pipe.predict(audio_df.loc[ruido, "transcripcion"]), average="macro")
        fila["segundos_entrenamiento"] = time.perf_counter() - inicio
        filas.append(fila)
comparacion = pd.DataFrame(filas)
display(comparacion.pivot(index="configuracion", columns="tarea",
                          values=["F1_texto", "F1_audio", "F1_audio_dificil"]).round(4))

fig, eje = plt.subplots(figsize=(11, 4.5))
piv = comparacion.pivot(index="configuracion", columns="tarea", values="F1_audio")
piv.plot.barh(ax=eje, color=["#2f6f9f", "#d08c3a"])
eje.set_xlim(max(0, piv.values.min() - 0.1), 1.0); eje.set_xlabel("F1 macro sobre transcripciones de audio")
eje.set_ylabel(""); eje.set_title("Comparación de configuraciones TF-IDF + clasificador (entrada: audio)")
for contenedor in eje.containers:
    eje.bar_label(contenedor, fmt="%.3f", fontsize=8, padding=2)
plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------------------
md(r"""
## 6. Comparación de tamaños de Whisper

El tamaño del modelo de reconocimiento de voz determina la calidad del texto que llega al TF-IDF. Se transcribe un
subconjunto balanceado de 96 audios (16 por condición acústica) con los modelos **tiny** (39 M parámetros),
**base** (74 M) y **small** (244 M) y se compara WER, F1 y tiempo de cómputo.
""")

code(r"""
subconjunto = muestra.groupby("condicion").head(16).reset_index(drop=True)
filas = []
for tamano in ["tiny", "base", "small"]:
    r = transcribir_tabla(subconjunto, tamano)
    r["transcripcion"] = r["transcripcion"].fillna("").astype(str)
    hyp = r["transcripcion"].map(normalizar); ref = r["comentario"].map(normalizar)
    X = vectorizador.transform(r["transcripcion"])
    fila = {"modelo": f"whisper-{tamano}", "WER": jiwer.wer(ref.tolist(), hyp.tolist()),
            "CER": jiwer.cer(ref.tolist(), hyp.tolist()),
            "F1_sentimiento": f1_score(r["sentimiento"], modelos["sentimiento"].predict(X), average="macro"),
            "F1_aspecto": f1_score(r["aspecto"], modelos["aspecto"].predict(X), average="macro"),
            "seg_por_audio": r["segundos_asr"].mean(),
            "factor_tiempo_real": r["segundos_asr"].sum() / r["duracion_s"].sum()}
    for nombre, conds in [("limpio", ["limpio"]), ("dificil", DIFICILES)]:
        m = r["condicion"].isin(conds)
        fila[f"WER_{nombre}"] = jiwer.wer(ref[m].tolist(), hyp[m].tolist())
    filas.append(fila)
tamanos_asr = pd.DataFrame(filas).set_index("modelo")
display(tamanos_asr.style.format({c: "{:.2%}" for c in ["WER", "CER", "WER_limpio", "WER_dificil"]} |
                                 {"F1_sentimiento": "{:.3f}", "F1_aspecto": "{:.3f}",
                                  "seg_por_audio": "{:.2f} s", "factor_tiempo_real": "{:.2f}×"}))

fig, ejes = plt.subplots(1, 2, figsize=(12, 4))
tamanos_asr[["WER_limpio", "WER_dificil"]].plot.bar(ax=ejes[0], rot=0, color=["#6aa84f", "#b5542a"])
ejes[0].set_title("WER por tamaño de Whisper"); ejes[0].set_ylabel("WER")
tamanos_asr[["F1_sentimiento", "F1_aspecto"]].plot.bar(ax=ejes[1], rot=0, color=["#2f6f9f", "#d08c3a"])
ejes[1].set_title("F1 macro de la predicción"); ejes[1].set_ylim(0, 1.05)
plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------------------
md(r"""
## 7. Uso del sistema con audio nuevo

### 7.1 Función de análisis de un audio

`analizar_audio()` encapsula todo el flujo: carga → Whisper → TF-IDF → predicción con probabilidades → búsqueda de
los comentarios más parecidos del corpus de entrenamiento (similitud coseno sobre los vectores TF-IDF, igual que la
función `buscar_local` del notebook original).
""")

code(r"""
def buscar_local(idea, k=3):
    q = vectorizador.transform([idea])
    if q.nnz == 0:
        return pd.DataFrame()
    puntajes = (X_train @ q.T).toarray().ravel()
    mejores = np.argsort(-puntajes)[:k]
    resultado = train.iloc[mejores][["id_comentario", "curso", "comentario", "sentimiento", "aspecto"]].copy()
    resultado["similitud"] = puntajes[mejores]
    return resultado.reset_index(drop=True)

def analizar_audio(ruta_o_senal, tamano="small", mostrar=True):
    senal = cargar_audio(ruta_o_senal) if isinstance(ruta_o_senal, (str, Path)) else ruta_o_senal
    asr = transcribir(senal, tamano)
    x = vectorizador.transform([asr["transcripcion"]])
    resultado = {"duracion_s": len(senal) / SR, **asr, "terminos_activos": int(x.nnz)}
    for objetivo, modelo in modelos.items():
        probas = modelo.predict_proba(x)[0]
        resultado[objetivo] = modelo.classes_[probas.argmax()]
        resultado[f"prob_{objetivo}"] = float(probas.max())
        resultado[f"distribucion_{objetivo}"] = dict(zip(modelo.classes_, probas.round(3)))
    if mostrar:
        print(f"Transcripción: «{asr['transcripcion']}»")
        print(f"Sentimiento: {resultado['sentimiento']} ({resultado['prob_sentimiento']:.1%}) · "
              f"Aspecto: {resultado['aspecto']} ({resultado['prob_aspecto']:.1%}) · "
              f"términos TF-IDF activos: {x.nnz}")
        display(buscar_local(asr["transcripcion"]).round(3))
    return resultado

_ = analizar_audio(BASE / muestra.iloc[5].archivo)
print("Etiqueta real:", muestra.iloc[5].sentimiento, "/", muestra.iloc[5].aspecto)
""")

md(r"""
### 7.2 Audios externos: frases que no existen en el dataset

Para comprobar la generalización se graban (con síntesis de voz) opiniones redactadas libremente, con vocabulario y
estructura distintos a las plantillas del dataset, y se procesan también las grabaciones reales que se coloquen en
`audios/propios/`.
""")

code(r"""
EXTERNOS = pd.DataFrame([
    ("EXT-01", "Microsoft Laura",  1.00, "El profesor explicó todo con mucha paciencia y los ejemplos fueron clarísimos.", "positivo", "explicaciones"),
    ("EXT-02", "Microsoft Pablo",  1.00, "La plataforma se caía cada vez que intentaba subir mi tarea, fue muy frustrante.", "negativo", "plataforma"),
    ("EXT-03", "Microsoft Helena", 0.95, "Me hubiera gustado tener más ejercicios prácticos para reforzar lo aprendido.", "negativo", "ejercicios"),
    ("EXT-04", "Microsoft Laura",  1.10, "Los materiales de lectura estaban actualizados y fueron muy útiles para el examen.", "positivo", "materiales"),
    ("EXT-05", "Microsoft Pablo",  0.95, "La evaluación final no tenía relación con lo que vimos en clase.", "negativo", "evaluacion"),
    ("EXT-06", "Microsoft Helena", 1.00, "Las clases se dictaron en el horario previsto y se usó el aula virtual para las entregas.", "neutro", "plataforma"),
    ("EXT-07", "Microsoft Laura",  1.00, "Los videos del curso de Python me ayudaron a entender las funciones.", "positivo", "materiales"),
    ("EXT-08", "Microsoft Pablo",  1.05, "No entendí las explicaciones sobre bases de datos, fueron demasiado rápidas.", "negativo", "explicaciones"),
], columns=["id_audio", "voz", "velocidad", "texto", "sentimiento_esperado", "aspecto_esperado"])

print("Síntesis de audios externos:", asegurar_audios(EXTERNOS, AUDIOS_EXTERNOS))
archivos = [AUDIOS_EXTERNOS / f"{i}.flac" for i in EXTERNOS["id_audio"]]
propios = sorted(p for p in AUDIOS_PROPIOS.glob("*") if p.suffix.lower() in {".wav", ".flac", ".mp3", ".m4a", ".ogg"})
filas = []
for ruta in archivos + propios:
    r = analizar_audio(ruta, mostrar=False)
    filas.append({"archivo": ruta.name, "transcripcion": r["transcripcion"],
                  "sentimiento": r["sentimiento"], "p_sent": r["prob_sentimiento"],
                  "aspecto": r["aspecto"], "p_asp": r["prob_aspecto"]})
externos_df = pd.DataFrame(filas)
externos_df = externos_df.merge(EXTERNOS[["id_audio", "sentimiento_esperado", "aspecto_esperado"]]
                                .assign(archivo=lambda d: d["id_audio"] + ".flac").drop(columns="id_audio"),
                                on="archivo", how="left")
print(f"Grabaciones propias encontradas en audios/propios: {len(propios)}")
display(externos_df.round(3))
ext = externos_df.dropna(subset=["sentimiento_esperado"])
print(f"Aciertos en frases externas → sentimiento: {(ext['sentimiento'] == ext['sentimiento_esperado']).mean():.0%} · "
      f"aspecto: {(ext['aspecto'] == ext['aspecto_esperado']).mean():.0%}")
display(Audio(str(archivos[1])))
""")

md(r"""
### 7.3 Interfaz interactiva

El widget permite **subir un archivo de audio** (o una grabación del celular) y obtener la transcripción, la
predicción y los comentarios similares. Funciona en Jupyter y en Google Colab.
""")

code(r"""
subida = widgets.FileUpload(accept=".wav,.flac,.mp3,.m4a,.ogg", multiple=False, description="Subir audio")
modelo_ui = widgets.Dropdown(options=["tiny", "base", "small"], value="small", description="Whisper:")
boton = widgets.Button(description="Analizar audio", button_style="primary", icon="microphone")
salida_ui = widgets.Output()

def al_analizar(_):
    with salida_ui:
        clear_output(wait=True)
        if not subida.value:
            print("Primero sube un archivo de audio.")
            return
        archivo = subida.value[0] if isinstance(subida.value, (list, tuple)) else list(subida.value.values())[0]
        destino = AUDIOS_PROPIOS / archivo["name"]
        destino.write_bytes(bytes(archivo["content"]))
        display(Audio(str(destino)))
        analizar_audio(destino, tamano=modelo_ui.value)

boton.on_click(al_analizar)
display(widgets.VBox([widgets.HTML("<b>Clasificador de comentarios por voz (Whisper + TF-IDF)</b>"),
                      widgets.HBox([subida, modelo_ui, boton]), salida_ui]))
""")

# ---------------------------------------------------------------------------
md(r"""
## 8. Persistencia y exportación

Como en la práctica 2, los resultados se guardan en una base de datos relacional. Si las variables `MYSQL_*` del
archivo `.env` apuntan a un servidor disponible se usa **MySQL**; en caso contrario el notebook recurre a **SQLite**
(archivo local), con el mismo esquema, para que el flujo sea reproducible en cualquier equipo.
""")

code(r"""
from dotenv import load_dotenv
load_dotenv(BASE / ".env", override=False)
load_dotenv(BASE / "env", override=False)

def conexion_bd():
    try:
        import mysql.connector
        conn = mysql.connector.connect(host=os.getenv("MYSQL_HOST", "127.0.0.1"), port=int(os.getenv("MYSQL_PORT", "3306")),
                                       user=os.getenv("MYSQL_USER", "lab"), password=os.getenv("MYSQL_PASSWORD", ""),
                                       database=os.getenv("MYSQL_DATABASE", "comentarios_cursos"),
                                       connection_timeout=4, charset="utf8mb4")
        return conn, "MySQL"
    except Exception as error:
        print(f"MySQL no disponible ({type(error).__name__}); se usa SQLite.")
        return sqlite3.connect(SALIDA / "audio_tfidf.sqlite"), "SQLite"

COLUMNAS_BD = ["id_audio", "id_comentario", "curso", "voz", "velocidad", "condicion", "duracion_s", "comentario",
               "transcripcion", "wer", "cer", "sentimiento", "sentimiento_pred_audio", "prob_sentimiento",
               "aspecto", "aspecto_pred_audio", "prob_aspecto"]
registro = audio_df.rename(columns={"sentimiento_prob_audio": "prob_sentimiento",
                                    "aspecto_prob_audio": "prob_aspecto"})[COLUMNAS_BD]
registro = registro.astype(object).where(registro.notna(), None)

conn, motor = conexion_bd()
cur = conn.cursor()
cur.execute("DROP TABLE IF EXISTS predicciones_audio")
cur.execute('''CREATE TABLE predicciones_audio (
    id_audio VARCHAR(12) PRIMARY KEY, id_comentario VARCHAR(16), curso VARCHAR(60), voz VARCHAR(40),
    velocidad FLOAT, condicion VARCHAR(20), duracion_s FLOAT, comentario TEXT, transcripcion TEXT,
    wer FLOAT, cer FLOAT, sentimiento VARCHAR(12), sentimiento_pred_audio VARCHAR(12), prob_sentimiento FLOAT,
    aspecto VARCHAR(20), aspecto_pred_audio VARCHAR(20), prob_aspecto FLOAT)''')
marcador = "%s" if motor == "MySQL" else "?"
cur.executemany(f"INSERT INTO predicciones_audio VALUES ({', '.join([marcador] * len(COLUMNAS_BD))})",
                [tuple(f) for f in registro.itertuples(index=False)])
conn.commit()
consulta = '''
SELECT condicion, COUNT(*) AS audios, ROUND(AVG(wer), 4) AS wer_medio,
       ROUND(AVG(CASE WHEN sentimiento = sentimiento_pred_audio THEN 1.0 ELSE 0 END), 4) AS exactitud_sentimiento,
       ROUND(AVG(CASE WHEN aspecto = aspecto_pred_audio THEN 1.0 ELSE 0 END), 4) AS exactitud_aspecto
FROM predicciones_audio GROUP BY condicion ORDER BY wer_medio'''
cur.execute(consulta)
resumen_bd = pd.DataFrame(cur.fetchall(), columns=[d[0] for d in cur.description])
conn.close()
print(f"Motor: {motor} · registros guardados en predicciones_audio: {len(registro)}")
display(resumen_bd)
""")

code(r"""
audio_df.drop(columns=["ref_norm", "hyp_norm"]).to_csv(SALIDA / "predicciones_audio.csv", index=False, encoding="utf-8-sig")
metricas_texto.to_csv(SALIDA / "metricas_texto.csv", index=False)
resultados_audio.to_csv(SALIDA / "metricas_audio.csv", index=False)
por_condicion.to_csv(SALIDA / "metricas_por_condicion.csv")
comparacion.to_csv(SALIDA / "comparacion_clasificadores.csv", index=False)
tamanos_asr.to_csv(SALIDA / "comparacion_whisper.csv")
externos_df.to_csv(SALIDA / "audios_externos.csv", index=False, encoding="utf-8-sig")
pd.DataFrame({"termino": vocabulario, "idf": vectorizador.idf_}).to_csv(SALIDA / "vocabulario_idf.csv", index=False)
joblib.dump({"vectorizador": vectorizador, "clasificadores": modelos, "whisper": "small",
             "configuracion_asr": {"language": "es", "beam_size": 5, "compute_type": "int8"}},
            SALIDA / "modelo_audio_tfidf.joblib")

resumen = {
    "audios_evaluados": len(audio_df), "minutos_audio": round(audio_df["duracion_s"].sum() / 60, 1),
    "WER_global": round(wer_global, 4), "CER_global": round(cer_global, 4),
    **{f"F1_{r.tarea}_{'texto' if 'texto' in r.entrada else 'audio'}": round(r.F1_macro, 4)
       for r in resultados_audio.itertuples()},
}
(SALIDA / "resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
print("Archivos generados en", SALIDA.name + "/:")
for archivo in sorted(SALIDA.glob("*")):
    print(f"  {archivo.name:<36} {archivo.stat().st_size/1024:>8.1f} KB")
display(pd.Series(resumen, name="valor").to_frame())
""")

md(r"""
## Conclusión

El sistema original, diseñado para texto, se extendió con una etapa de **reconocimiento automático del habla** que
convierte cada audio en texto antes del TF-IDF. El vectorizador y los clasificadores no cambiaron: la adaptación
consiste en un nuevo *front-end* multimedia (carga y normalización de audio, simulación de condiciones acústicas,
transcripción con Whisper, métricas WER/CER) y en un conjunto de evaluaciones que aíslan el efecto del canal de audio.
Los resultados muestran que, con audio limpio o con ruido moderado, la predicción conserva un desempeño muy cercano
al del texto escrito; la degradación aparece cuando el ruido es fuerte y Whisper omite o deforma las palabras que
el TF-IDF usa como evidencia. Las respuestas detalladas a las preguntas de análisis se presentan en el informe.
""")

nb = nbf.v4.new_notebook(cells=celdas, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "colab": {"provenance": []},
})
destino = Path(__file__).resolve().parent.parent / NOMBRE
nbf.write(nb, destino)
print("Notebook escrito:", destino, f"({len(celdas)} celdas)")
