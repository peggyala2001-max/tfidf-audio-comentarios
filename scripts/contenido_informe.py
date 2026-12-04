"""Texto del informe. `escribir(g)` recibe las utilidades y datos de construir_informe.py."""


def escribir(g):
    h1, h2, h3, par, vineta, numerada = g["h1"], g["h2"], g["h3"], g["par"], g["vineta"], g["numerada"]
    tabla, figura, captura, codigo, salto = g["tabla"], g["figura"], g["captura"], g["codigo"], g["salto_pagina"]
    pct, num, D, FIG = g["pct"], g["num"], g["D"], g["FIG"]
    REPO, COLAB, NOTEBOOK = g["REPO"], g["COLAB"], g["NOTEBOOK"]
    doc = g["doc"]

    cond, comp, wh, R = D["cond"], D["comp"], D["whisper"], D["resumen"]
    f1 = D["f1"]
    etiqueta_cond = {"limpio": "Limpio", "rosa_5dB": "Ruido rosa 5 dB", "rosa_0dB": "Ruido rosa 0 dB",
                     "rosa_-5dB": "Ruido rosa −5 dB", "voces_5dB": "Voces de fondo 5 dB", "telefono_5dB": "Teléfono + ruido 5 dB"}
    peor = cond["F1_sentimiento"].idxmin()

    # ------------------------------------------------------------------ índice
    from docx.shared import Pt
    salto()
    h1("Contenido")
    indice = ["1. Introducción", "2. Objetivos", "3. Marco Teórico", "4. Desarrollo del Proyecto Aplicado",
              "5. Respuestas a las preguntas de análisis", "6. Conclusiones", "7. Recomendaciones",
              "8. Referencias", "Anexo A. Enlaces de entrega y reproducción"]
    for linea in indice:
        p = doc.add_paragraph(); r = p.add_run(linea); r.bold = True; r.font.size = Pt(10.5)
    salto()

    # ------------------------------------------------------------------ 1
    h1("1. Introducción")
    par("Las instituciones educativas recogen la opinión de sus estudiantes por canales cada vez más variados: "
        "formularios escritos, mensajes de voz, grabaciones de clases o entrevistas breves al final de un módulo. "
        "Una parte creciente de esa información llega como **audio**, un dato no estructurado que no puede "
        "procesarse directamente con las técnicas de minería de texto vistas en el módulo.")
    par("En la Tarea Práctica N.º 2 se construyó un sistema que analiza 10 000 comentarios escritos sobre ocho "
        "cursos (Bases de datos, Ciberseguridad, Estadística, Excel, Inglés, Inteligencia artificial, Programación "
        "y Python): extrae los comentarios de un archivo semiestructurado, los representa con **TF-IDF** y "
        "entrena clasificadores de **Regresión Logística** que predicen el *sentimiento* (positivo, neutro, "
        "negativo) y el *aspecto* del curso que se comenta (explicaciones, ejercicios, materiales, evaluación, "
        "plataforma).")
    par("Este trabajo adapta ese sistema para que su entrada sea **un archivo de audio**. El comentario hablado se "
        "transcribe a texto con un modelo de reconocimiento automático del habla (Whisper), el texto se vectoriza "
        "con el mismo TF-IDF y los mismos clasificadores realizan la predicción. Se eligió el audio entre las tres "
        "opciones de la consigna (audio, imagen, video) porque es el formato natural de una opinión hablada y porque "
        "permite estudiar con precisión cómo los errores de transcripción afectan a un modelo basado en palabras.")

    h2("1.1 Problema abordado")
    par("El problema tiene dos partes. La primera es de **ingeniería**: convertir un dato multimedia en una "
        "representación que el pipeline TF-IDF existente pueda consumir, sin reentrenar ni rediseñar el núcleo. "
        "La segunda es de **evaluación**: un sistema que funciona con texto escrito no necesariamente funciona con "
        "texto transcrito, porque la transcripción introduce errores (palabras sustituidas, omitidas o deformadas) "
        "que alteran justamente los términos que TF-IDF usa como evidencia. Era necesario medir esa pérdida en "
        "condiciones controladas: distintas voces, velocidades de habla y niveles de ruido.")

    h2("1.2 Enfoque de trabajo")
    par("Para disponer de audios con etiqueta conocida se construyó un corpus de "
        f"**{D['n']} comentarios hablados** a partir del conjunto de prueba (comentarios que el modelo nunca vio "
        "durante el entrenamiento), sintetizados con tres voces en español y con seis condiciones acústicas "
        "de dificultad creciente (audio limpio, ruido ambiental a 5, 0 y −5 dB de SNR, voces de fondo y canal "
        "telefónico). Así, la diferencia entre la predicción sobre el "
        "texto original y la predicción sobre el audio del mismo comentario mide exactamente el efecto del canal "
        "de audio. El sistema también acepta grabaciones reales (micrófono o celular) y frases redactadas "
        "libremente, que se usaron para comprobar la generalización.")

    # ------------------------------------------------------------------ 2
    h1("2. Objetivos")
    h2("2.1 Objetivo general")
    par("Adaptar el modelo de predicción de la Tarea Práctica N.º 2 para que reciba comentarios en formato de "
        "audio, los transforme en texto mediante reconocimiento automático del habla y prediga su sentimiento y "
        "aspecto utilizando obligatoriamente una representación TF-IDF, evaluando de forma cuantitativa el "
        "desempeño del sistema frente a la entrada de texto original.")
    h2("2.2 Objetivos específicos")
    for i, t in enumerate([
        "Reutilizar el pipeline original (extracción, limpieza, partición temporal, TF-IDF y Regresión Logística) "
        "como línea base del sistema.",
        "Construir un corpus de audio etiquetado y reproducible, con variación controlada de voz, velocidad de "
        "habla y relación señal/ruido.",
        "Integrar el modelo Whisper para transcribir los audios y medir la calidad de la transcripción con WER y CER.",
        "Aplicar TF-IDF sobre las transcripciones y medir exactitud y F1 macro de la predicción de sentimiento y "
        "aspecto, globalmente y por condición acústica.",
        "Comparar clasificadores (Regresión Logística, SVM lineal, Naive Bayes) y representaciones TF-IDF "
        "(palabras, n-gramas de caracteres y su combinación) en cuanto a robustez frente a errores de transcripción.",
        "Comparar tres tamaños de Whisper (tiny, base y small) en términos de calidad y costo computacional.",
        "Ofrecer una función y una interfaz interactiva para analizar audios nuevos, y persistir los resultados "
        "en una base de datos.",
    ], start=1):
        numerada(i, t)

    # ------------------------------------------------------------------ 3
    h1("3. Marco Teórico")
    h2("3.1 Datos multimedia y su conversión a texto")
    par("Los datos multimedia (audio, imagen, video) son datos no estructurados: su contenido semántico no está "
        "expresado en campos ni en palabras, sino en señales. Para aplicar técnicas de procesamiento de lenguaje "
        "natural es necesario un paso previo de **extracción de texto**: transcripción del habla para el audio, "
        "reconocimiento óptico de caracteres (OCR) o descripción automática para las imágenes, y una combinación "
        "de ambos para el video. Una vez obtenido el texto, el problema se reduce a un problema clásico de "
        "clasificación de documentos, con la diferencia de que el texto ya no es exacto: arrastra los errores del "
        "extractor.")
    h2("3.2 Representación TF-IDF")
    par("TF-IDF (*Term Frequency – Inverse Document Frequency*) representa cada documento como un vector con una "
        "dimensión por término del vocabulario. El peso de un término combina su frecuencia en el documento (TF) "
        "con su rareza en la colección (IDF): un término que aparece en casi todos los documentos aporta poca "
        "información y recibe un peso bajo, mientras que un término frecuente en pocos documentos los distingue y "
        "recibe un peso alto. Con la configuración de scikit-learn usada en el proyecto:")
    codigo("w(t,d) = (1 + ln tf(t,d)) · idf(t)        idf(t) = ln[(1 + N) / (1 + df(t))] + 1\n"
           "vector(d) = w(·,d) / ||w(·,d)||₂          (normalización L2)")
    par("donde *N* es el número de documentos de entrenamiento y *df(t)* el número de documentos que contienen el "
        "término. El vocabulario incluye unigramas y bigramas (por ejemplo, «faltaron ejercicios»), lo que captura "
        "negaciones y expresiones de dos palabras. El resultado es una matriz dispersa: cada comentario activa solo "
        "unas decenas de los 1 423 términos del vocabulario.")
    h2("3.3 Clasificadores lineales sobre TF-IDF")
    par("La **Regresión Logística** multinomial estima la probabilidad de cada clase como una función softmax de "
        "una combinación lineal de los pesos TF-IDF. Cada clase tiene un coeficiente por término: un coeficiente "
        "positivo grande significa que la presencia del término favorece esa clase. Es un modelo interpretable, "
        "rápido y muy eficaz con representaciones dispersas de alta dimensión. Como alternativas se evaluaron la "
        "**SVM lineal**, que busca el hiperplano de margen máximo, y **Complement Naive Bayes**, una variante de "
        "Naive Bayes adecuada para texto con clases desbalanceadas.")
    h2("3.4 Reconocimiento automático del habla con Whisper")
    par("Whisper (Radford et al., 2023) es un modelo de reconocimiento del habla entrenado con 680 000 horas de "
        "audio multilingüe. Su arquitectura es un Transformer *encoder-decoder*: el audio, remuestreado a 16 kHz, "
        "se divide en ventanas de 30 segundos y se convierte en un espectrograma log-Mel de 80 bandas; el "
        "codificador transforma ese espectrograma en una secuencia de representaciones y el decodificador genera "
        "el texto token a token, condicionado por el idioma indicado. Existen tamaños desde *tiny* (39 M "
        "parámetros) hasta *large* (1 550 M). En este trabajo se usó la implementación **faster-whisper**, que "
        "ejecuta los mismos pesos con el motor CTranslate2 y cuantización de 8 bits, lo que permite trabajar en un "
        "portátil sin GPU.")
    h2("3.5 Métricas de evaluación")
    vineta("**WER** (*Word Error Rate*): (sustituciones + omisiones + inserciones) / palabras de la referencia. "
           "Mide la calidad de la transcripción a nivel de palabra; 0 % indica una transcripción perfecta.")
    vineta("**CER** (*Character Error Rate*): la misma medida a nivel de carácter; es menos severa con palabras "
           "casi correctas (por ejemplo, una tilde faltante).")
    vineta("**Exactitud y F1 macro**: proporción de aciertos y media no ponderada del F1 de cada clase. El F1 "
           "macro da el mismo peso a las clases minoritarias (por ejemplo, el sentimiento neutro).")
    vineta("**SNR** (*Signal-to-Noise Ratio*): relación entre la potencia de la voz y la del ruido, en decibelios. "
           "Con 5 dB la voz tiene unas tres veces la potencia del ruido (sala ruidosa); con 0 dB ambas tienen la misma "
           "potencia; con −5 dB el ruido es tres veces más fuerte que la voz.")

    # ------------------------------------------------------------------ 4
    h1("4. Desarrollo del Proyecto Aplicado")
    h2("4.1 Descripción general de la solución")
    par(f"La solución es un notebook de Jupyter (`{NOTEBOOK}`) de 36 celdas organizado en nueve secciones, "
        "acompañado de dos scripts auxiliares (síntesis de voz en Windows y ejecución automática del notebook). "
        "El notebook puede ejecutarse localmente o en Google Colab; en Colab clona el repositorio para obtener el "
        f"corpus y los audios. El código, los audios y los resultados están publicados en GitHub: {REPO}.")
    figura(FIG / "arquitectura.png",
           "Arquitectura del sistema. La fila superior es el *front-end* multimedia añadido en este trabajo "
           "(entrada de audio, preprocesamiento, transcripción con Whisper y medición de la calidad del texto). La "
           "fila inferior es el núcleo reutilizado de la Tarea Práctica N.º 2: el TF-IDF se ajusta solo con el "
           "texto de entrenamiento y después transforma (*transform()*) las transcripciones, que llegan a los "
           "mismos clasificadores.")

    h2("4.2 Entorno de trabajo")
    tabla(["Componente", "Detalle"], [
        ["Equipo", "Portátil Intel Core i7-1355U, 16 GB de RAM, sin GPU (Windows 11)"],
        ["Lenguaje", "Python 3.14 en entorno virtual (.venv)"],
        ["Texto y modelos", "pandas 3.1, scikit-learn 1.9 (TfidfVectorizer, LogisticRegression, LinearSVC, ComplementNB)"],
        ["Audio", "soundfile (WAV/FLAC), PyAV (MP3/M4A), NumPy/SciPy (ruido y remuestreo)"],
        ["Reconocimiento del habla", "faster-whisper 1.2 (CTranslate2 4.9, int8), modelos tiny, base y small"],
        ["Síntesis de voz", "Windows.Media.SpeechSynthesis: voces Helena, Laura y Pablo (es-ES)"],
        ["Métricas ASR", "jiwer 4.0 (WER, CER, alineación de palabras)"],
        ["Persistencia", "MySQL 8 (si está disponible) o SQLite con el mismo esquema"],
        ["Publicación", "GitHub (repositorio público) y apertura directa en Google Colab"],
    ], titulo="Herramientas utilizadas", anchos=[4.2, 12.3])

    h2("4.3 Modificaciones realizadas al notebook original")
    par("El notebook original se conservó como núcleo y se amplió. La tabla resume qué se mantuvo, qué se "
        "modificó y qué se añadió.")
    tabla(["Bloque", "Notebook original (práctica 2)", "Notebook adaptado (tarea final)"], [
        ["Rutas y entorno", "Ruta fija F:\\Portable\\…; dependencias instaladas siempre", "Rutas relativas al proyecto; instala solo lo que falta; clona el repositorio en Colab"],
        ["Extracción y limpieza", "Parser de bloques === COMENTARIO ===", "Se mantiene (versión compacta con las mismas validaciones)"],
        ["TF-IDF", "Uni+bigramas, máx. 1 800 términos (1 423 efectivos), tf sublineal, L2", "Mismos hiperparámetros; ahora también transforma transcripciones"],
        ["Clasificación", "Regresión Logística, C elegido en validación", "Se mantiene como modelo principal; se añaden SVM lineal, Naive Bayes y TF-IDF de caracteres"],
        ["Entrada de datos", "Texto escrito", "**Audio** (WAV, FLAC, MP3, M4A, OGG) y texto"],
        ["Corpus de evaluación", "Partición de prueba en texto", f"**{D['n']} audios** del conjunto de prueba con 3 voces, 3 velocidades y 6 condiciones acústicas"],
        ["Transcripción", "—", "**Whisper** (faster-whisper, int8), caché de transcripciones"],
        ["Métricas", "F1 macro, matriz de confusión", "Además WER/CER, F1 por condición acústica, cobertura de vocabulario, comparación de tamaños de Whisper"],
        ["Búsqueda", "Similitud coseno con TF-IDF sobre texto", "La misma función, consultada con la transcripción de un audio"],
        ["Interfaz", "Widgets de texto", "Función `analizar_audio()` y widget de subida de audio"],
        ["Persistencia", "MySQL obligatorio", "MySQL si está disponible; SQLite como respaldo automático"],
        ["Generación de texto (n-gramas)", "Autocompletado y redacción", "Se retiró: no interviene en la predicción desde audio"],
    ], titulo="Comparación entre el notebook original y el adaptado", anchos=[3.3, 5.7, 7.5], tam=8.5)

    h2("4.4 Desarrollo del notebook")
    h3("4.4.1 Entorno, librerías y rutas (sección 0)")
    par("La primera celda verifica qué librerías faltan y solo instala esas; la segunda importa las dependencias, "
        "fija la semilla (2025) y define las carpetas del proyecto: `audios/corpus` (comentarios leídos en voz "
        "alta), `audios/externos` (frases nuevas), `audios/propios` (grabaciones reales opcionales) y "
        "`resultados`. Si detecta Google Colab, clona el repositorio.")
    captura(3, "Celda de configuración ejecutada. Se importan las librerías de texto, audio y aprendizaje "
               "automático, se detecta el entorno (local o Colab) y se crean las carpetas del proyecto.")

    h3("4.4.2 Pipeline original de texto (sección 1)")
    par("Se reutiliza la extracción de los 10 000 comentarios con sus validaciones, la eliminación de duplicados y "
        "la partición temporal: entrenamiento (enero–agosto, 6 587), validación (septiembre–octubre, 1 715) y "
        "prueba (noviembre–diciembre, 1 698). Las familias de redacción no se comparten entre particiones, lo "
        "que evita fugas de información.")
    captura(5, "Extracción y partición del corpus de texto. Los 10 000 bloques se extraen sin rechazos y se "
               "dividen por fecha en entrenamiento, validación y prueba.")
    t = D["texto"].set_index("tarea")
    par("Después se ajusta el TF-IDF con los mismos hiperparámetros de la práctica 2 y se elige el parámetro de "
        "regularización C de la Regresión Logística según el F1 macro de validación. Sobre el texto escrito del "
        f"conjunto de prueba el modelo obtiene F1 = {num(t.loc['sentimiento', 'F1_prueba_texto'])} en sentimiento y "
        f"F1 = {num(t.loc['aspecto', 'F1_prueba_texto'])} en aspecto. Este resultado perfecto se explica porque los "
        "comentarios son sintéticos y cada etiqueta se expresa con frases características. Para este trabajo esa "
        "propiedad es una ventaja: como el modelo no comete errores con el texto, **cualquier error posterior se "
        "debe solo al paso de audio a texto**.")
    captura(6, "Línea base de texto: matriz TF-IDF de entrenamiento y métricas de la Regresión Logística en "
               "validación y prueba.")

    h3("4.4.3 Construcción del corpus de audio (sección 2)")
    par(f"Se tomó una muestra estratificada por sentimiento y aspecto de {D['n']} comentarios del conjunto de "
        "prueba. A cada uno se le asignó, con un diseño balanceado, una de tres voces (Helena, Laura, Pablo), una de "
        "tres velocidades de habla (0,90×, 1,00×, 1,15×) y una de seis condiciones acústicas. La síntesis se hace "
        "con un script de PowerShell que usa el motor de voz de Windows; los audios se guardan en FLAC a 16 kHz, "
        f"mono. El corpus suma {num(D['min'], 1)} minutos de habla (duración media {num(D['dur_media'], 1)} s).")
    captura(9, "Diseño del corpus de audio: distribución de sentimiento × aspecto y combinación de voces con "
               "condiciones acústicas.")
    captura(10, "Síntesis de voz y verificación del corpus de audio.")
    par("Las condiciones acústicas se diseñaron con dificultad creciente y se aplican al vuelo, sin guardar copias "
        "de los audios degradados:")
    vineta("**Ruido rosa** a 5, 0 y −5 dB: ruido de espectro 1/f, parecido al de una sala con ventilación y "
           "murmullo, escalado según la potencia de cada audio.")
    vineta("**Voces de fondo** a 5 dB: mezcla de otras tres grabaciones del corpus, desfasadas al azar. Simula una "
           "conversación ajena (efecto *cocktail party*), el caso más difícil para un reconocedor porque el ruido "
           "también es habla.")
    vineta("**Canal telefónico** con ruido a 5 dB: filtro de banda 300–3 400 Hz, muestreo a 8 kHz y compresión "
           "μ-law de 8 bits, como en una nota de voz o una llamada.")
    par("Cada degradación usa una semilla derivada del identificador del audio, de modo que el experimento es "
        "exactamente reproducible.")
    captura(11, "Forma de onda y espectrograma del mismo comentario en cuatro condiciones. En el audio limpio se "
                "distinguen los formantes de la voz; con ruido rosa a −5 dB la energía cubre todo el espectro; con "
                "voces de fondo aparecen formantes ajenos superpuestos, y el canal telefónico elimina todo lo que "
                "está por encima de 3,4 kHz.", ancho_cm=16.5)

    h3("4.4.4 Transcripción con Whisper (sección 3)")
    par("Cada audio, con su condición acústica aplicada, se transcribe con Whisper *small* en español con búsqueda "
        "en haz de 5. Las transcripciones se guardan en caché para no repetir el cálculo. Después se normalizan "
        "(minúsculas, sin tildes ni puntuación) y se comparan con el comentario original.")
    captura(13, f"Transcripción de los {D['n']} audios con Whisper small. Tiempo medio de "
                f"{num(D['asr_medio'], 2)} s por audio en CPU.")
    par(f"El WER global es de **{pct(R['WER_global'], 2)}** y el CER de **{pct(R['CER_global'], 2)}**; el "
        f"{pct(D['exactas'])} de los audios se transcribió sin ningún error de palabra. La calidad depende "
        "claramente del ruido:")
    tabla(["Condición", "Audios", "WER", "CER", "F1 sentimiento", "F1 aspecto"],
          [[etiqueta_cond[c], int((D["pred"]["condicion"] == c).sum()), pct(cond.loc[c, "WER"], 2),
            pct(D["pred"].loc[D["pred"]["condicion"] == c, "cer"].mean(), 2),
            num(cond.loc[c, "F1_sentimiento"]), num(cond.loc[c, "F1_aspecto"])] for c in cond.index],
          titulo="Calidad de la transcripción y de la predicción según la condición acústica",
          anchos=[3.2, 1.8, 2.3, 2.3, 3.2, 3.2])
    captura(14, "Calidad de la transcripción por condición acústica, por voz y por velocidad de habla.")
    par("Los errores más frecuentes son de tres tipos: nombres propios de cursos que Whisper no reconoce "
        "(«Python» transcrito como «paízan»), tildes y concordancias («revisé» → «revise») y, con ruido fuerte, "
        "palabras omitidas o inventadas. La celda siguiente muestra ejemplos con las diferencias marcadas.")
    captura(15, "Ejemplos de errores de transcripción. Entre corchetes las palabras sustituidas o insertadas; con "
                "guion, las omitidas.")

    h3("4.4.5 TF-IDF sobre las transcripciones y predicción (sección 4)")
    par("Las transcripciones se transforman con el vectorizador ya ajustado (mismo vocabulario e IDF) y se "
        "clasifican con los mismos modelos. Se comparan las predicciones sobre el audio con las predicciones sobre "
        "el texto original de los mismos comentarios.")
    tabla(["Tarea", "F1 texto original", "F1 desde audio", "Exactitud desde audio"],
          [["Sentimiento", num(f1[("sentimiento", "texto")]), num(f1[("sentimiento", "audio")]), pct(D["acc_sent"])],
           ["Aspecto", num(f1[("aspecto", "texto")]), num(f1[("aspecto", "audio")]), pct(D["acc_asp"])]],
          titulo=f"Desempeño del clasificador con texto original y con audio transcrito (n = {D['n']})",
          anchos=[3.5, 4, 4, 4.5])
    captura(17, "Métricas de la predicción desde audio y reporte de clasificación por clase.")
    captura(18, "Matrices de confusión de sentimiento y aspecto (desde audio) y evolución del F1 y del WER según "
                "la condición acústica.")
    captura(19, "Acierto del clasificador según el tramo de WER, cobertura del vocabulario TF-IDF y casos con "
                "predicción errónea.")

    h3("4.4.6 Características TF-IDF y su aporte a la predicción")
    par("Para hacer visible cómo decide el modelo, el notebook descompone una transcripción real: muestra cada "
        "término activo con su frecuencia, su IDF, su peso TF-IDF y su aporte (peso × coeficiente) a la clase "
        "predicha. También grafica los términos con mayor coeficiente para cada clase.")
    captura(21, "Descomposición TF-IDF de una transcripción con ruido rosa de −5 dB y términos con mayor peso por clase "
                "en los modelos de sentimiento y aspecto.")

    h3("4.4.7 Comparación de clasificadores y representaciones (sección 5)")
    cp = comp.pivot(index="configuracion", columns="tarea", values=["F1_texto", "F1_audio", "F1_audio_dificil"])
    filas = []
    for conf in cp.index:
        filas.append([conf, num(cp.loc[conf, ("F1_audio", "sentimiento")]), num(cp.loc[conf, ("F1_audio", "aspecto")]),
                      num(cp.loc[conf, ("F1_audio_dificil", "sentimiento")]), num(cp.loc[conf, ("F1_audio_dificil", "aspecto")])])
    tabla(["Configuración", "F1 sent. (audio)", "F1 asp. (audio)", "F1 sent. (difícil)", "F1 asp. (difícil)"], filas,
          titulo="Comparación de configuraciones TF-IDF + clasificador sobre las transcripciones",
          anchos=[6.3, 2.5, 2.5, 2.5, 2.5], tam=8.5)
    captura(23, "Comparación de cinco configuraciones entrenadas con el mismo texto y evaluadas en texto original, "
                "en audio transcrito y en el subconjunto de las dos condiciones más difíciles.")

    h3("4.4.8 Comparación de tamaños de Whisper (sección 6)")
    filas = [[m, pct(wh.loc[m, "WER"], 2), pct(wh.loc[m, "WER_limpio"], 2), pct(wh.loc[m, "WER_dificil"], 2),
              num(wh.loc[m, "F1_sentimiento"]), num(wh.loc[m, "F1_aspecto"]), f"{num(wh.loc[m, 'seg_por_audio'], 2)} s"]
             for m in wh.index]
    tabla(["Modelo", "WER", "WER limpio", "WER difícil", "F1 sent.", "F1 asp.", "Tiempo/audio"], filas,
          titulo="Efecto del tamaño de Whisper (96 audios, 16 por condición; «difícil» = ruido rosa −5 dB y voces "
                 "de fondo)", anchos=[3, 2, 2.3, 2.3, 2, 2, 2.4])
    captura(25, "Comparación de Whisper tiny, base y small: WER por condición y F1 de la predicción.")

    h3("4.4.9 Uso del sistema con audio nuevo (sección 7)")
    par("La función `analizar_audio()` encapsula todo el flujo y devuelve la transcripción, la clase predicha con "
        "su probabilidad y los comentarios de entrenamiento más parecidos, recuperados por similitud coseno entre "
        "vectores TF-IDF (la misma búsqueda de la práctica 2, ahora consultada por voz).")
    captura(27, "Análisis de un audio del corpus con `analizar_audio()`: transcripción, predicción y comentarios "
                "similares.")
    par("Para probar la generalización se sintetizaron ocho opiniones redactadas libremente, con vocabulario y "
        f"estructura distintos a las plantillas del dataset. El sistema acertó el sentimiento en {pct(D['ext_sent'], 0)} "
        f"de los casos y el aspecto en {pct(D['ext_asp'], 0)}. Los errores se analizan en la sección 5.5.")
    captura(29, "Predicción sobre audios externos (frases que no existen en el dataset). La carpeta "
                "`audios/propios` admite además grabaciones reales.")
    captura(31, "Interfaz interactiva: el usuario sube un archivo de audio, elige el tamaño de Whisper y obtiene "
                "transcripción, predicción y comentarios similares.")

    h3("4.4.10 Persistencia y exportación (sección 8)")
    par("Las predicciones se guardan en la tabla `predicciones_audio` (MySQL si las variables `MYSQL_*` apuntan a un "
        "servidor disponible; SQLite en caso contrario) y se consultan con SQL para obtener el resumen por "
        "condición. Finalmente se exportan los CSV de métricas, el vocabulario con su IDF y el modelo serializado.")
    captura(33, "Persistencia de las predicciones en base de datos y consulta SQL de resumen por condición acústica.")
    captura(34, "Archivos generados y resumen final de métricas.")

    h2("4.5 Resultados medidos")
    tabla(["Indicador", "Valor"], [
        ["Comentarios de texto procesados", "10 000 (6 587 / 1 715 / 1 698)"],
        ["Audios evaluados", f"{D['n']} ({num(D['min'], 1)} min de habla)"],
        ["Vocabulario TF-IDF", "1 423 términos (unigramas y bigramas)"],
        ["WER / CER globales (Whisper small)", f"{pct(R['WER_global'], 2)} / {pct(R['CER_global'], 2)}"],
        ["Transcripciones sin errores", pct(D["exactas"])],
        ["F1 sentimiento: texto → audio", f"{num(f1[('sentimiento', 'texto')])} → {num(f1[('sentimiento', 'audio')])}"],
        ["F1 aspecto: texto → audio", f"{num(f1[('aspecto', 'texto')])} → {num(f1[('aspecto', 'audio')])}"],
        [f"F1 con el ruido más fuerte ({etiqueta_cond[peor]})",
         f"sentimiento {num(cond.loc[peor, 'F1_sentimiento'])} · aspecto {num(cond.loc[peor, 'F1_aspecto'])}"],
        ["Cobertura del vocabulario en transcripciones", pct(D["cobertura"])],
        ["Tiempo medio de transcripción (small, CPU)", f"{num(D['asr_medio'], 2)} s por audio de {num(D['dur_media'], 1)} s"],
        ["Aciertos en frases externas", f"sentimiento {pct(D['ext_sent'], 0)} · aspecto {pct(D['ext_asp'], 0)}"],
    ], titulo="Resumen de resultados", anchos=[8, 8.5])

    # ------------------------------------------------------------------ 5
    from contenido_respuestas import respuestas, cierre
    respuestas(g)

    # ------------------------------------------------------------------ 6-8 y anexo
    cierre(g)
