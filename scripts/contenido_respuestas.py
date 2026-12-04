"""Secciones 5 a 8 y anexo del informe: respuestas, conclusiones, recomendaciones y referencias."""


def respuestas(g):
    h1, h2, h3, par, vineta, numerada = g["h1"], g["h2"], g["h3"], g["par"], g["vineta"], g["numerada"]
    tabla, codigo = g["tabla"], g["codigo"]
    pct, num, D = g["pct"], g["num"], g["D"]
    cond, comp, wh, R, f1 = D["cond"], D["comp"], D["whisper"], D["resumen"], D["f1"]
    p = D["pred"]
    cp = comp.set_index(["configuracion", "tarea"])
    ORIG = "Palabras + Regresión Logística (original)"

    h1("5. Respuestas a las preguntas de análisis")

    # ---------------------------------------------------------------- P1
    h2("5.1 ¿Qué modificaciones se realizaron al notebook original para procesar datos multimedia?")
    par("La adaptación siguió un principio: **no tocar el núcleo de predicción y añadir delante un front-end "
        "multimedia**. El vectorizador TF-IDF y los clasificadores se entrenan exactamente igual que en la práctica 2 "
        "(mismo texto, mismos hiperparámetros, misma partición temporal); lo que cambia es de dónde viene el texto que "
        "se les entrega. Las modificaciones concretas fueron:")
    for i, t in enumerate([
        "**Portabilidad del entorno.** Se reemplazó la ruta fija del notebook original (`F:\\Portable\\…`) por rutas "
        "relativas, la instalación de dependencias pasó a ser condicional y se añadió la clonación automática del "
        "repositorio cuando el notebook se abre en Google Colab.",
        "**Nueva entrada de audio.** Se incorporaron funciones para leer WAV, FLAC y OGG (soundfile) y MP3/M4A (PyAV), "
        "convertir a mono, remuestrear a 16 kHz y normalizar la señal (`cargar_audio`).",
        f"**Corpus de audio etiquetado.** Se generaron {D['n']} audios a partir del conjunto de prueba con síntesis de "
        "voz (tres voces, tres velocidades) y se definieron seis condiciones acústicas reproducibles (ruido rosa a "
        "5, 0 y −5 dB, voces de fondo y canal telefónico).",
        "**Etapa de transcripción.** Se integró Whisper mediante `faster-whisper` (funciones `modelo_asr`, "
        "`transcribir` y `transcribir_tabla`), con caché en CSV para no repetir el cálculo.",
        "**Nuevas métricas.** Además del F1 y la matriz de confusión originales, se añadieron WER y CER, el desempeño "
        "por condición acústica, voz y velocidad, la relación entre WER y acierto, y la cobertura del vocabulario.",
        "**Experimentos comparativos.** Se compararon cinco configuraciones TF-IDF + clasificador y tres tamaños de "
        "Whisper.",
        "**Uso con audio nuevo.** La función `analizar_audio()` encadena todo el flujo y reutiliza la búsqueda por "
        "similitud coseno del notebook original; un widget permite subir un archivo de audio.",
        "**Persistencia tolerante a fallos.** Se mantuvo MySQL, pero con respaldo automático en SQLite cuando el "
        "servidor no está disponible.",
        "**Elementos retirados.** El modelo de n-gramas para autocompletar y redactar comentarios se retiró porque "
        "no interviene en la predicción desde audio.",
    ], start=1):
        numerada(i, t)

    # ---------------------------------------------------------------- P2
    h2("5.2 ¿Cómo se transforma el audio en información textual que pueda procesarse mediante TF-IDF?")
    par("La transformación ocurre en cuatro pasos, ilustrados con un comentario real del corpus:")
    numerada(1, "**Lectura y normalización de la señal.** El archivo se decodifica a una secuencia de muestras de "
                "amplitud (float32), se promedia a un canal y se remuestrea a 16 000 muestras por segundo, la frecuencia "
                "con la que fue entrenado Whisper. Un comentario típico de 9,5 s es un vector de unas 150 000 muestras.")
    numerada(2, "**Representación acústica.** Whisper divide la señal en ventanas de 25 ms con desplazamiento de "
                "10 ms, calcula su espectro y lo proyecta sobre 80 bandas de la escala Mel (que imita la percepción "
                "humana del tono), en escala logarítmica. El resultado es una «imagen» de 80 × 3 000 valores por cada "
                "30 segundos de audio: el espectrograma log-Mel.")
    numerada(3, "**Decodificación a texto.** El codificador Transformer convierte el espectrograma en representaciones "
                "contextuales y el decodificador genera tokens de texto uno a uno, condicionado por el idioma "
                "(`language=\"es\"`). La búsqueda en haz (`beam_size=5`) mantiene las cinco hipótesis más probables y "
                "elige la mejor. Los segmentos resultantes se concatenan en una sola cadena.")
    numerada(4, "**Entrada al TF-IDF.** La cadena transcrita se pasa a `vectorizador.transform()`, que aplica el mismo "
                "preprocesamiento del texto escrito (minúsculas, eliminación de tildes, tokenización en unigramas y "
                "bigramas) y calcula los pesos con el IDF aprendido del entrenamiento. Desde aquí, el audio es "
                "indistinguible de un comentario escrito.")
    ej = p.loc[p["id_audio"] == "AUD-126"].iloc[0] if (p["id_audio"] == "AUD-126").any() else p.iloc[0]
    codigo(f"audio  AUD-126.flac  ({num(ej['duracion_s'], 1)} s, 16 kHz, voz {ej['voz'].replace('Microsoft ', '')}, {ej['condicion']})\n"
           f"texto  «{ej['transcripcion']}»\n"
           f"real   «{ej['comentario']}»")
    par("El ejemplo muestra el punto débil de la cadena: Whisper produjo una transcripción casi perfecta (WER "
        f"{pct(ej['wer'], 0)}), pero la única palabra equivocada, «confusas» → «compusas», era la que expresaba la "
        "opinión negativa. Las otras opciones de la consigna siguen la misma lógica con otro extractor: en una imagen, "
        "OCR (por ejemplo, Tesseract) o un modelo de descripción de imágenes; en un video, la transcripción de la pista "
        "de audio combinada con OCR o descripciones de fotogramas clave.")

    # ---------------------------------------------------------------- P3
    h2("5.3 ¿Qué características se obtienen mediante TF-IDF y cómo contribuyen a la predicción?")
    par("Cada transcripción se convierte en un vector disperso de **1 423 dimensiones**, una por término del "
        "vocabulario (el límite configurado era 1 800, pero con `min_df=2` solo 1 423 unigramas y bigramas aparecen en "
        f"al menos dos comentarios de entrenamiento). Un audio activa en promedio {num(D['terminos'], 1)} términos, "
        f"frente a 38,3 de su texto original, y el {pct(D['cobertura'])} de las palabras transcritas existe en el "
        "vocabulario. Tres propiedades de estas características explican la predicción:")
    vineta("**El IDF filtra lo irrelevante.** Las palabras presentes en casi todos los comentarios reciben el IDF mínimo "
           "(«de» 1,02; «el» 1,33; «curso» 1,58), mientras que las expresiones raras y específicas superan 8. Gracias a "
           "esto, los errores de Whisper en palabras comunes o en nombres propios apenas mueven el vector.")
    vineta("**Los coeficientes señalan la evidencia.** En el modelo de sentimiento, los términos con mayor peso para "
           "*negativo* son «faltaron», «llegó tarde», «poco claros»; para *positivo*, «ayudaron», «útiles», «criterios "
           "claros», «fueron claras»; y para *neutro*, palabras descriptivas como «temario» o «las actividades». En el "
           "modelo de aspecto dominan los sustantivos del tema: «ejercicios resueltos», «rúbricas», «retroalimentación», "
           "«guías», «videos», «plataforma», «aula».")
    vineta("**Los bigramas capturan expresiones.** «llegó tarde», «faltaron ejercicios» o «fueron insuficientes» "
           "tienen más poder discriminante que sus palabras por separado. En la transcripción AUD-029 (ruido −5 dB) el "
           "bigrama «fueron insuficientes» aporta +0,39 al logit de *negativo*, mientras que el nombre del curso mal "
           "transcrito («Paísa») no aporta nada porque no está en el vocabulario.")
    par("La predicción es, por tanto, una suma ponderada de la evidencia léxica. Esto explica los dos comportamientos "
        "observados: el **aspecto** es muy robusto porque cada comentario menciona el tema con varias palabras "
        "redundantes («la retroalimentación», «evaluación de modelos»), y basta con que sobreviva una; el "
        "**sentimiento** es más frágil porque suele depender de una sola expresión evaluativa («confusas», «llegó "
        "tarde»). Cuando Whisper la deforma, el vector conserva solo términos neutros y el modelo cae en la clase "
        "mayoritaria, *positivo*: así ocurrió en los cinco errores de sentimiento del corpus.")

    # ---------------------------------------------------------------- P4
    h2("5.4 ¿Qué modelo de aprendizaje automático se utilizó y qué resultados se obtuvieron?")
    t = D["texto"].set_index("tarea")
    par("El modelo principal es una **Regresión Logística multinomial** sobre TF-IDF (scikit-learn, "
        f"`C={t.loc['sentimiento', 'C']}` elegido entre 0,3, 1 y 3 por F1 macro de validación), uno para sentimiento "
        "(3 clases) y otro para aspecto (5 clases). La transcripción se realizó con **Whisper small** (244 M "
        "parámetros, int8). Los resultados principales son:")
    vineta(f"**Línea base de texto:** F1 macro = {num(t.loc['sentimiento', 'F1_prueba_texto'])} en ambas tareas "
           "sobre los 1 698 comentarios de prueba.")
    vineta(f"**Desde audio (n = {D['n']}):** F1 de sentimiento {num(f1[('sentimiento', 'audio')])} (exactitud "
           f"{pct(D['acc_sent'])}) y F1 de aspecto {num(f1[('aspecto', 'audio')])} (exactitud {pct(D['acc_asp'])}). "
           f"Solo {D['fallos']} de {D['n']} audios tuvieron alguna predicción errónea, con un WER global de "
           f"{pct(R['WER_global'], 2)}.")
    vineta(f"**Por condición acústica:** con audio limpio y con canal telefónico la predicción es perfecta; el peor "
           f"caso para el sentimiento son las voces de fondo (F1 {num(cond.loc['voces_5dB', 'F1_sentimiento'])}), y el "
           f"ruido rosa a −5 dB es el único que afecta al aspecto (F1 {num(cond.loc['rosa_-5dB', 'F1_aspecto'])}, con "
           f"WER de {pct(cond.loc['rosa_-5dB', 'WER'], 1)}).")
    vineta(f"**Tamaño de Whisper:** con *tiny* el WER sube a {pct(wh.loc['whisper-tiny', 'WER'], 1)} y el F1 de "
           f"sentimiento cae a {num(wh.loc['whisper-tiny', 'F1_sentimiento'])}; *base* lo eleva a "
           f"{num(wh.loc['whisper-base', 'F1_sentimiento'])} y *small* a {num(wh.loc['whisper-small', 'F1_sentimiento'])}, "
           f"a cambio de casi triplicar el tiempo ({num(wh.loc['whisper-tiny', 'seg_por_audio'], 1)} s frente a "
           f"{num(wh.loc['whisper-small', 'seg_por_audio'], 1)} s por audio). La calidad del ASR es el factor que más "
           "influye en el resultado final.")
    vineta("**Otros clasificadores:** con el mismo TF-IDF, la SVM lineal fue la más robusta para el sentimiento en las "
           f"condiciones difíciles (F1 {num(cp.loc[('Palabras + SVM lineal', 'sentimiento'), 'F1_audio_dificil'])} frente "
           f"a {num(cp.loc[(ORIG, 'sentimiento'), 'F1_audio_dificil'])} de la Regresión Logística) y Naive Bayes la "
           f"menos robusta ({num(cp.loc[('Palabras + Naive Bayes (Complement)', 'sentimiento'), 'F1_audio_dificil'])}). "
           "El TF-IDF de n-gramas de caracteres alcanzó F1 = 1,000 en aspecto aun con ruido fuerte, porque reconoce "
           "palabras parcialmente deformadas, pero fue peor en sentimiento "
           f"({num(cp.loc[('Caracteres 3-5 + Regresión Logística', 'sentimiento'), 'F1_audio_dificil'])}). Ningún "
           "clasificador corrige un error que ya está en el texto: las diferencias entre ellos son menores que las "
           "que produce cambiar el tamaño de Whisper.")
    vineta(f"**Frases externas:** en ocho opiniones redactadas libremente, el aspecto se acertó en el "
           f"{pct(D['ext_asp'], 0)} y el sentimiento en el {pct(D['ext_sent'], 0)} de los casos.")

    # ---------------------------------------------------------------- P5
    h2("5.5 ¿Qué limitaciones presenta el uso de TF-IDF para analizar información multimedia?")
    par("El experimento hizo visibles limitaciones concretas, algunas propias de TF-IDF y otras de su combinación con "
        "un extractor de texto:")
    for i, t_ in enumerate([
        "**Propagación de errores en cascada.** TF-IDF trata la transcripción como verdad y no sabe que una palabra "
        "fue mal reconocida. Un único error en la palabra clave invierte el sentimiento: «la retroalimentación llegó "
        "tarde» → «la retroalimentación de Gotarbe»; «faltó explicar» → «Suhalto, explicar». La confianza de Whisper "
        "(log-probabilidad media) se calcula, pero TF-IDF no puede usarla.",
        "**Vocabulario cerrado.** Solo existen los términos vistos en entrenamiento. «Python» transcrito como «paízan», "
        "o palabras nuevas como «frustrante», «paciencia», «clarísimos» o «actualizados», simplemente desaparecen del "
        "vector. Por eso la frase externa «los materiales estaban actualizados» se clasificó como negativa: el "
        "vocabulario conoce «desactualizados», pero no su antónimo.",
        "**Bolsa de palabras sin orden ni negación.** TF-IDF ignora la sintaxis. «La evaluación final no tenía "
        "relación con lo que vimos en clase» se clasificó como positiva, porque «no tenía relación» no aparece en el "
        "entrenamiento y la palabra «no», aislada, no basta. Los bigramas mitigan el problema solo para expresiones ya "
        "vistas.",
        "**Sin semántica.** «claras» y «clarísimos», o «confusas» y «poco claras», son términos distintos sin relación "
        "entre sí. Los sinónimos y paráfrasis que un hablante real usa con naturalidad no se reconocen.",
        "**Pérdida de la información no textual.** El audio contiene tono, énfasis, ironía, emoción y la identidad del "
        "hablante. Al reducirlo a texto, un «sí, claro, excelente» sarcástico es indistinguible de uno sincero. Lo mismo "
        "ocurre en imágenes (colores, gestos, composición) y videos (expresiones faciales), que TF-IDF no puede "
        "representar.",
        "**Dependencia del extractor y de las condiciones.** La calidad final depende del ASR: el WER varió entre "
        f"{pct(cond['WER'].min(), 1)} y {pct(cond['WER'].max(), 1)} según el ruido, y entre "
        f"{pct(D['wer_voz'].min(), 1)} y {pct(D['wer_voz'].max(), 1)} según la voz. Con voces reales, acentos "
        "regionales, ruido de aula o micrófonos de baja calidad, el error será mayor que con voces sintéticas.",
        "**Costo desigual.** TF-IDF y la Regresión Logística clasifican un comentario en milisegundos; Whisper small "
        f"necesita unos {num(D['asr_medio'], 1)} s por audio en CPU. El cuello de botella del sistema multimedia no es "
        "el modelo de predicción, sino la extracción del texto.",
        "**Validez externa limitada.** Los comentarios del dataset son sintéticos y muy regulares, y los audios se "
        "generaron con síntesis de voz. Los resultados muestran el comportamiento del sistema en condiciones "
        "controladas, pero no deben extrapolarse sin una evaluación con grabaciones reales.",
    ], start=1):
        numerada(i, t_)


def cierre(g):
    h1, h2, par, vineta, numerada, tabla = g["h1"], g["h2"], g["par"], g["vineta"], g["numerada"], g["tabla"]
    pct, num, D = g["pct"], g["num"], g["D"]
    REPO, COLAB, NOTEBOOK = g["REPO"], g["COLAB"], g["NOTEBOOK"]
    cond, wh, f1, R = D["cond"], D["whisper"], D["f1"], D["resumen"]

    h1("6. Conclusiones")
    for i, t in enumerate([
        "Se logró adaptar el sistema de la Tarea Práctica N.º 2 para recibir audio sin modificar su núcleo: basta con "
        "anteponer una etapa de reconocimiento del habla para que el mismo TF-IDF y los mismos clasificadores trabajen "
        "con comentarios hablados. Esta separación entre extracción de texto y predicción es la idea central de la "
        "adaptación y vale igualmente para imágenes (OCR) y videos.",
        f"El desempeño desde audio es muy cercano al del texto escrito: F1 de {num(f1[('sentimiento', 'audio')])} en "
        f"sentimiento y {num(f1[('aspecto', 'audio')])} en aspecto, frente a 1,000 con el texto original, con un WER "
        f"global de {pct(R['WER_global'], 2)} sobre {num(D['min'], 1)} minutos de habla.",
        "La redundancia léxica hace a TF-IDF tolerante a los errores de transcripción: incluso con WER entre 25 % y "
        "50 % la mayoría de las predicciones fue correcta. La fragilidad aparece cuando el error afecta justo a la "
        "palabra que expresa la opinión, algo que el aspecto sufre mucho menos que el sentimiento.",
        "La condición acústica determina la calidad: el ruido intenso (−5 dB) y, sobre todo, las voces de fondo "
        "degradan la transcripción mucho más que el ruido moderado o el canal telefónico.",
        f"El tamaño del modelo de reconocimiento es la decisión de diseño más influyente: pasar de Whisper tiny a small "
        f"redujo el WER de {pct(wh.loc['whisper-tiny', 'WER'], 1)} a {pct(wh.loc['whisper-small', 'WER'], 1)} y elevó el "
        f"F1 de sentimiento de {num(wh.loc['whisper-tiny', 'F1_sentimiento'])} a "
        f"{num(wh.loc['whisper-small', 'F1_sentimiento'])}, más que cualquier cambio de clasificador.",
        "TF-IDF es una representación transparente y eficiente, pero su vocabulario cerrado, la ausencia de orden "
        "(negaciones) y de semántica, y la pérdida de la información no verbal limitan su capacidad para analizar "
        "opiniones reales expresadas en medios multimedia.",
    ], start=1):
        numerada(i, t)

    h1("7. Recomendaciones")
    for t in [
        "**Evaluar con grabaciones reales** de estudiantes (celular, aula, videollamada) antes de usar el sistema en "
        "producción; la carpeta `audios/propios` ya permite procesarlas sin cambiar el código.",
        "**Entrenar con transcripciones**, no solo con texto escrito, para que el modelo aprenda los errores típicos del "
        "reconocedor (por ejemplo, «compusas» ≈ «confusas»).",
        "**Usar la confianza del ASR:** marcar para revisión humana los audios con log-probabilidad baja o con "
        "probabilidad de clase cercana al umbral, en lugar de aceptar todas las predicciones.",
        "**Ampliar la representación:** combinar TF-IDF de palabras y de caracteres, añadir bigramas de negación o "
        "complementar con *embeddings* de oraciones multilingües que capturen sinónimos y paráfrasis.",
        "**Ajustar el reconocedor al dominio:** usar `initial_prompt` con los nombres de los cursos (Python, Excel, "
        "SQL) o un modelo mayor (Whisper medium/large) cuando se disponga de GPU.",
        "**Aprovechar la información acústica:** incorporar características prosódicas (tono, energía, velocidad) o un "
        "modelo de emoción en el habla para detectar ironía y matices que el texto no conserva.",
    ]:
        vineta(t)

    h1("8. Referencias")
    for r in [
        "Jurafsky, D., & Martin, J. H. (2024). *Speech and language processing* (3.ª ed., borrador). Stanford University. "
        "https://web.stanford.edu/~jurafsky/slp3/",
        "Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to information retrieval*. Cambridge "
        "University Press.",
        "Morris, A. C., Maier, V., & Green, P. (2004). From WER and RIL to MER and WIL: Improved evaluation measures for "
        "connected speech recognition. En *Proceedings of Interspeech 2004* (pp. 2765–2768).",
        "Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of "
        "Machine Learning Research, 12*, 2825–2830.",
        "Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2023). Robust speech recognition "
        "via large-scale weak supervision. En *Proceedings of the 40th International Conference on Machine Learning* "
        "(pp. 28492–28518). PMLR.",
        "Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing "
        "& Management, 24*(5), 513–523.",
        "SYSTRAN. (2024). *faster-whisper: Faster Whisper transcription with CTranslate2* [Software]. "
        "https://github.com/SYSTRAN/faster-whisper",
        "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention is all you need. En *Advances in Neural "
        "Information Processing Systems 30* (pp. 5998–6008).",
    ]:
        p = g["doc"].add_paragraph()
        p.paragraph_format.left_indent = g["Cm"](1.0)
        p.paragraph_format.first_line_indent = g["Cm"](-1.0)
        g["_runs"](p, r)

    h1("Anexo A. Enlaces de entrega y reproducción")
    tabla(["Recurso", "Enlace o ubicación"], [
        ["Repositorio GitHub", REPO],
        ["Notebook ejecutado", f"{REPO}/blob/main/{NOTEBOOK}"],
        ["Abrir en Google Colab", COLAB],
        ["Corpus de audio", "audios/corpus (FLAC, 16 kHz) y audios/externos"],
        ["Resultados", "resultados/ (CSV de métricas, transcripciones, vocabulario IDF, base SQLite)"],
        ["Scripts auxiliares", "scripts/tts_windows.ps1 (síntesis), scripts/ejecutar_notebook.py, scripts/construir_notebook.py"],
    ], titulo="Recursos de la entrega", anchos=[4.2, 12.3], tam=8.5)
    par("**Reproducción local:** clonar el repositorio, crear un entorno virtual con Python 3.11 o superior, instalar "
        "las dependencias de `requirements.txt` y ejecutar todas las celdas del notebook. Los audios están incluidos, "
        "por lo que la síntesis de voz (exclusiva de Windows) no es necesaria. **En Colab:** abrir el enlace anterior y "
        "elegir *Entorno de ejecución → Ejecutar todas*; la primera celda instala las dependencias y clona el "
        "repositorio. La primera transcripción descarga el modelo Whisper small (≈ 480 MB).")
