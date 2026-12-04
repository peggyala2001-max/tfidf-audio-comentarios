"""Carga las métricas que produce el notebook para usarlas en el informe."""
import json
import pandas as pd


def cargar(res):
    d = {}
    d["resumen"] = json.loads((res / "resumen.json").read_text(encoding="utf-8"))
    d["texto"] = pd.read_csv(res / "metricas_texto.csv")
    d["audio"] = pd.read_csv(res / "metricas_audio.csv")
    d["cond"] = pd.read_csv(res / "metricas_por_condicion.csv", index_col=0)
    d["comp"] = pd.read_csv(res / "comparacion_clasificadores.csv")
    d["whisper"] = pd.read_csv(res / "comparacion_whisper.csv", index_col=0)
    d["ext"] = pd.read_csv(res / "audios_externos.csv", encoding="utf-8-sig")
    p = pd.read_csv(res / "predicciones_audio.csv", encoding="utf-8-sig")
    d["pred"] = p
    d["n"] = len(p)
    d["min"] = p["duracion_s"].sum() / 60
    d["dur_media"] = p["duracion_s"].mean()
    d["asr_medio"] = p["segundos_asr"].mean()
    d["wer_voz"] = p.groupby("voz")["wer"].mean()
    d["wer_vel"] = p.groupby("velocidad")["wer"].mean()
    d["exactas"] = (p["wer"] == 0).mean()
    d["cobertura"] = p["cobertura_vocab"].mean()
    d["terminos"] = p["terminos_activos"].mean()
    d["acc_sent"] = p["acierto_sentimiento"].mean()
    d["acc_asp"] = p["acierto_aspecto"].mean()
    d["fallos"] = int(((p["acierto_sentimiento"] == 0) | (p["acierto_aspecto"] == 0)).sum())
    a = d["audio"].set_index(["tarea", "entrada"])
    d["f1"] = {(t, "texto" if "texto" in e else "audio"): v for (t, e), v in a["F1_macro"].items()}
    e = d["ext"].dropna(subset=["sentimiento_esperado"])
    d["ext_sent"] = (e["sentimiento"] == e["sentimiento_esperado"]).mean()
    d["ext_asp"] = (e["aspecto"] == e["aspecto_esperado"]).mean()
    return d
