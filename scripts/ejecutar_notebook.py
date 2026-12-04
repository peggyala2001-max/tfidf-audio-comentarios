"""Ejecuta el notebook de principio a fin y guarda las salidas en el mismo archivo."""
from pathlib import Path
import sys, time
import nbformat
from nbclient import NotebookClient

BASE = Path(__file__).resolve().parent.parent
ruta = BASE / "M11TF_ALA-PEGGY_TFIDF_Audio.ipynb"
nb = nbformat.read(ruta, as_version=4)
cliente = NotebookClient(nb, timeout=None, kernel_name="tf-audio", allow_errors=False,
                         resources={"metadata": {"path": str(BASE)}})
inicio = time.perf_counter()
try:
    cliente.execute()
finally:
    nbformat.write(nb, ruta)
    print(f"Notebook guardado ({time.perf_counter() - inicio:.0f} s)", flush=True)
