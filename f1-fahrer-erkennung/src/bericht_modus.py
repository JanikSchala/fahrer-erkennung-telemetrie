"""Modus des Bericht-Notebooks: lesen, neu rechnen oder kurz zur Probe rechnen.

Die Umgebungsvariablen müssen gesetzt sein, bevor etwas aus src importiert wird: src.konstanten legt den
Ergebnisordner beim ersten Import fest. Deshalb importiert dieses Modul nichts aus src.
"""
import sys
from pathlib import Path

MODI = ("lesen", "neu", "probelauf")
ORDNER_JE_MODUS = {"lesen": "results", "neu": "results/neu", "probelauf": "results/probelauf"}
PROJEKTORDNER = Path(__file__).resolve().parent.parent


def umgebung_fuer_modus(modus: str, gpu: str = "0") -> dict[str, str]:
    """Umgebungsvariablen für den Modus.

    lesen: nur die fertigen Ergebnisse aus results/ zeigen, nichts rechnen.
    neu: alles neu rechnen nach results/neu/ (results/ bleibt unberührt), das CNN auf der GPU `gpu`.
    probelauf: alles kurz rechnen (jede 5. Runde, eine Einstellung, eine Epoche) nach results/probelauf/.
    Immer 2 BLAS-Threads je Prozess (Server höchstens 15 %).
    """
    if modus not in MODI:
        raise ValueError(f"unbekannter Modus {modus!r}, erlaubt: {', '.join(MODI)}")
    ordner = ORDNER_JE_MODUS[modus]
    geladen = sys.modules.get("src.konstanten")
    if geladen is not None and Path(geladen.ERGEBNISORDNER) != PROJEKTORDNER / ordner:
        raise RuntimeError(f"src ist schon mit dem Ergebnisordner {geladen.ERGEBNISORDNER} geladen; für den Modus "
                           f"{modus!r} den Kernel neu starten und diese Zelle zuerst ausführen.")
    umgebung = {name: "2" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    umgebung.update(F1_ERGEBNISORDNER=ordner, F1_PROBELAUF="1" if modus == "probelauf" else "0", CNN_RAUCHTEST="0")
    if modus != "lesen":
        umgebung["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return umgebung
