"""Stufe C auf dem Server rechnen. Aufruf: python -m scripts.rechne_stufe_c [modell ...] [--prozesse 9] [--rennen-gruppen 5]

Je Modell results/stage_c_<modell>.csv (eine Zeile je Teamwechsel). Fertiges wird nicht neu gerechnet.
Die Testrennen jedes Wechsels liegen in --rennen-gruppen Gruppen; je Gruppe fehlen diese Rennen ganz im
Training. Mit --rennen-gruppen 0 die frühere Variante (Training mit den übrigen Runden derselben Rennen),
dann results/stage_c_samerace_<modell>.csv. Alle Gruppen aller Wechsel laufen parallel, die Modelle nacheinander.
Mit OMP_NUM_THREADS=2 belegen 9 Prozesse etwa 18 Kerne.
Höchstens 9 Prozesse (15 % des Servers, Vorgabe Janik). Tuning-Rennen sind nie im Test.
Modelle mit den getunten Einstellungen aus Stufe B (modelle_erzeugen). Das Modell cnn (1D-CNN) nutzt
results/tuning_cnn.csv und rechnet mit höchstens 3 Prozessen auf einer GPU.
"""
import argparse
import time
import warnings

from src.aufbereitung import aufbereiten, geeignete_fahrer, merkmale_laden
from src.cnn import HOECHSTENS_GPU_PROZESSE, cnn_ergebnisordner, cnn_mit_besten_einstellungen, fuer_rauchtest_ausduennen
from src.einstellungen_waehlen import tuning_rennen_waehlen
from src.konstanten import ERGEBNISORDNER
from src.stufe_c import stufe_c_rechnen, teamwechsel_finden

HOECHSTENS_PROZESSE = 9   # mit 2 BLAS-Threads je Prozess etwa 18 Kerne, höchstens 15 % des Servers (Vorgabe Janik)
MODELLE = ["logreg_l2", "lda", "forest", "logreg_l1"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("modelle", nargs="*", default=MODELLE)
    parser.add_argument("--prozesse", type=int, default=12)
    parser.add_argument("--rennen-gruppen", type=int, default=5)
    argumente = parser.parse_args()
    mit_cnn = "cnn" in argumente.modelle
    prozesse = max(1, min(argumente.prozesse, HOECHSTENS_GPU_PROZESSE if mit_cnn else HOECHSTENS_PROZESSE))
    warnings.filterwarnings("ignore")

    runden = aufbereiten(merkmale_laden())
    tuning_rennen = tuning_rennen_waehlen(runden[runden["driver"].isin(geeignete_fahrer(runden))])
    if mit_cnn:
        runden = fuer_rauchtest_ausduennen(runden)
    print(f"{len(runden)} Runden, {len(teamwechsel_finden(runden))} Wechsel, Tuning-Rennen {tuning_rennen}", flush=True)
    for name in argumente.modelle:
        ordner = cnn_ergebnisordner() if name == "cnn" else ERGEBNISORDNER
        pfad = ordner / (f"stage_c_{name}.csv" if argumente.rennen_gruppen else f"stage_c_samerace_{name}.csv")
        if pfad.exists():
            print(f"  {name}: vorhanden", flush=True)
            continue
        startzeit = time.perf_counter()
        ergebnis = stufe_c_rechnen(runden, name, nie_testen=tuning_rennen, prozesse=prozesse,
                                   rennen_gruppen=argumente.rennen_gruppen or None,
                                   modell=cnn_mit_besten_einstellungen() if name == "cnn" else None)
        ergebnis.assign(seconds=time.perf_counter() - startzeit).to_csv(pfad, index=False)
        print(f"  {name}: als er selbst {ergebnis['share_as_driver'].mean():.3f}, "
              f"als neues Team {ergebnis['share_as_new_team_driver'].mean():.3f}, "
              f"{time.perf_counter() - startzeit:.0f} s", flush=True)


if __name__ == "__main__":
    main()
