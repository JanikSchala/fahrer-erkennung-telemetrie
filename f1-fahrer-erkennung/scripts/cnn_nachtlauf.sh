#!/usr/bin/env bash
# Alle CNN-Läufe nacheinander auf einer GPU des Servers, ohne dass der Laptop an sein muss.
# Aufruf im Projektordner: nohup bash scripts/cnn_nachtlauf.sh <gpu-nummer> > /dev/null 2>&1 < /dev/null &
# Protokoll: cnn_nachtlauf.log (je Schritt Start, Ende, Ausgabe). Ohne Tuning bricht die Kette ab (ABBRUCH),
# sonst rechnet ein Fehler in einem Schritt die übrigen Schritte trotzdem (sie hängen nur vom Tuning ab).
# Python: $F1_PYTHON, sonst ~/f1/.venv_cnn/bin/python (Umgebung siehe server.md, Abschnitt CNN).
set -u
cd "$(dirname "$0")/.."
GPU="${1:?GPU-Nummer fehlt, z. B. 2}"
PYTHON="${F1_PYTHON:-$HOME/f1/.venv_cnn/bin/python}"
LOG=cnn_nachtlauf.log
export CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
FEHLER=""

schritt() {
    local name="$1"; shift
    echo "=== $(date '+%F %T') START $name" >> "$LOG"
    if "$PYTHON" -u -m "$@" >> "$LOG" 2>&1; then
        echo "=== $(date '+%F %T') ENDE $name" >> "$LOG"
    else
        echo "=== $(date '+%F %T') FEHLER $name" >> "$LOG"
        FEHLER="$FEHLER $name"
        return 1
    fi
}

echo "=== $(date '+%F %T') Nachtlauf auf GPU $GPU, Python $PYTHON" >> "$LOG"
if ! schritt tuning scripts.rechne_tuning_cnn; then
    echo "ABBRUCH in tuning" >> "$LOG"
    exit 1
fi
schritt stufe_b scripts.rechne_stufe_b main season teamrel --mit-cnn --prozesse 3 || true
schritt stufe_c scripts.rechne_stufe_c cnn --prozesse 3 || true
schritt stufe_a scripts.rechne_stufe_a --mit-cnn --prozesse 3 || true
schritt pruefungen scripts.rechne_cnn_pruefungen --prozesse 3 || true
if [ -z "$FEHLER" ]; then
    echo "FERTIG $(date '+%F %T')" >> "$LOG"
else
    echo "FERTIG mit Fehlern in:$FEHLER $(date '+%F %T')" >> "$LOG"
    exit 1
fi
