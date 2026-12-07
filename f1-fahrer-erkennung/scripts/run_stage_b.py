"""Stufe B auf dem Server rechnen. Aufruf: python -m scripts.run_stage_b [abschnitt ...] [--n-jobs 8]

Abschnitte: main (LORO, alle Modelle), balanced (L2, LDA, Forest mit gleich gewichteten Fahrern), nuisance (Kontrollmodell LORO), season (Saison-Split mit Kontrolle),
shuffle (Zufallsteilung als Leakage-Beispiel), channels, grid, align, fuel (Varianten, L2 bzw. LDA, group10),
teamrel (teamrelative Merkmale, LORO und Saison, Einstellungen aus tuning_teamrel_*).
Je Abschnitt und Modell results/stage_b_<tag>_<modell>.csv (eine Zeile) und für die Hauptläufe
results/stage_b_pred_<tag>_<modell>.csv (Vorhersage je Testrunde). Fertiges wird nicht neu gerechnet.
Tuning-Rennen sind nie Testrennen.
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.konstanten import ERGEBNISORDNER
from src.aufbereitung import raster_vergroebern, geeignete_fahrer, merkmalsmatrix, merkmale_laden, aufbereiten, teammittel_abziehen
from src.bewertung import ueber_aufteilungen_bewerten
from src.modelle import modelle_erzeugen, mit_gleich_gewichteten_fahrern
from src.stufe_b import ergebnistabelle, stufe_b_rechnen
from src.einstellungen_waehlen import GITTER_KONTROLLMODELL, tuning_rennen_waehlen, modelle_mit_besten_einstellungen

MAX_JOBS = 9                   # mit 2 BLAS-Threads je Prozess etwa 18 Kerne, höchstens 15 % des Servers (Vorgabe Janik)
SECTIONS = ["main", "balanced", "nuisance", "season", "shuffle", "channels", "grid", "align", "fuel", "teamrel"]
CHANNEL_SETS = {"speed": ("speed",), "speed_throttle": ("speed", "throttle"),
                "speed_throttle_brake": ("speed", "throttle", "brake"),
                "all_channels": ("speed", "throttle", "brake", "gear"), "all": None}


def store(tag, df, models, split, skip, n_jobs, preds=False, **kw):
    """Je Modell rechnen und speichern, außer es liegt schon vor."""
    for name, model in models.items():
        path = ERGEBNISORDNER / f"stage_b_{tag}_{name}.csv"
        if path.exists():
            print(f"  {tag}/{name}: vorhanden", flush=True)
            continue
        t0 = time.perf_counter()
        res = stufe_b_rechnen(df, {name: model}, split, nie_testen=skip, prozesse=n_jobs, **kw)
        table = ergebnistabelle(res).assign(tag=tag, seconds=time.perf_counter() - t0)
        if preds:
            res[name].vorhersagen.to_csv(ERGEBNISORDNER / f"stage_b_pred_{tag}_{name}.csv", index=False)
        table.to_csv(path, index=False)
        r = table.iloc[0]
        print(f"  {tag}/{name}: Fahrer {r.accuracy:.3f}, Team {r.team_accuracy:.3f}, Top-3 {r.top3:.3f}, "
              f"Zufall {r.chance:.3f}, {r.seconds:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sections", nargs="*", default=SECTIONS)
    ap.add_argument("--n-jobs", type=int, default=8)
    a = ap.parse_args()
    n_jobs = max(1, min(a.n_jobs, MAX_JOBS))
    warnings.filterwarnings("ignore")

    raw = merkmale_laden()
    base = aufbereiten(raw)
    skip = tuning_rennen_waehlen(base[base["driver"].isin(geeignete_fahrer(base))])
    print(f"{len(base)} Runden, {len(skip)} Tuning-Rennen nie im Test, n_jobs={n_jobs}", flush=True)
    models = modelle_erzeugen()
    nuisance = {n: m for n, m in modelle_mit_besten_einstellungen("tuning_nuisance_").items() if n in GITTER_KONTROLLMODELL}
    l2 = {"logreg_l2": models["logreg_l2"]}

    for section in a.sections:
        print(f"\n== {section} ==", flush=True)
        if section == "main":
            order = ["lda", "logreg_l2", "knn", "tree", "forest", "logreg_l1"]
            store("loro", base, {n: models[n] for n in order}, "loro", skip, n_jobs, preds=True)
        elif section == "balanced":
            store("loro_balanced", base, {n: mit_gleich_gewichteten_fahrern(models[n]) for n in ("lda", "logreg_l2", "forest")},
                  "loro", skip, n_jobs, preds=True)
        elif section == "nuisance":
            store("loro_nuisance", base, nuisance, "loro", skip, n_jobs, preds=True, merkmalsart="nuisance")
        elif section == "season":
            store("season", base, models, "season", skip, n_jobs, preds=True)
            store("season_nuisance", base, nuisance, "season", skip, n_jobs, preds=True, merkmalsart="nuisance")
        elif section == "shuffle":
            path = ERGEBNISORDNER / "stage_b_shuffle_logreg_l2.csv"
            if not path.exists():
                d = base[base["driver"].isin(geeignete_fahrer(base))].reset_index(drop=True)
                tr, te = train_test_split(np.arange(len(d)), test_size=0.2, shuffle=True, random_state=42)
                r = ueber_aufteilungen_bewerten(models["logreg_l2"], merkmalsmatrix(d), d["driver"].to_numpy(), [(tr, te)])
                pd.DataFrame([{"model": "logreg_l2", "split": "shuffle", "accuracy": r.genauigkeit, "top3": r.top3,
                               "tag": "shuffle"}]).to_csv(path, index=False)
                print(f"  shuffle/logreg_l2: {r.genauigkeit:.3f}", flush=True)
        elif section == "channels":
            for label, chans in CHANNEL_SETS.items():
                store(f"channels_{label}", base, l2, "group10", skip, n_jobs, kanaele=chans)
        elif section == "grid":
            for g in (100, 200):
                store(f"grid_{g}", raster_vergroebern(base, g), l2, "group10", skip, n_jobs)
        elif section == "align":
            store("align", aufbereiten(raw, ausrichten=True), l2, "group10", skip, n_jobs)
        elif section == "fuel":
            lda = {"lda": models["lda"]}
            store("fuel_trend_lda", base, lda, "group10", skip, n_jobs)
            no_trend = aufbereiten(raw, kraftstoff_trend=False)
            store("fuel_none", no_trend, {**l2, **lda}, "group10", skip, n_jobs)
        elif section == "teamrel":
            names = ("lda", "logreg_l2", "forest")
            missing = [n for n in names if not (ERGEBNISORDNER / f"tuning_teamrel_{n}.csv").exists()]
            if missing:
                raise SystemExit(f"Tuning fehlt: {missing} (run_tuning --team-relative)")
            teamrel = {n: m for n, m in modelle_mit_besten_einstellungen("tuning_teamrel_").items() if n in names}
            rel = teammittel_abziehen(base).reset_index(drop=True)
            store("loro_teamrel", rel, teamrel, "loro", skip, n_jobs, preds=True)
            store("season_teamrel", rel, teamrel, "season", skip, n_jobs, preds=True)
        else:
            raise SystemExit(f"unbekannter Abschnitt {section}")


if __name__ == "__main__":
    main()
