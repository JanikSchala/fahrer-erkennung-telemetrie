"""PILOT (Wegwerf-Code, Stand 2026-12-02): Machbarkeitstest "Fahrer aus der Telemetrie einer Runde erkennen".

Nur zur Referenz fuer die FastF1-Aufrufe und die erste Idee der Merkmale. Nicht als
Projektcode verwenden: kein Test, ein Durchlauf, keine Optimierung, Cache-Pfad
zeigt auf den Cache des Portfolio-Projekts (offline), nur 6 Rennen 2024.

Ergebnis des Laufs (2402 Runden, 6 Rennen, 15 Fahrer in allen Rennen):
  Stufe A (Teamkollegen, Split in der Rennhaelfte): 84 % im Mittel ueber 51 Duelle (Zufall 50 %)
  Stufe B (Leave-one-race-out): LogReg 19,0 %, LDA 19,7 %, KNN 14,4 %, Forest 27,6 % (Zufall 6,7 %)
  Team richtig: 28,1 / 29,1 / 23,6 / 40,2 %
"""
import warnings
import numpy as np
import pandas as pd
import fastf1
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
warnings.filterwarnings("ignore"); fastf1.set_log_level("ERROR")
C = "/Users/janik/03 Projekte/F1/f1_cache"
fastf1.Cache.enable_cache(C); fastf1.Cache.offline_mode(True)
N_RENNEN, MAX_RUNDEN, GRID = 6, 22, 100

def lap_features(lap):
    t = lap.get_car_data().add_distance()
    if len(t) < 200: return None
    d = t["Distance"].to_numpy(); d = d / d[-1]
    g = np.linspace(0, 1, GRID)
    sp = np.interp(g, d, t["Speed"].to_numpy())
    thr = np.interp(g, d, t["Throttle"].to_numpy())
    brk = np.interp(g, d, t["Brake"].astype(float).to_numpy())
    gear = t["nGear"].to_numpy()
    skalar = [thr.mean(), (thr > 98).mean(), brk.mean(), np.abs(np.diff(gear)).sum(), np.std(np.diff(thr))]
    return np.concatenate([sp, thr, brk, skalar])

rows = []; geladen = 0
for ev in sorted((Path(C) / "2024").iterdir()):
    if geladen >= N_RENNEN: break
    if not any(p.name.endswith("_Race") for p in ev.iterdir()): continue
    try:
        s = fastf1.get_session(2024, ev.name.split("_", 1)[1].replace("_", " "), "R")
        s.load(laps=True, telemetry=True, weather=False, messages=False)
        laps = s.laps.pick_wo_box().pick_track_status("1").pick_quicklaps(1.05)
        if len(laps) < 100: continue
        teams = s.results.set_index("Abbreviation")["TeamName"].to_dict()
        for drv, g in laps.groupby("Driver"):
            g = g.sort_values("LapNumber")
            idx = np.linspace(0, len(g) - 1, min(MAX_RUNDEN, len(g))).astype(int)
            for i in idx:
                f = lap_features(g.iloc[i])
                if f is not None:
                    rows.append(dict(race=ev.name, driver=drv, team=teams.get(drv, "?"), lapno=g.iloc[i]["LapNumber"], f=f))
        geladen += 1; print("geladen:", ev.name, flush=True)
    except Exception as e:
        continue

D = pd.DataFrame(rows)
X = np.vstack(D["f"].to_numpy())
# pro rennen den streckeneffekt abziehen (mittleres profil des rennens)
for r in D["race"].unique():
    m = (D["race"] == r).to_numpy(); X[m] -= X[m].mean(axis=0)
D["i"] = np.arange(len(D))
print(f"\nrunden: {len(D)}, rennen: {D['race'].nunique()}, fahrer: {D['driver'].nunique()}, merkmale: {X.shape[1]}")

# ---------- stufe A: teamkollegen-duell, zeitlich geteilt (erste haelfte trainieren, zweite testen)
accs = []
for (race, team), g in D.groupby(["race", "team"]):
    drivers = g["driver"].unique()
    if len(drivers) != 2: continue
    g = g.sort_values("lapno"); tr = g[g["lapno"] <= g["lapno"].median()]; te = g[g["lapno"] > g["lapno"].median()]
    if tr["driver"].nunique() < 2 or te["driver"].nunique() < 2: continue
    m = make_pipeline(StandardScaler(), PCA(0.95), LogisticRegression(max_iter=2000, C=0.1))
    m.fit(X[tr["i"]], tr["driver"]); accs.append(m.score(X[te["i"]], te["driver"]))
accs = np.array(accs)
print(f"\n[Stufe A] Teamkollegen binaer (Zufall=0.50): {len(accs)} Duelle, mittlere Genauigkeit {accs.mean():.3f}, "
      f"Median {np.median(accs):.3f}, Anteil Duelle >0.6: {(accs > 0.6).mean():.0%}")

# ---------- stufe B: alle fahrer, leave-one-race-out
haeufig = D.groupby("driver")["race"].nunique(); keep = haeufig[haeufig == D["race"].nunique()].index
Dk = D[D["driver"].isin(keep)]; print(f"[Stufe B] fahrer in allen {D['race'].nunique()} rennen: {len(keep)} (Zufall={1/len(keep):.3f})")
team_of = Dk.groupby("driver")["team"].agg(lambda s: s.mode()[0]).to_dict()
modelle = {"LogReg": make_pipeline(StandardScaler(), PCA(0.95), LogisticRegression(max_iter=2000, C=0.1)),
           "LDA": make_pipeline(StandardScaler(), PCA(0.95), LinearDiscriminantAnalysis()),
           "KNN": make_pipeline(StandardScaler(), PCA(0.95), KNeighborsClassifier(15)),
           "RandomForest": RandomForestClassifier(300, min_samples_leaf=2, n_jobs=-1, random_state=0)}
for name, m in modelle.items():
    fahrer_ok, team_ok, n = 0, 0, 0
    for r in Dk["race"].unique():
        tr, te = Dk[Dk["race"] != r], Dk[Dk["race"] == r]
        m.fit(X[tr["i"]], tr["driver"]); p = m.predict(X[te["i"]])
        fahrer_ok += (p == te["driver"].to_numpy()).sum()
        team_ok += np.array([team_of[a] == team_of[b] for a, b in zip(p, te["driver"])]).sum(); n += len(te)
    print(f"  {name:13s} Fahrer richtig: {fahrer_ok/n:.3f} | Team richtig: {team_ok/n:.3f}")
