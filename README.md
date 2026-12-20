# Fahrer oder Auto? Fahrer-Erkennung aus Formel-1-Telemetrie

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-LDA%20%C2%B7%20Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-1D--CNN-EE4C2C?logo=pytorch&logoColor=white)
![FastF1](https://img.shields.io/badge/Daten-FastF1%202022%E2%80%932025-E10600)

Uni-Projekt im Fach Maschinelles Lernen an der OTH Regensburg.

Kann ein Modell an der Telemetrie einer einzelnen Rennrunde (Geschwindigkeit, Gas, Bremse, Gang) erkennen, wer gefahren ist? Und wenn ja, erkennt es den Fahrer oder nur das Auto, in dem er sitzt?

Es erkennt beides, das Auto aber deutlich stärker. Das beste Modell, ein 1D-CNN, ordnet in einem ungesehenen Rennen 89,5 % der Runden dem richtigen von 23 Fahrern zu (Zufall 4,3 %). Nach einem Teamwechsel findet es denselben Fahrer im neuen Auto nur noch zu 14 %. Rund die Hälfte bis zwei Drittel seiner Runden ordnen die Modelle dann dem neuen Auto zu.

![Überblick über alle Stufen](f1-fahrer-erkennung/docs/abbildungen/9-1_ueberblick.png)

---

## Inhalt

1. [Daten](#1-daten)
2. [Aufbereitung](#2-aufbereitung)
3. [Modelle und Teilung](#3-modelle-und-teilung)
4. [Stufe A (Teamkollegen)](#4-stufe-a-teamkollegen)
5. [Stufe B (alle Fahrer)](#5-stufe-b-alle-fahrer)
6. [Stufe C (Teamwechsler)](#6-stufe-c-teamwechsler)
7. [Woran erkannt wird](#7-woran-erkannt-wird)
8. [Fazit und Grenzen](#8-fazit-und-grenzen)
9. [Aufbau des Repos und Ausführen](#9-aufbau-des-repos-und-ausführen)

Ausführlich und mit Code steht alles im Notebook [`ML_proF1_Schala_Janik.ipynb`](f1-fahrer-erkennung/notebooks/ML_proF1_Schala_Janik.ipynb). Dieses README fasst es mit den wichtigsten Abbildungen zusammen.

---

## 1. Daten

Quelle ist [FastF1](https://github.com/theOehrly/Fast-F1), eine Python-Bibliothek für die offiziellen Live-Timing-Daten der Formel 1. Verwendet werden alle Rennen der Saisons 2022 bis 2025, also eine Regel-Ära mit vergleichbaren Autos.

| | |
|---|---|
| Rennen | 91 |
| saubere Runden | 34.204 (ohne Boxenstopp, nur Grünphase, höchstens 5 % langsamer als die schnellste Runde) |
| Fahrer | 31, davon 23 mit genug Runden aus mindestens zwei Saisons |
| Merkmale je Runde | 1.605: vier Kanäle auf je 400 Punkten der Runde plus fünf Kennzahlen |

Jede Runde wird auf 400 gleich verteilte Punkte der Rundendistanz gelegt. Bei etwa 5 km Strecke liegt damit alle 13 m ein Messpunkt, ungefähr so fein wie die Rohdaten.

![Runden je Saison und Team](f1-fahrer-erkennung/docs/abbildungen/2-1_runden_je_saison_und_team.png)

Die nächste Abbildung zeigt das mittlere Rundenprofil von Verstappen und Pérez, beide im Red Bull, in Bahrain 2023. Die Kurven liegen fast übereinander; was den Fahrer verrät, steckt in den kleinen Abweichungen.

![Runde Verstappen gegen Pérez](f1-fahrer-erkennung/docs/abbildungen/2-3_runde_verstappen_perez.png)

Viel stärker als der Fahrer prägt die Strecke das Profil. Allein das Rennen erklärt 98 % der Streuung der Geschwindigkeit, während zwei Teamkollegen bei der Geschwindigkeit nur 4 % des Abstands zwischen zwei Strecken auseinanderliegen.

![Geschwindigkeitsprofil dreier Strecken](f1-fahrer-erkennung/docs/abbildungen/2-4_streckenprofile.png)

## 2. Aufbereitung

Vor dem Training werden die Einflüsse entfernt, die nichts mit dem Fahrer zu tun haben:

- Runden mit Sensorausfall und Runde 1 fallen weg. Von 34.204 Runden bleiben 34.118.
- Das Gas wird je Runde normiert. Bei manchen Autos zeigt Vollgas nur 98 %, und ohne Korrektur würde das Modell diese Kalibrierung lernen statt des Fahrers.
- Von jeder Runde wird das mittlere Profil ihres Rennens abgezogen. Danach erklärt das Rennen 0 % statt 99 % der Streuung.
- Mit leerem Tank ist ein Auto schneller als mit vollem. Auch dieser Kraftstoff-Trend über das Rennen wird abgezogen.

![Leclerc auf drei Strecken, vor und nach dem Abziehen des Rennmittels](f1-fahrer-erkennung/docs/abbildungen/3-3_rennmittel_abziehen.png)

![Kraftstoff-Trend über das Rennen](f1-fahrer-erkennung/docs/abbildungen/3-4_kraftstoff_trend.png)

Im Signal bleibt danach das Auto, denn das Team erklärt immer noch 19 % der Streuung. Eine zweite, „teamrelative“ Variante zieht deshalb zusätzlich das Teammittel ab.

![Teammittel abziehen](f1-fahrer-erkennung/docs/abbildungen/3-5_teammittel_abziehen.png)

## 3. Modelle und Teilung

Verglichen werden ein lineares Modell, ein Baumverfahren und ein neuronales Netz:

| Modell | Typ | Idee |
|---|---|---|
| LDA (mit Standardisierung und PCA) | linear | trennt die Fahrer entlang weniger Achsen |
| Random Forest | nichtlinear | nutzt dieselben 1.605 Zahlen, findet Wechselwirkungen |
| 1D-CNN (PyTorch) | neuronales Netz | liest die Runde als Kurve und findet Muster entlang der Strecke selbst |

Als Maßstab dient außerdem ein Kontrollmodell, das nur Reifenmischung, Reifenalter und Rundennummer kennt. Es zeigt, wie viel die Rennsituation allein verrät.

Runden desselben Rennens ähneln sich so stark, dass ein Modell bei einer zufälligen Teilung das Rennen auswendig lernen würde. Getestet wird deshalb nur auf Rennen oder Saisons, die im Training fehlen (Leave-one-race-out mit 91 Folds, Saison-Split 2022–2024 gegen 2025). Die Einstellungen der Modelle stammen von 12 eigenen Tuning-Rennen, die nie als Testrennen dienen.

![Teilungen in Training, Test und Tuning](f1-fahrer-erkennung/docs/abbildungen/3-6_teilungen.png)

Mischt man die Runden doch zufällig, liegen die Modelle um 7 bis 45 Prozentpunkte zu hoch.

![Leakage-Beispiel](f1-fahrer-erkennung/docs/abbildungen/6-1_leakage.png)

## 4. Stufe A (Teamkollegen)

In Stufe A muss das Modell nur zwischen zwei Teamkollegen im selben Rennen entscheiden. Auto und Strecke sind gleich, ein verbleibendes Signal kann also nur vom Fahrer kommen. Bei ungesehenen Testrennen (LORO) liegen LDA bei 62 %, Random Forest bei 68 % und das 1D-CNN bei 90 %, der Zufall bei 50 %. Gerechnet wurde über 650 Duelle in 34 Teamkollegen-Paarungen.

![Stufe A: Teamkollegen trennen](f1-fahrer-erkennung/docs/abbildungen/5-1_stufe_a.png)

## 5. Stufe B (alle Fahrer)

In Stufe B treten alle 23 Fahrer gegeneinander an. Hier kann das Modell auch das Auto als Hinweis nutzen.

| Maß (Leave-one-race-out) | Zufall | LDA | Random Forest | 1D-CNN | Kontrollmodell |
|---|---|---|---|---|---|
| Fahrer richtig | 4,3 % | 44,9 % | 45,7 % | **89,5 %** | 7,0 % |
| Team richtig | 10,1 % | 59,4 % | 63,8 % | **95,8 %** | 13,1 % |
| Top-3 | 13,0 % | 72,1 % | 70,9 % | **98,5 %** | 19,1 % |
| Wahl im Team | 50,0 % | 73,1 % | 66,7 % | **93,6 %** | 50,8 % |
| Fahrer, Saison 2025 ungesehen | 5,9 % | 34,7 % | 33,2 % | **59,8 %** | 6,2 % |

![Stufe B, Leave-one-race-out](f1-fahrer-erkennung/docs/abbildungen/6-2_stufe_b_loro.png)

Verwechselt werden vor allem Fahrer desselben Teams, zu sehen an den Kästchen auf der Diagonale. Liegt ein Modell falsch, tippt es viel öfter auf den Teamkollegen, als Raten erwarten ließe.

![Verwechslungsmatrix](f1-fahrer-erkennung/docs/abbildungen/6-3_verwechslungen.png)

Für die Kanal-Ablation kommen die Kanäle nacheinander dazu. Beim CNN bringt das Gas den größten Sprung.

![Kanal-Ablation](f1-fahrer-erkennung/docs/abbildungen/6-4_kanal_ablation.png)

## 6. Stufe C (Teamwechsler)

Stufe C nimmt Fahrer, die das Team gewechselt haben. Ihre Rennen im neuen Team fehlen im Training, das Modell kennt sie also nur aus dem alten Auto.

Im neuen Team erkennen die Modelle den Wechsler nur noch zu 7 bis 15 % (Zufall 3,3 %), im alten waren es 34 bis 78 %. Zwischen 49 und 69 % seiner Runden ordnen sie dem neuen Auto zu, häufig dem neuen Teamkollegen.

![Stufe C: wohin die Runden des Wechslers fallen](f1-fahrer-erkennung/docs/abbildungen/7-1_stufe_c.png)

![Je Wechsel: Anteil der Runden](f1-fahrer-erkennung/docs/abbildungen/7-4_wohin_fallen_die_runden.png)

## 7. Woran erkannt wird

Den größten Anteil an der Wichtigkeit hat bei Fahrer- und Team-Forest der Gang (37 % bzw. 41 %). Laut Saliency reagiert auch das CNN am stärksten auf den Gang.

![Wichtigkeit je Kanal](f1-fahrer-erkennung/docs/abbildungen/8-1_wichtigkeit_je_kanal.png)

Jedes Merkmal streut zwischen Teams stärker als zwischen Teamkollegen.

![Streuungszerlegung](f1-fahrer-erkennung/docs/abbildungen/8-3_streuungszerlegung.png)

In der LDA-Projektion, eingefärbt nach Motorlieferant, bilden die Runden deutliche Gruppen. Der Lieferant erklärt 72 % der Streuung der Teammittel.

![LDA-Projektion nach Motorlieferant](f1-fahrer-erkennung/docs/abbildungen/8-4_lda_projektion.png)

Die Saliency zeigt je Kanal, auf welche Stellen der Runde das Netz reagiert.

![Saliency des 1D-CNN](f1-fahrer-erkennung/docs/abbildungen/8-6_saliency.png)

## 8. Fazit und Grenzen

Erkannt wird beides, vor allem aber das Auto. Alle drei Modelle liegen weit über dem Zufall, auch zwischen Teamkollegen im selben Auto; der Fahrer hinterlässt also eine Spur. Gleichzeitig bleiben Fehler auffällig oft im richtigen Team, die teamrelative Variante verliert deutlich, und nach einem Teamwechsel ist der Fahrer kaum noch zu finden. Offen bleibt, ob das Auto allein wirkt oder die Verbindung aus Fahrer und Auto, weil ein Wechsel auch Teamkollegen und Saison ändert.

Die Ergebnisse haben einige Grenzen:

- Das Tuning ist nicht verschachtelt, die Zahlen können leicht zu gut sein.
- Rennmittel und Kraftstoff-Trend werden auch aus den Runden des Testrennens berechnet (ohne Fahrernamen).
- Jede CNN-Zahl stammt aus einem einzigen Training. Unterschiede von 1 bis 2 Punkten gelten als Rauschen.
- Stufe C beruht auf nur 9 Teamwechseln.
- Wichtigkeit und Saliency zeigen, *was* die Modelle nutzen, nicht *warum*.

## 9. Aufbau des Repos und Ausführen

```
f1-fahrer-erkennung/
├── notebooks/
│   ├── ML_proF1_Schala_Janik.ipynb   # das Projekt in einem Notebook (Kapitel 1–9)
│   └── alt/                          # ältere Detail-Notebooks 01–08
├── src/        # Extraktion, Aufbereitung, Teilungen, Modelle, Stufen A–C, Auswertung
├── scripts/    # lange Rechenläufe (Tuning, Stufen, CNN)
├── tests/      # pytest
├── data/       # extrahierte Merkmale je Rennen (Parquet)
├── results/    # Ergebnisse als CSV, Zwischenstände des vollen Laufs
└── docs/abbildungen/   # alle 36 Abbildungen aus dem Notebook
```

Einrichten:

```bash
cd f1-fahrer-erkennung
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-cnn.txt   # nur für das 1D-CNN
pytest -q
```

Das Notebook liest fertige Zwischenergebnisse aus `results/abgabe/` und läuft damit ohne GPU. Der volle Lauf hat auf einer GPU (NVIDIA RTX 6000 Ada) 16,6 Stunden gedauert. Einen kurzen Probelauf (etwa 25 Minuten am Laptop) startet:

```bash
ABGABE_PROBELAUF=1 jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
  --output-dir /tmp --output probelauf.ipynb notebooks/ML_proF1_Schala_Janik.ipynb
```

Weitere Schalter und die Skripte stehen im [README des Projektordners](f1-fahrer-erkennung/README.md).

---

<details>
<summary><b>Alle Abbildungen aus dem Notebook</b> (36)</summary>

| | |
|---|---|
| ![](f1-fahrer-erkennung/docs/abbildungen/2-1_runden_je_saison_und_team.png) 2.1 Runden je Saison und Team | ![](f1-fahrer-erkennung/docs/abbildungen/2-2_runden_je_fahrer.png) 2.2 Runden je Fahrer und Saison |
| ![](f1-fahrer-erkennung/docs/abbildungen/2-3_runde_verstappen_perez.png) 2.3 Verstappen und Pérez, Bahrain 2023 | ![](f1-fahrer-erkennung/docs/abbildungen/2-4_streckenprofile.png) 2.4 Geschwindigkeit auf drei Strecken |
| ![](f1-fahrer-erkennung/docs/abbildungen/2-5_rundennummer_und_tempo.png) 2.5 Rundennummer und Tempo | ![](f1-fahrer-erkennung/docs/abbildungen/2-6_vollgas_bremse_je_team.png) 2.6 Vollgas- und Bremsanteil je Team |
| ![](f1-fahrer-erkennung/docs/abbildungen/2-7_sensorausfall.png) 2.7 Normale Runde und Sensorausfall | ![](f1-fahrer-erkennung/docs/abbildungen/2-8_korrelation.png) 2.8 Korrelation der Geschwindigkeitspunkte |
| ![](f1-fahrer-erkennung/docs/abbildungen/3-1_runde_eins.png) 3.1 Runde 1 gegenüber dem Rennen | ![](f1-fahrer-erkennung/docs/abbildungen/3-2_gas_normierung.png) 3.2 Gas-Plateau vor und nach der Normierung |
| ![](f1-fahrer-erkennung/docs/abbildungen/3-3_rennmittel_abziehen.png) 3.3 Rennmittel abziehen | ![](f1-fahrer-erkennung/docs/abbildungen/3-4_kraftstoff_trend.png) 3.4 Kraftstoff-Trend |
| ![](f1-fahrer-erkennung/docs/abbildungen/3-5_teammittel_abziehen.png) 3.5 Teammittel abziehen | ![](f1-fahrer-erkennung/docs/abbildungen/3-6_teilungen.png) 3.6 Teilungen |
| ![](f1-fahrer-erkennung/docs/abbildungen/4-1_cnn_aufbau.png) 4.1 Aufbau des 1D-CNN | ![](f1-fahrer-erkennung/docs/abbildungen/4-2_tuning.png) 4.2 Tuning |
| ![](f1-fahrer-erkennung/docs/abbildungen/5-1_stufe_a.png) 5.1 Stufe A | ![](f1-fahrer-erkennung/docs/abbildungen/5-2_duelle_verteilung.png) 5.2 Genauigkeit je Duell |
| ![](f1-fahrer-erkennung/docs/abbildungen/5-3_paarungen.png) 5.3 Genauigkeit je Paarung | ![](f1-fahrer-erkennung/docs/abbildungen/6-1_leakage.png) 6.1 Leakage-Beispiel |
| ![](f1-fahrer-erkennung/docs/abbildungen/6-2_stufe_b_loro.png) 6.2 Stufe B, LORO | ![](f1-fahrer-erkennung/docs/abbildungen/6-3_verwechslungen.png) 6.3 Verwechslungen |
| ![](f1-fahrer-erkennung/docs/abbildungen/6-4_kanal_ablation.png) 6.4 Kanal-Ablation | ![](f1-fahrer-erkennung/docs/abbildungen/6-5_saison_split.png) 6.5 Saison-Split |
| ![](f1-fahrer-erkennung/docs/abbildungen/6-6_teamrelativ.png) 6.6 Normal gegen teamrelativ | ![](f1-fahrer-erkennung/docs/abbildungen/7-1_stufe_c.png) 7.1 Stufe C |
| ![](f1-fahrer-erkennung/docs/abbildungen/7-2_stufe_c_je_wechsel.png) 7.2 Stufe C je Wechsel | ![](f1-fahrer-erkennung/docs/abbildungen/7-3_altes_gegen_neues_team.png) 7.3 Altes gegen neues Team |
| ![](f1-fahrer-erkennung/docs/abbildungen/7-4_wohin_fallen_die_runden.png) 7.4 Wohin die Runden fallen | ![](f1-fahrer-erkennung/docs/abbildungen/8-1_wichtigkeit_je_kanal.png) 8.1 Wichtigkeit je Kanal |
| ![](f1-fahrer-erkennung/docs/abbildungen/8-2_wichtigkeit_entlang_der_runde.png) 8.2 Wichtigkeit entlang der Runde | ![](f1-fahrer-erkennung/docs/abbildungen/8-3_streuungszerlegung.png) 8.3 Streuungszerlegung |
| ![](f1-fahrer-erkennung/docs/abbildungen/8-4_lda_projektion.png) 8.4 LDA-Projektion | ![](f1-fahrer-erkennung/docs/abbildungen/8-5_cnn_eingabe_veraendert.png) 8.5 CNN mit veränderter Eingabe |
| ![](f1-fahrer-erkennung/docs/abbildungen/8-6_saliency.png) 8.6 Saliency | ![](f1-fahrer-erkennung/docs/abbildungen/9-1_ueberblick.png) 9.1 Überblick |

</details>
