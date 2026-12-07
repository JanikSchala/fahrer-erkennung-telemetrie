"""Ein 1D-CNN (Faltungsnetz) als scikit-learn-Modell, damit es in den Stufen A, B und C wie die übrigen Modelle läuft.

Eingabe ist die übliche Merkmalsmatrix; das Netz sieht davon die vier Kanäle (Geschwindigkeit, Gas, Bremse, Gang)
mit je 400 Rasterpunkten. torch wird erst beim Trainieren geladen, damit das Projekt ohne torch läuft
(requirements-cnn.txt). Gerechnet wird auf dem Server mit GPU; lokal laufen nur die Tests mit winzigen Netzen.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from src.konstanten import KANAELE, RASTERPUNKTE, ZUFALLSSTARTWERT

KANALWERTE = len(KANAELE) * RASTERPUNKTE          # 1600: die Rasterpunkte aller Kanäle
STAPEL_BEI_VORHERSAGE = 2048


def rundenprofile(merkmale: np.ndarray) -> np.ndarray:
    """Die Rasterpunkte jeder Runde als Feld Runden × 4 Kanäle × 400 Punkte (die Kennzahlen bleiben außen vor)."""
    merkmale = np.asarray(merkmale, dtype=np.float32)
    if merkmale.ndim != 2 or merkmale.shape[1] not in (KANALWERTE, KANALWERTE + 5):
        raise ValueError(f"das CNN braucht {KANALWERTE} Rasterspalten (plus 5 Kennzahlen), "
                         f"bekommen: {merkmale.shape}")
    return merkmale[:, :KANALWERTE].reshape(len(merkmale), len(KANAELE), RASTERPUNKTE)


def _netz_bauen(eingaenge: int, breite: int, anzahl_fahrer: int, anzahl_teams: int):
    """Sechs Faltungsschichten mit kreisförmigem Rand (die Runde ist ein Kreis), danach das Mittel über die Runde."""
    import torch
    from torch import nn

    def block(rein, raus, kern):
        return nn.Sequential(nn.Conv1d(rein, raus, kern, padding=kern // 2, padding_mode="circular"),
                             nn.BatchNorm1d(raus), nn.ReLU())

    class Umkehr(torch.autograd.Function):
        """Gradientenumkehr: Der Team-Kopf lernt das Team, die Faltungsschichten lernen, es zu verbergen."""

        @staticmethod
        def forward(kontext, eingabe, staerke):
            kontext.staerke = staerke
            return eingabe.view_as(eingabe)

        @staticmethod
        def backward(kontext, gradient):
            return -kontext.staerke * gradient, None

    class Netz(nn.Module):
        def __init__(self):
            super().__init__()
            a, b, c = 32 * breite, 64 * breite, 128 * breite
            self.merkmale = nn.Sequential(block(eingaenge, a, 7), block(a, a, 7), nn.MaxPool1d(2),
                                          block(a, b, 5), block(b, b, 5), nn.MaxPool1d(2),
                                          block(b, c, 3), block(c, c, 3), nn.AdaptiveAvgPool1d(1), nn.Flatten())
            self.fahrer_kopf = nn.Sequential(nn.Dropout(0.3), nn.Linear(c, anzahl_fahrer))
            self.team_kopf = nn.Linear(c, anzahl_teams) if anzahl_teams else None

        def forward(self, eingabe, staerke=0.0):
            gemeinsam = self.merkmale(eingabe)
            team = self.team_kopf(Umkehr.apply(gemeinsam, staerke)) if self.team_kopf is not None else None
            return self.fahrer_kopf(gemeinsam), team

    return Netz()


class CnnKlassifikator(ClassifierMixin, BaseEstimator):
    """1D-CNN auf den vier Kanälen einer Runde.

    breite vervielfacht die Zahl der Filter; verschiebung ist die größte zufällige Verschiebung der Runde beim
    Training (in Rasterpunkten, gegen kleine Ungenauigkeiten in der Lage). gegen_team > 0 bestraft das Netz,
    wenn sich aus seinen Merkmalen das Team ablesen lässt (fit braucht dann teams). geraet: "auto" nimmt die GPU,
    falls vorhanden, sonst die CPU.
    """

    def __init__(self, breite: int = 2, epochen: int = 30, verschiebung: int = 3, stapelgroesse: int = 256,
                 lernrate: float = 3e-3, gegen_team: float = 0.0, startwert: int = ZUFALLSSTARTWERT,
                 geraet: str = "auto"):
        self.breite = breite
        self.epochen = epochen
        self.verschiebung = verschiebung
        self.stapelgroesse = stapelgroesse
        self.lernrate = lernrate
        self.gegen_team = gegen_team
        self.startwert = startwert
        self.geraet = geraet

    def _geraet(self):
        import torch
        if self.geraet == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.geraet)

    def fit(self, X, y, teams=None):
        import torch
        from torch import nn
        if self.gegen_team > 0 and teams is None:
            raise ValueError("gegen_team braucht teams")
        profile = rundenprofile(X)
        y = np.asarray(y)
        self.classes_, fahrernummer = np.unique(y, return_inverse=True)
        teamnamen, teamnummer = (np.unique(np.asarray(teams), return_inverse=True) if self.gegen_team > 0
                                 else (np.array([]), np.zeros(len(y), dtype=int)))
        # Standardisierung je Kanal, nur aus den Trainingsrunden
        self.mittel_ = profile.mean(axis=(0, 2), keepdims=True)
        self.streuung_ = profile.std(axis=(0, 2), keepdims=True) + 1e-6

        torch.manual_seed(self.startwert)
        zufall = np.random.default_rng(self.startwert)
        geraet = self._geraet()
        eingabe = torch.tensor((profile - self.mittel_) / self.streuung_, device=geraet)
        ziel_fahrer = torch.tensor(fahrernummer, device=geraet)
        ziel_team = torch.tensor(teamnummer, device=geraet)
        self.bauplan_ = (profile.shape[1], self.breite, len(self.classes_), len(teamnamen))
        netz = _netz_bauen(*self.bauplan_).to(geraet)
        optimierer = torch.optim.AdamW(netz.parameters(), lr=1e-3, weight_decay=1e-2)
        stapel_je_epoche = int(np.ceil(len(y) / self.stapelgroesse))
        zeitplan = torch.optim.lr_scheduler.OneCycleLR(optimierer, max_lr=self.lernrate,
                                                       total_steps=self.epochen * stapel_je_epoche)
        verlust = nn.CrossEntropyLoss(label_smoothing=0.1)
        for epoche in range(self.epochen):
            netz.train()
            staerke = self.gegen_team * min(1.0, epoche / 10)      # Bestrafung langsam einschalten
            reihenfolge = torch.tensor(zufall.permutation(len(y)), device=geraet)
            for stapel in reihenfolge.split(self.stapelgroesse):
                if len(stapel) < 2:                                 # BatchNorm braucht mindestens zwei Runden
                    zeitplan.step()
                    continue
                verschoben = torch.roll(eingabe[stapel], int(zufall.integers(-self.verschiebung,
                                                                              self.verschiebung + 1)), dims=2)
                fahrer_ausgabe, team_ausgabe = netz(verschoben, staerke)
                fehler = verlust(fahrer_ausgabe, ziel_fahrer[stapel])
                if team_ausgabe is not None:
                    fehler = fehler + verlust(team_ausgabe, ziel_team[stapel])
                optimierer.zero_grad()
                fehler.backward()
                optimierer.step()
                zeitplan.step()
        netz.eval()
        self.netz_ = netz.cpu()
        return self

    def predict_proba(self, X) -> np.ndarray:
        import torch
        profile = (rundenprofile(X) - self.mittel_) / self.streuung_
        geraet = self._geraet()
        netz = self.netz_.to(geraet)
        teile = []
        with torch.no_grad():
            for anfang in range(0, len(profile), STAPEL_BEI_VORHERSAGE):
                stapel = torch.tensor(profile[anfang:anfang + STAPEL_BEI_VORHERSAGE], device=geraet)
                teile.append(torch.softmax(netz(stapel)[0], dim=1).cpu().numpy())
        self.netz_ = netz.cpu()
        return np.concatenate(teile) if teile else np.zeros((0, len(self.classes_)))

    def __getstate__(self):
        """Beim Pickeln (z. B. für parallele Prozesse) nur Gewichte und Bauplan speichern, nicht die Netzklasse."""
        zustand = self.__dict__.copy()
        if "netz_" in zustand:
            zustand["netz_"] = {name: wert.cpu() for name, wert in zustand["netz_"].state_dict().items()}
        return zustand

    def __setstate__(self, zustand):
        self.__dict__.update(zustand)
        if isinstance(self.__dict__.get("netz_"), dict):
            netz = _netz_bauen(*self.bauplan_)
            netz.load_state_dict(self.netz_)
            self.netz_ = netz.eval()

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
