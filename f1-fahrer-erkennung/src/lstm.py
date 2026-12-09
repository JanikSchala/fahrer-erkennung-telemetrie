"""Ein bidirektionales LSTM als scikit-learn-Modell, zum Vergleich mit dem 1D-CNN (src/cnn.py).

Das LSTM liest die Runde als Folge: vier Kanäle (Geschwindigkeit, Gas, Bremse, Gang) über die relative Rundendistanz.
Die 400 Rasterpunkte werden auf 100 Schritte gemittelt (Schrittweite 4), damit das Training in vertretbarer Zeit
läuft. Gleiche Schnittstelle, Standardisierung und Verschiebung wie beim CNN; torch wird erst beim Trainieren geladen.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from src.cnn import STAPEL_BEI_VORHERSAGE, rundenprofile
from src.konstanten import RASTERPUNKTE, ZUFALLSSTARTWERT, probelauf

SCHRITTWEITE = 4                      # 400 Rasterpunkte → 100 Schritte für das LSTM


def _netz_bauen(eingaenge: int, versteckt: int, anzahl_fahrer: int):
    """Mittel über je SCHRITTWEITE Punkte, ein bidirektionales LSTM, Mittel über die Schritte, linearer Kopf."""
    import torch
    from torch import nn

    class Netz(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(eingaenge, versteckt, batch_first=True, bidirectional=True)
            self.kopf = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * versteckt, anzahl_fahrer))

        def forward(self, eingabe):                                    # Runden × Kanäle × Punkte
            schritte = torch.nn.functional.avg_pool1d(eingabe, SCHRITTWEITE).transpose(1, 2)
            ausgabe, _ = self.lstm(schritte)
            return self.kopf(ausgabe.mean(dim=1))

    return Netz()


class LstmKlassifikator(ClassifierMixin, BaseEstimator):
    """Bidirektionales LSTM auf den vier Kanälen einer Runde.

    versteckt ist die Zahl der Zustände je Richtung; verschiebung die größte zufällige Verschiebung der Runde beim
    Training (in Rasterpunkten). geraet: "auto" nimmt die GPU, falls vorhanden, sonst die CPU.
    """

    def __init__(self, versteckt: int = 64, epochen: int = 30, verschiebung: int = 10, stapelgroesse: int = 256,
                 lernrate: float = 3e-3, startwert: int = ZUFALLSSTARTWERT, geraet: str = "auto"):
        self.versteckt = versteckt
        self.epochen = epochen
        self.verschiebung = verschiebung
        self.stapelgroesse = stapelgroesse
        self.lernrate = lernrate
        self.startwert = startwert
        self.geraet = geraet

    def _geraet(self):
        import torch
        if self.geraet == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.geraet)

    def fit(self, X, y):
        import torch
        from torch import nn
        profile = rundenprofile(X)
        y = np.asarray(y)
        self.classes_, fahrernummer = np.unique(y, return_inverse=True)
        self.mittel_ = profile.mean(axis=(0, 2), keepdims=True)
        self.streuung_ = profile.std(axis=(0, 2), keepdims=True) + 1e-6

        torch.manual_seed(self.startwert)
        zufall = np.random.default_rng(self.startwert)
        geraet = self._geraet()
        eingabe = torch.tensor((profile - self.mittel_) / self.streuung_, device=geraet)
        ziel = torch.tensor(fahrernummer, device=geraet)
        self.bauplan_ = (profile.shape[1], self.versteckt, len(self.classes_))
        netz = _netz_bauen(*self.bauplan_).to(geraet)
        optimierer = torch.optim.AdamW(netz.parameters(), lr=1e-3, weight_decay=1e-2)
        stapel_je_epoche = int(np.ceil(len(y) / self.stapelgroesse))
        epochen = 1 if probelauf() else self.epochen
        zeitplan = torch.optim.lr_scheduler.OneCycleLR(optimierer, max_lr=self.lernrate,
                                                       total_steps=epochen * stapel_je_epoche)
        verlust = nn.CrossEntropyLoss(label_smoothing=0.1)
        for _ in range(epochen):
            netz.train()
            reihenfolge = torch.tensor(zufall.permutation(len(y)), device=geraet)
            for stapel in reihenfolge.split(self.stapelgroesse):
                verschoben = torch.roll(eingabe[stapel], int(zufall.integers(-self.verschiebung,
                                                                              self.verschiebung + 1)), dims=2)
                fehler = verlust(netz(verschoben), ziel[stapel])
                optimierer.zero_grad()
                fehler.backward()
                nn.utils.clip_grad_norm_(netz.parameters(), 1.0)          # LSTMs neigen zu großen Gradienten
                optimierer.step()
                zeitplan.step()
        netz.eval()
        self.netz_ = netz.cpu()
        self.epochen_gelaufen_ = epochen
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
                teile.append(torch.softmax(netz(stapel), dim=1).cpu().numpy())
        self.netz_ = netz.cpu()
        return np.concatenate(teile) if teile else np.zeros((0, len(self.classes_)))

    def __getstate__(self):
        """Beim Pickeln (parallele Prozesse) nur Gewichte und Bauplan speichern."""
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
