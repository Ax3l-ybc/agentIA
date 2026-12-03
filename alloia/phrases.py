"""Découpe le flux du micro en phrases, avec le détecteur de parole Silero.

Une phrase est terminée après une courte pause : son audio (16 kHz) est alors
envoyé tel quel au modèle, qui l'écoute directement.
"""

from __future__ import annotations

import pathlib

import numpy as np

TAUX = 16000
BLOC = 512  # 32 ms, taille attendue par Silero


def detecteur_silero():
    return DetecteurSilero()


class DetecteurSilero:
    """Détecteur de parole Silero (fourni avec faster-whisper), utilisé en continu."""

    def __init__(self):
        import onnxruntime
        from faster_whisper.utils import get_assets_path

        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        options.log_severity_level = 4
        self.session = onnxruntime.InferenceSession(
            str(pathlib.Path(get_assets_path()) / "silero_vad_v6.onnx"),
            providers=["CPUExecutionProvider"],
            sess_options=options,
        )
        self.reinitialiser()

    def reinitialiser(self) -> None:
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros((1, 1, 128), dtype=np.float32)
        self.contexte = np.zeros(64, dtype=np.float32)

    def __call__(self, bloc: np.ndarray) -> float:
        entree = np.concatenate([self.contexte, bloc.astype(np.float32)])[None, :]
        sortie, self.h, self.c = self.session.run(None, {"input": entree, "h": self.h, "c": self.c})
        self.contexte = bloc[-64:].astype(np.float32)
        return float(np.asarray(sortie).reshape(-1)[0])


class Reechantillonneur:
    """Rééchantillonnage linéaire continu (sans clic entre deux morceaux)."""

    def __init__(self, taux_entree: int, taux_sortie: int):
        self.pas_ = taux_entree / taux_sortie
        self.position = 0.0  # position du prochain échantillon de sortie
        self.precedent = np.zeros(0, dtype=np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.pas_ == 1.0:
            return x.astype(np.float32)
        tampon = np.concatenate([self.precedent, x.astype(np.float32)])
        if len(tampon) < 2:
            self.precedent = tampon
            return np.zeros(0, dtype=np.float32)
        positions = np.arange(self.position, len(tampon) - 1, self.pas_)
        sortie = np.interp(positions, np.arange(len(tampon)), tampon).astype(np.float32)
        suivante = self.position + len(positions) * self.pas_
        garde = int(np.floor(suivante))
        self.precedent = tampon[garde:]
        self.position = suivante - garde
        return sortie


class DecoupeurPhrases:
    def __init__(self, prob_parole, pause_s: float = 0.9, max_phrase_s: float = 25.0,
                 min_parole_s: float = 0.3, anticipation_s: float | None = None):
        self.prob_parole = prob_parole
        # Envoi anticipé : après `anticipation_s` de silence, la phrase « probablement finie »
        # est proposée (sur_provisoire) ; si la personne reprend la parole, sur_reprise.
        self.anticipation_s = anticipation_s
        self.sur_provisoire = None
        self.sur_reprise = None
        self.pause_s = pause_s
        self.max_phrase_s = max_phrase_s  # Gemma écoute au plus 30 s d'un coup
        self.min_parole_s = min_parole_s
        self.reinitialiser()

    def reinitialiser(self) -> None:
        self.reech = Reechantillonneur(24000, TAUX)
        self.reste = np.zeros(0, dtype=np.float32)
        self.avant = np.zeros(0, dtype=np.float32)  # 0,3 s gardées avant la parole
        self.blocs: list[np.ndarray] = []
        self.parle = False
        self.silence_s = 0.0
        self.parole_s = 0.0
        self.provisoire = False
        if hasattr(self.prob_parole, "reinitialiser"):
            self.prob_parole.reinitialiser()

    @property
    def en_cours(self) -> bool:
        """Vrai si la personne est en train de dire une phrase."""
        return self.parle

    def terminer(self) -> np.ndarray | None:
        """La phrase interrompue (combiné reposé en pleine phrase), ou None s'il n'y en a pas."""
        phrase = self._sans_silence() if self.parle and self.parole_s >= self.min_parole_s else None
        self.blocs, self.parle, self.provisoire = [], False, False
        return phrase

    def _sans_silence(self) -> np.ndarray:
        """La phrase sans son silence de fin (inutile au modèle, qui l'écouterait pour rien) :
        on n'en garde que 0,2 s. La phrase provisoire et la définitive sont donc identiques."""
        silencieux = int(round(self.silence_s * TAUX / BLOC)) - int(0.2 * TAUX / BLOC)
        garder = self.blocs[:len(self.blocs) - silencieux] if silencieux > 0 else self.blocs
        return np.concatenate(garder)

    def ajouter(self, trame_24k: np.ndarray) -> list[np.ndarray]:
        """Ajoute 80 ms de micro. Renvoie les phrases terminées (audio 16 kHz)."""
        self.reste = np.concatenate([self.reste, self.reech(trame_24k)])
        phrases = []
        while len(self.reste) >= BLOC:
            bloc, self.reste = self.reste[:BLOC], self.reste[BLOC:]
            voix = self.prob_parole(bloc) > 0.5
            if voix and not self.parle:
                self.parle = True
                self.blocs = [self.avant.copy()]
                self.parole_s = self.silence_s = 0.0
            if self.parle:
                self.blocs.append(bloc)
                if voix:
                    self.silence_s = 0.0
                    self.parole_s += BLOC / TAUX
                    if self.provisoire:  # finalement, la personne n'avait pas fini
                        self.provisoire = False
                        if self.sur_reprise:
                            self.sur_reprise()
                else:
                    self.silence_s += BLOC / TAUX
                duree = sum(len(b) for b in self.blocs) / TAUX
                if (self.anticipation_s and not self.provisoire and self.silence_s >= self.anticipation_s
                        and self.silence_s < self.pause_s and self.parole_s >= self.min_parole_s):
                    self.provisoire = True
                    if self.sur_provisoire:
                        self.sur_provisoire(self._sans_silence(), self.silence_s)
                if self.silence_s >= self.pause_s or duree >= self.max_phrase_s:
                    if self.parole_s >= self.min_parole_s:  # on ignore les bruits brefs
                        phrases.append(self._sans_silence())
                    self.blocs, self.parle, self.provisoire = [], False, False
                    self.avant = np.zeros(0, dtype=np.float32)
            else:
                self.avant = np.concatenate([self.avant, bloc])[-int(0.3 * TAUX):]
        return phrases
