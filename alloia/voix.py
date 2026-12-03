"""La voix d'AlloIA : Phonon (sur le processeur) ou un modèle « speech » d'Ollama."""

from __future__ import annotations

import asyncio
import logging
import re
import threading
from collections.abc import Iterator

import numpy as np

from . import ollama_audio
from .phrases import Reechantillonneur

log = logging.getLogger("alloia.voix")


_FIN_PHRASE = re.compile(r"([.!?…;:])(\s+)")
_A_NETTOYER = re.compile(r"[*_#`>|~]|\[\[|\]\]")


def nettoyer_pour_voix(texte: str) -> str:
    texte = _A_NETTOYER.sub(" ", texte)
    return re.sub(r"\s+", " ", texte).strip()


def couper_phrases(tampon: str, premiere: bool) -> tuple[list[str], str]:
    """Sépare les phrases complètes du reste du texte en attente."""
    phrases = []
    while True:
        m = _FIN_PHRASE.search(tampon)
        if not m:
            break
        phrases.append(tampon[: m.end(1)])
        tampon = tampon[m.end() :]
    # Phrase très longue sans ponctuation forte : on coupe à une virgule.
    seuil = 60 if premiere and not phrases else 220
    if len(tampon) > seuil and "," in tampon[20:]:
        i = tampon.rindex(",")
        phrases.append(tampon[: i + 1])
        tampon = tampon[i + 1 :].lstrip()
    return phrases, tampon


class MoteurVoix:
    """Phonon (Gradium) en local via le paquet `ptts`."""

    def __init__(self, modele: str, voix: str = "", vitesse: float = 0.0, materiel: str = "auto"):
        import ptts

        log.info("Chargement de la voix Phonon (%s)…", modele)
        kwargs = {}
        # Phonon est minuscule : le processeur suffit. On utilise la carte
        # graphique seulement si ptts a été compilé pour elle.
        if materiel in ("cuda", "auto") and "cuda" in ptts.available_devices():
            kwargs["device"] = "cuda"
        conditions = {"duration_delta": vitesse} if vitesse else None
        self.tts = ptts.TTS(modele, lang="fr", conditions=conditions, **kwargs)
        self.voix = voix or None
        self.taux = int(self.tts.sample_rate)
        self.verrou = threading.Lock()
        log.info("Voix prête (%s Hz). Voix disponibles : %s", self.taux, ", ".join(self.tts.voices))
        if self.voix:
            log.info("Voix choisie : %s", self.voix)

    def parler(self, texte: str, arret: threading.Event) -> Iterator[np.ndarray]:
        """Produit l'audio (float32, à self.taux Hz) morceau par morceau."""
        with self.verrou:
            if arret.is_set():
                return
            with self.tts.stream(texte, voice=self.voix) as flux:
                for morceau in flux:
                    if arret.is_set():
                        break
                    yield np.asarray(morceau, dtype=np.float32).reshape(-1)


class Voix:
    taux = 24000

    def morceaux(self, texte: str, arret: threading.Event):
        """Produit l'audio float32 (à self.taux Hz) morceau par morceau."""
        raise NotImplementedError

    async def dire(self, texte: str, combine, arret: threading.Event | None = None) -> float:
        """Synthétise `texte` et l'envoie au haut-parleur. Renvoie le délai du premier son."""
        arret = arret or threading.Event()
        boucle = asyncio.get_running_loop()
        file: asyncio.Queue = asyncio.Queue()
        reech = Reechantillonneur(self.taux, 48000)
        debut = boucle.time()

        def produire():
            try:
                for m in self.morceaux(texte, arret):
                    boucle.call_soon_threadsafe(file.put_nowait, m)
            except Exception as exc:  # noqa: BLE001
                log.exception("Erreur de synthèse vocale")
                boucle.call_soon_threadsafe(file.put_nowait, exc)
            finally:
                boucle.call_soon_threadsafe(file.put_nowait, None)

        threading.Thread(target=produire, daemon=True).start()
        premier = None
        while True:
            m = await file.get()
            if m is None or isinstance(m, Exception):
                break
            if premier is None:
                premier = boucle.time() - debut
            pcm48 = reech(m)
            combine.jouer((np.clip(pcm48, -1, 1) * 32767).astype("<i2").tobytes())
        return premier if premier is not None else 0.0


class VoixPhonon(Voix):
    def __init__(self, modele: str, nom: str = "", vitesse: float = 0.0):
        self.moteur = MoteurVoix(modele, nom, vitesse)
        self.taux = self.moteur.taux

    def morceaux(self, texte, arret):
        yield from self.moteur.parler(texte, arret)


class VoixOllama(Voix):
    """Voix produite par Ollama (/v1/audio/speech), par exemple lfm3-omni."""

    taux = 24000

    def __init__(self, adresse: str, modele: str, nom: str = ""):
        self.adresse, self.modele, self.nom = adresse, modele, nom

    def morceaux(self, texte, arret):
        reste = b""
        for bloc in ollama_audio.parler_en_flux(self.adresse, self.modele, texte, self.nom):
            if arret.is_set():
                return
            bloc = reste + bloc
            n = len(bloc) // 2 * 2
            reste = bloc[n:]
            yield np.frombuffer(bloc[:n], dtype="<i2").astype(np.float32) / 32768.0


class VoixSimulee(Voix):
    """Pour les tests : un son de 50 ms par mot."""

    taux = 24000

    def morceaux(self, texte, arret):
        n = int(0.05 * max(1, len(texte.split())) * self.taux)
        t = np.arange(n) / self.taux
        yield (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
