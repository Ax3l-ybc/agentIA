"""Télécharge l'écoute (Whisper) et la voix (Phonon) une fois pour toutes : appelé par installer.bat."""

from __future__ import annotations

import os
import sys


def main() -> int:
    from .reglages import ErreurReglages, charger

    try:
        r = charger()
    except ErreurReglages as exc:
        print(f"PROBLÈME DE RÉGLAGES : {exc}")
        return 1
    if r.jeton_hf:
        os.environ["HF_TOKEN"] = r.jeton_hf

    print(f"       Écoute : Whisper « {r.whisper_modele} » (environ 500 Mo pour « small »)...", flush=True)
    from faster_whisper import WhisperModel

    WhisperModel(r.whisper_modele, device="cpu", compute_type="int8")
    print("       Écoute : OK", flush=True)

    print("       Voix : Phonon (environ 200 Mo)...", flush=True)
    try:
        import ptts

        tts = ptts.TTS(r.voix_modele, lang="fr")
        print("       Voix : OK. Voix disponibles : " + ", ".join(tts.voices), flush=True)
    except Exception as exc:  # noqa: BLE001
        texte = str(exc)
        print(f"\n       La voix Phonon n'a pas pu être téléchargée : {texte[:300]}")
        if any(m in texte for m in ("GatedRepo", "Authentication", "401", "403", "restricted", "gated")):
            print(
                "       Phonon est « protégé » sur Hugging Face : il faut accepter ses conditions et\n"
                "       mettre votre jeton dans config.yaml (voir le README, « La voix Phonon »),\n"
                "       puis relancer installer.bat."
            )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
