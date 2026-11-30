"""Parler à Claude Code : `parler-claude` dans PowerShell, depuis le dossier de votre projet.

    parler-claude                  lecture seule (ou le réglage de config.yaml)
    parler-claude --modifications  il peut aussi modifier les fichiers du projet
    parler-claude --tout           il fait tout sans demander (commandes comprises)
    parler-claude --reprendre      reprend la dernière conversation de ce dossier
    parler-claude --modele sonnet  un autre modèle (sonnet, haiku : plus rapides)
    parler-claude --lister-audio   les micros et écouteurs du PC
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import pathlib
import socket
import sys
import threading

log = logging.getLogger("claude_voix")

RACINE = pathlib.Path(__file__).resolve().parent.parent

CONSIGNES_VOIX = """\
# Conversation à la voix
L'utilisateur te parle au micro : sa voix est transcrite automatiquement, il peut donc y avoir \
des erreurs de transcription (mots mal compris, noms de fichiers déformés). Devine le sens le plus \
probable ; si c'est vraiment ambigu, pose une courte question.
Tes réponses sont lues à voix haute par une synthèse vocale. Le texte s'affiche aussi à l'écran.
- Réponds en français, comme à l'oral : des phrases courtes et naturelles. Deux à quatre phrases \
suffisent en général, sauf si l'utilisateur demande une explication détaillée.
- Pas de Markdown, pas de listes à puces, pas de tableaux, pas d'emoji.
- Ne dicte jamais de code, de commandes, de chemins complets ni d'adresses web : dis ce que c'est \
(« j'ai corrigé la fonction de connexion dans le fichier config »). Si l'utilisateur a besoin du \
code exact, mets-le dans un bloc de code : il s'affiche à l'écran mais n'est pas lu.
- Avant un travail qui prend du temps, annonce en une phrase ce que tu vas faire.
- À la fin d'une tâche, résume en une ou deux phrases ce que tu as fait et ce qui reste à faire.
"""

AUTORISATIONS_TEXTE = {
    "lecture": "Tu es en lecture seule : tu peux lire, chercher et expliquer, mais pas modifier de "
    "fichier ni lancer de commande (sauf git status, diff, log, show et branch). Si on te demande "
    "une modification, explique ce que tu ferais et dis qu'il faut relancer avec l'option « modifications ».",
    "modifications": "Tu peux lire et modifier les fichiers du projet. Les commandes sont refusées, "
    "sauf celles autorisées dans les réglages ; si tu en as besoin, dis-le simplement.",
    "tout": "Tu as toutes les autorisations : sois prudent, et annonce à voix haute toute action "
    "importante (suppression, commande qui modifie le système, envoi sur internet) avant de la faire.",
}

NOMS_AUTORISATIONS = {
    "lecture": "lecture seule",
    "modifications": "modifications des fichiers autorisées",
    "tout": "TOUT est autorisé, sans demander",
}


def configurer_journal(detail: bool) -> None:
    for flux in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            flux.reconfigure(encoding="utf-8")
    if sys.platform == "win32":  # couleurs dans la console Windows
        os.system("")
    logging.basicConfig(
        level=logging.DEBUG if detail else logging.INFO,
        format="\033[2m%(asctime)s  %(message)s\033[0m",
        datefmt="%H:%M:%S",
    )
    for bavard in ("httpx", "httpcore", "huggingface_hub", "uvicorn", "uvicorn.access",
                   "uvicorn.error", "faster_whisper", "asyncio"):
        logging.getLogger(bavard).setLevel(logging.WARNING)


def premier_port_libre(port: int) -> int:
    for essai in range(port, port + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", essai))
                return essai
            except OSError:
                continue
    raise RuntimeError("Aucun port libre trouvé.")


def consignes(r, autorisation: str) -> str:
    texte = CONSIGNES_VOIX + "\n" + AUTORISATIONS_TEXTE[autorisation]
    if r.consignes_en_plus:
        texte += "\n" + r.consignes_en_plus
    return texte


def ecouter_clavier(boucle: asyncio.AbstractEventLoop, rappel) -> None:
    """Entrée = faire taire Claude (et arrêter ce qu'il fait)."""
    if not sys.stdin or not sys.stdin.isatty():
        return

    def lire():
        for _ in sys.stdin:
            boucle.call_soon_threadsafe(rappel)

    threading.Thread(target=lire, daemon=True).start()


def charger_moteurs(r, simulation: bool) -> None:
    from . import moteurs, serveur_voix

    if simulation:
        serveur_voix.MOTEURS["ecoute"] = moteurs.MoteurEcouteSimulation()
        serveur_voix.MOTEURS["voix"] = moteurs.MoteurVoixSimulation()
        return
    log.info("Chargement de l'écoute (Whisper « %s »)…", r.whisper_modele)
    serveur_voix.MOTEURS["ecoute"] = moteurs.MoteurEcouteWhisper(
        r.whisper_modele, invite=r.vocabulaire, pause_s=r.pause_s
    )
    log.info("Chargement de la voix (Phonon)…")
    serveur_voix.MOTEURS["voix"] = moteurs.MoteurVoix(r.voix_modele, r.voix_nom, r.voix_vitesse)


async def demarrer_serveur(app, port: int):
    import uvicorn

    serveur = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off",
                       ws_ping_interval=None, ws_ping_timeout=None)
    )
    tache = asyncio.create_task(serveur.serve())
    while not serveur.started:
        if tache.done():
            tache.result()
        await asyncio.sleep(0.05)
    return serveur, tache


async def principal(args) -> int:
    import fastapi

    from . import audio, claude_code, serveur_voix
    from .pont import Pont
    from .reglages import ErreurReglages, charger
    from .seance import converser

    try:
        r = charger()
    except ErreurReglages as exc:
        log.error("PROBLÈME DE RÉGLAGES :\n%s", exc)
        return 1
    if r.jeton_hf:
        os.environ["HF_TOKEN"] = r.jeton_hf
    autorisation = args.autorisation or r.autorisation
    dossier = pathlib.Path(args.dossier or os.getcwd()).resolve()
    if not dossier.is_dir():
        log.error("Dossier introuvable : %s", dossier)
        return 1

    # 1. Claude Code
    try:
        commande = claude_code.trouver_claude(r.chemin_claude)
    except claude_code.ErreurClaude as exc:
        log.error("%s", exc)
        return 1
    aide = await asyncio.to_thread(claude_code.options_disponibles, commande)
    options = claude_code.arguments(
        autorisation, aide, consignes(r, autorisation), args.modele or r.modele,
        r.commandes_autorisees, reprendre=args.reprendre,
    )
    session = claude_code.SessionClaude(commande, options, dossier, RACINE / "journal-claude.txt")

    # 2. L'écoute et la voix
    try:
        await asyncio.to_thread(charger_moteurs, r, args.simulation)
    except Exception as exc:  # noqa: BLE001
        texte = str(exc)
        if any(m in texte for m in ("GatedRepo", "Authentication", "401", "403", "restricted")):
            log.error(
                "TÉLÉCHARGEMENT DE LA VOIX PHONON REFUSÉ PAR HUGGING FACE.\n%s\n"
                "Acceptez les conditions sur https://huggingface.co/gradium/phonon-40m-fr, puis mettez "
                "votre jeton dans config.yaml (jeton_huggingface). Voir le README.", texte,
            )
        else:
            log.exception("Impossible de charger l'écoute ou la voix")
        return 1

    # 3. Le serveur local (écoute + voix + pont vers Claude Code), puis le son du PC
    pont = Pont(session, salutation=r.salutation)
    app = fastapi.FastAPI()
    app.include_router(serveur_voix.routeur)
    app.include_router(pont.routeur)
    port = premier_port_libre(r.port)
    serveur, _ = await demarrer_serveur(app, port)
    await session.demarrer()

    if args.simulation:
        combine = audio.CombineSimule([])
    else:
        try:
            combine = audio.CombinePC(r.micro, r.ecouteurs, r.volume)
        except RuntimeError as exc:
            log.error("PROBLÈME DE SON :\n%s", exc)
            await session.arreter()
            return 1
    await combine.demarrer()

    def faire_taire():
        combine.faire_taire()
        asyncio.get_running_loop().create_task(session.interrompre())
        print("\n   \033[2m(Claude se tait)\033[0m", flush=True)

    ecouter_clavier(asyncio.get_running_loop(), faire_taire)
    arret = asyncio.Event()
    print(
        f"\n\033[1mParlez à Claude Code !\033[0m  Dossier : {dossier}\n"
        f"Autorisations : {NOMS_AUTORISATIONS[autorisation]}.  "
        f"Entrée = le faire taire.  Ctrl+C = quitter.\n",
        flush=True,
    )
    if not r.couper_micro_quand_claude_parle:
        print("\033[2m(Micro ouvert pendant que Claude parle : utilisez un casque.)\033[0m\n", flush=True)
    try:
        while not arret.is_set():
            try:
                await converser(combine, port, r.couper_micro_quand_claude_parle, arret)
            except Exception:  # noqa: BLE001
                log.exception("La conversation s'est interrompue ; elle reprend.")
            await asyncio.sleep(1)
    finally:
        await combine.arreter()
        await session.arreter()
        serveur.should_exit = True
    return 0


def main() -> int:
    p = argparse.ArgumentParser(prog="parler-claude", description="Parler à Claude Code à la voix.")
    groupe = p.add_mutually_exclusive_group()
    groupe.add_argument("--lecture", dest="autorisation", action="store_const", const="lecture",
                        help="lecture seule : il lit et explique, sans rien modifier")
    groupe.add_argument("--modifications", dest="autorisation", action="store_const", const="modifications",
                        help="il peut modifier les fichiers du projet (pas de commandes)")
    groupe.add_argument("--tout", dest="autorisation", action="store_const", const="tout",
                        help="il fait tout sans demander, commandes comprises")
    p.add_argument("--reprendre", action="store_true", help="reprend la dernière conversation de ce dossier")
    p.add_argument("--modele", default="", help="modèle de Claude (sonnet, haiku, opus…)")
    p.add_argument("--dossier", default="", help="dossier du projet (par défaut : le dossier actuel)")
    p.add_argument("--lister-audio", action="store_true", help="affiche les micros et écouteurs du PC")
    p.add_argument("--detail", action="store_true", help="affiche plus d'informations techniques")
    p.add_argument("--simulation", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    configurer_journal(args.detail)
    if args.lister_audio:
        from .audio import lister_peripheriques

        print(lister_peripheriques())
        return 0
    try:
        return asyncio.run(principal(args))
    except KeyboardInterrupt:
        print("\nAu revoir !")
        return 0


if __name__ == "__main__":
    sys.exit(main())
