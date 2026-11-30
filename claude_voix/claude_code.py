"""Claude Code en coulisses : un seul processus `claude`, qui garde la conversation.

On lance `claude -p --input-format stream-json --output-format stream-json` une fois
pour toutes : chaque phrase que vous dites lui est envoyée comme un nouveau message,
et sa réponse revient mot à mot. Garder le même processus évite de payer le
démarrage de Claude Code (plusieurs secondes) à chaque tour de parole.

Votre phrase passe par l'entrée standard du processus, jamais par la ligne de
commande : aucun risque qu'un mot prononcé soit interprété comme une commande.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import itertools
import json
import logging
import os
import pathlib
import shutil
import subprocess
import sys
from typing import AsyncIterator

log = logging.getLogger("claude_voix.claude")

# Ce que Claude Code a le droit de faire sans demander. À la voix, personne ne peut
# cliquer sur « Autoriser » : ce qui n'est pas permis ici est refusé automatiquement,
# et Claude vous le dit.
AUTORISATIONS = ("lecture", "modifications", "tout")

COMMANDES_LECTURE = [
    "Bash(git status:*)",
    "Bash(git diff:*)",
    "Bash(git log:*)",
    "Bash(git show:*)",
    "Bash(git branch:*)",
]

OUTILS_MODIFICATION = ["Edit", "Write", "NotebookEdit", "MultiEdit"]


class ErreurClaude(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Trouver et lancer `claude`
# ---------------------------------------------------------------------------


def trouver_claude(chemin: str = "") -> list[str]:
    """Commande à lancer pour Claude Code (liste d'arguments)."""
    if chemin:
        p = pathlib.Path(chemin).expanduser()
        if not p.exists():
            raise ErreurClaude(f"Claude Code introuvable à l'emplacement indiqué : {p}")
        trouve = str(p)
    else:
        trouve = shutil.which("claude")
        if trouve is None and sys.platform == "win32":
            for candidat in (
                pathlib.Path.home() / ".local" / "bin" / "claude.exe",
                pathlib.Path(os.environ.get("APPDATA", "")) / "npm" / "claude.cmd",
            ):
                if candidat.exists():
                    trouve = str(candidat)
                    break
        if trouve is None:
            raise ErreurClaude(
                "Claude Code est introuvable. Vérifiez qu'il est installé : dans PowerShell, la "
                "commande « claude --version » doit afficher un numéro de version."
            )
    # Installé avec npm, `claude` est un petit script .cmd. On lance directement le
    # programme JavaScript qu'il appelle : les consignes passent alors sans être
    # déformées par l'interpréteur de commandes de Windows.
    if trouve.lower().endswith((".cmd", ".bat")):
        cli = pathlib.Path(trouve).parent / "node_modules" / "@anthropic-ai" / "claude-code" / "cli.js"
        node = shutil.which("node")
        if cli.exists() and node:
            return [node, str(cli)]
    return [trouve]


def options_disponibles(commande: list[str]) -> str:
    """Le texte de `claude --help` (pour n'utiliser que les options de votre version)."""
    try:
        sortie = subprocess.run(
            [*commande, "--help"], capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=30,
            **({"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}),
        )
        return sortie.stdout + sortie.stderr
    except Exception:  # noqa: BLE001
        return ""


def arguments(
    autorisation: str,
    aide: str,
    consignes: str,
    modele: str = "",
    commandes_autorisees: list[str] | None = None,
    reprendre: str | bool = False,
) -> list[str]:
    """Les options de `claude` selon le niveau d'autorisation choisi."""
    if autorisation not in AUTORISATIONS:
        raise ErreurClaude(f"Autorisation inconnue : {autorisation} (choix : {', '.join(AUTORISATIONS)})")
    args = [
        "-p",
        "--input-format", "stream-json",
        "--output-format", "stream-json",
        "--verbose",
        "--include-partial-messages",
    ]
    permis = list(COMMANDES_LECTURE) + list(commandes_autorisees or [])
    if autorisation == "lecture":
        args += ["--permission-mode", "dontAsk" if "dontAsk" in aide else "default"]
        args += ["--disallowedTools", *OUTILS_MODIFICATION]
    elif autorisation == "modifications":
        args += ["--permission-mode", "acceptEdits"]
    else:
        args += ["--dangerously-skip-permissions"]
    if autorisation != "tout" and "--permission-prompts" in aide:
        args += ["--permission-prompts", "none"]  # personne ne peut cliquer : refus automatique
    if autorisation != "tout":
        args += ["--allowedTools", *permis]
    if modele:
        args += ["--model", modele]
    if consignes:
        args += ["--append-system-prompt", consignes]
    if reprendre is True:
        args += ["--continue"]
    elif reprendre:
        args += ["--resume", str(reprendre)]
    return args


# ---------------------------------------------------------------------------
# Ce qui revient de Claude Code pendant un tour
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Morceau:
    """Un élément de la réponse : du texte, un outil utilisé, ou la fin du tour."""

    genre: str  # "texte", "outil", "refus" (outil non autorisé), "fin"
    texte: str = ""
    outil: str = ""
    entree: dict = dataclasses.field(default_factory=dict)
    erreur: str = ""
    interrompu: bool = False


class Tour:
    def __init__(self, numero: int):
        self.numero = numero
        self.file: asyncio.Queue[Morceau] = asyncio.Queue()
        self.termine = asyncio.Event()  # le `result` de Claude Code est arrivé
        self.fini_de_parler = False  # la réponse finale est complète (end_turn)
        self.interrompu = False

    def mettre(self, m: Morceau) -> None:
        self.file.put_nowait(m)


class SessionClaude:
    """Le processus Claude Code et la file des tours de parole."""

    def __init__(self, commande: list[str], args: list[str], dossier: pathlib.Path, journal: pathlib.Path | None = None):
        self.commande = commande
        self.args = args
        self.dossier = dossier
        self.journal = journal
        self.processus: asyncio.subprocess.Process | None = None
        self.session_id: str | None = None
        self.tours: collections.deque[Tour] = collections.deque()
        self.compteur = itertools.count(1)
        self.ids_requetes = itertools.count(1)
        self.lecteur: asyncio.Task | None = None
        self.verrou = asyncio.Lock()
        self.relances = 0
        self.noms_outils: dict[str, str] = {}  # identifiant d'un appel d'outil -> nom

    # -- démarrage / arrêt ----------------------------------------------------

    async def demarrer(self) -> None:
        args = list(self.args)
        if self.session_id:  # redémarrage : on reprend la même conversation
            args = [a for a in args if a != "--continue"]
            if "--resume" in args:
                i = args.index("--resume")
                del args[i : i + 2]
            args += ["--resume", self.session_id]
        options = {}
        if sys.platform == "win32":
            options["creationflags"] = subprocess.CREATE_NO_WINDOW
        erreurs = open(self.journal, "ab") if self.journal else subprocess.DEVNULL  # noqa: SIM115
        self.processus = await asyncio.create_subprocess_exec(
            *self.commande, *args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=erreurs,
            cwd=str(self.dossier),
            limit=64 * 1024 * 1024,  # une ligne peut contenir un gros fichier lu par Claude
            **options,
        )
        self.lecteur = asyncio.create_task(self._lire())

    async def arreter(self) -> None:
        p = self.processus
        if p is None:
            return
        with contextlib.suppress(Exception):
            p.stdin.close()
        try:
            await asyncio.wait_for(p.wait(), 5)
        except (asyncio.TimeoutError, ProcessLookupError):
            with contextlib.suppress(ProcessLookupError):
                p.kill()
        if self.lecteur:
            self.lecteur.cancel()

    async def _ecrire(self, objet: dict) -> None:
        if self.processus is None or self.processus.returncode is not None:
            raise ErreurClaude("Claude Code s'est arrêté.")
        self.processus.stdin.write((json.dumps(objet, ensure_ascii=False) + "\n").encode("utf-8"))
        await self.processus.stdin.drain()

    # -- lecture de la sortie ---------------------------------------------------

    async def _lire(self) -> None:
        p = self.processus
        assert p is not None
        while True:
            try:
                ligne = await p.stdout.readline()
            except (ValueError, asyncio.LimitOverrunError):
                continue  # ligne démesurée : on l'ignore
            if not ligne:
                break
            try:
                d = json.loads(ligne)
            except json.JSONDecodeError:
                continue
            self._traiter(d)
        # Le processus s'est arrêté : les tours en attente se terminent sur une erreur.
        code = await p.wait()
        while self.tours:
            tour = self.tours.popleft()
            if not tour.termine.is_set():
                tour.mettre(Morceau("fin", erreur=f"Claude Code s'est arrêté (code {code})."))
                tour.termine.set()

    def _traiter(self, d: dict) -> None:
        if d.get("session_id"):
            self.session_id = d["session_id"]
        tour = self.tours[0] if self.tours else None
        genre = d.get("type")
        if tour is None:
            return
        if genre == "stream_event":
            ev = d.get("event") or {}
            if ev.get("type") == "content_block_delta":
                delta = ev.get("delta") or {}
                if delta.get("type") == "text_delta" and delta.get("text") and not tour.fini_de_parler:
                    tour.mettre(Morceau("texte", texte=delta["text"]))
            elif ev.get("type") == "message_delta":
                if (ev.get("delta") or {}).get("stop_reason") == "end_turn" and not tour.fini_de_parler:
                    # La réponse est complète : inutile d'attendre le bilan de fin de tour.
                    tour.fini_de_parler = True
                    tour.mettre(Morceau("fin"))
        elif genre == "assistant":
            for bloc in (d.get("message") or {}).get("content") or []:
                if bloc.get("type") == "tool_use" and not tour.fini_de_parler:
                    self.noms_outils[bloc.get("id", "")] = bloc.get("name", "")
                    tour.mettre(Morceau("outil", outil=bloc.get("name", ""), entree=bloc.get("input") or {}))
        elif genre == "user":
            # Résultat d'un outil : on repère les refus (action non autorisée).
            for bloc in (d.get("message") or {}).get("content") or []:
                if not isinstance(bloc, dict) or bloc.get("type") != "tool_result" or not bloc.get("is_error"):
                    continue
                contenu = bloc.get("content")
                if isinstance(contenu, list):
                    contenu = " ".join(c.get("text", "") for c in contenu if isinstance(c, dict))
                if "permission" in str(contenu).lower() and not tour.fini_de_parler:
                    nom = self.noms_outils.get(bloc.get("tool_use_id", ""), "")
                    tour.mettre(Morceau("refus", outil=nom))
        elif genre == "result":
            self.tours.popleft()
            if not tour.fini_de_parler:
                erreur = ""
                if d.get("is_error") or str(d.get("subtype", "")).startswith("error"):
                    erreur = str(d.get("result") or d.get("subtype") or "erreur inconnue")
                tour.fini_de_parler = True
                tour.mettre(Morceau("fin", erreur=erreur, interrompu=tour.interrompu))
            tour.termine.set()

    # -- un tour de parole -----------------------------------------------------

    async def demander(self, texte: str) -> AsyncIterator[Morceau]:
        """Envoie votre phrase et renvoie la réponse morceau par morceau."""
        async with self.verrou:
            if self.processus is None or self.processus.returncode is not None:
                if self.relances >= 3:
                    raise ErreurClaude("Claude Code s'arrête sans cesse : voir le journal.")
                self.relances += 1
                await self.demarrer()
            tour = Tour(next(self.compteur))
            self.tours.append(tour)
            await self._ecrire({"type": "user", "message": {"role": "user", "content": texte}})
        while True:
            m = await tour.file.get()
            yield m
            if m.genre == "fin":
                self.relances = 0
                return

    async def interrompre(self, attendre_s: float = 8.0) -> None:
        """Arrête net le travail en cours (vous avez repris la parole)."""
        en_cours = [t for t in self.tours if not t.termine.is_set()]
        if not en_cours:
            return
        for t in en_cours:
            t.interrompu = True
        try:
            await self._ecrire(
                {"type": "control_request", "request_id": f"stop-{next(self.ids_requetes)}",
                 "request": {"subtype": "interrupt"}}
            )
            await asyncio.wait_for(en_cours[-1].termine.wait(), attendre_s)
        except (asyncio.TimeoutError, ErreurClaude, ConnectionError, BrokenPipeError):
            # Claude Code ne répond plus : on le relance sur la même conversation.
            log.warning("Claude Code ne s'arrête pas : redémarrage sur la même conversation.")
            if self.processus and self.processus.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    self.processus.kill()
                await self.processus.wait()
            if self.lecteur:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await asyncio.wait_for(self.lecteur, 5)
            await self.demarrer()
