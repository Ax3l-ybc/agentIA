"""Ce qui est lu à voix haute : la réponse de Claude, sans le code ni la mise en forme.

Claude Code écrit pour un écran (Markdown, blocs de code, chemins de fichiers…).
Tout reste affiché dans le terminal, mais la voix ne lit que le texte « parlé » :
- les blocs de code et les tableaux sont sautés ;
- les liens deviennent « un lien », les chemins de fichiers juste le nom du fichier ;
- les puces, titres, astérisques et accents graves disparaissent.
Le texte arrive mot à mot : le filtre garde seulement le dernier mot incomplet
(et le début d'une ligne qui pourrait ouvrir un bloc de code), pour ne pas retarder la voix.
"""

from __future__ import annotations

import pathlib
import re

_PUCE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
_TITRE = re.compile(r"^\s*#{1,6}\s*")
_CITATION = re.compile(r"^\s*>\s?")
_URL = re.compile(r"^<?(?:https?://|www\.)\S+$", re.I)
_LIEN_MD = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_FIN_PONCTUEE = re.compile(r"[.!?…:;,]\s*$")


def _mot_pour_voix(mot: str) -> str:
    nu = mot.strip("`*_()[]<>\"'«»,;:!?")
    if not nu:
        return mot.replace("`", "").replace("*", "")
    if _URL.match(nu):
        return "un lien" + (mot[-1] if mot[-1] in ",.;:!?" else "")
    # Chemin de fichier (src/app/main.py, C:\Users\…\notes.txt) : seulement le nom.
    if ("/" in nu or "\\" in nu) and len(nu) > 3 and not nu.startswith("//"):
        nom = pathlib.PurePath(nu.replace("\\", "/")).name or nu
        fin = mot[-1] if mot[-1] in ",.;:!?" and not nu.endswith(mot[-1]) else ""
        return nom + fin
    return re.sub(r"[*_`~]", "", mot)


class FiltreVoix:
    def __init__(self) -> None:
        self.dans_code = False
        self.ligne = ""  # la ligne en cours (pas encore terminée)
        self.emis = 0  # caractères de la ligne en cours déjà rendus
        self.debut_ligne_decide = False  # la ligne en cours n'ouvre ni code ni tableau
        self.a_parle = False

    def _decider_debut(self) -> bool:
        """La ligne en cours peut-elle être lue ? (None tant qu'on ne sait pas)"""
        debut = self.ligne.lstrip()
        if not debut:
            return False
        if debut.startswith(("```", "~~~", "|")):
            return False
        if "`".startswith(debut[:1]) and len(debut) < 3:
            return False  # peut-être le début de ``` : on attend
        self.debut_ligne_decide = True
        return True

    def _rendre(self, texte: str, debut_de_ligne: bool) -> str:
        if debut_de_ligne:
            texte = _PUCE.sub("", texte)
            texte = _TITRE.sub("", texte)
            texte = _CITATION.sub("", texte)
        texte = _LIEN_MD.sub(r"\1", texte)
        morceaux = re.split(r"(\s+)", texte)
        return "".join(m if m.isspace() or not m else _mot_pour_voix(m) for m in morceaux)

    def pousser(self, texte: str) -> str:
        sortie = []
        for car in texte:
            if car == "\n":
                sortie.append(self._fin_de_ligne())
                continue
            self.ligne += car
        # Milieu de ligne : on rend tout jusqu'au dernier espace (mots complets).
        if not self.dans_code and (self.debut_ligne_decide or self._decider_debut()):
            coupe = max(self.ligne.rfind(" "), self.ligne.rfind("\t"))
            if coupe + 1 > self.emis:
                morceau = self.ligne[self.emis : coupe + 1]
                sortie.append(self._rendre(morceau, self.emis == 0))
                self.emis = coupe + 1
        return self._noter("".join(sortie))

    def _fin_de_ligne(self) -> str:
        ligne, emis = self.ligne, self.emis
        self.ligne, self.emis, self.debut_ligne_decide = "", 0, False
        nue = ligne.strip()
        if nue.startswith(("```", "~~~")):
            self.dans_code = not self.dans_code
            return ""
        if self.dans_code or nue.startswith("|") or not nue:
            return ""
        reste = self._rendre(ligne[emis:], emis == 0)
        # Une ligne sans ponctuation finale (puce, titre) : on marque une pause.
        fin = " " if _FIN_PONCTUEE.search(ligne) else ". "
        return reste.rstrip() + fin

    def vider(self) -> str:
        """Fin de la réponse : rend ce qui reste."""
        if self.dans_code:
            self.ligne, self.emis = "", 0
            return ""
        if not self.ligne:
            return ""
        return self._noter(self._fin_de_ligne())

    def _noter(self, texte: str) -> str:
        if re.search(r"\w", texte):
            self.a_parle = True
        return texte


# ---------------------------------------------------------------------------
# Ce que dit la voix pendant que Claude travaille
# ---------------------------------------------------------------------------


def _nom_fichier(entree: dict) -> str:
    for cle in ("file_path", "notebook_path", "path"):
        if entree.get(cle):
            return pathlib.PurePath(str(entree[cle]).replace("\\", "/")).name
    return ""


def annonce_outil(outil: str, entree: dict) -> str:
    """Une courte phrase qui dit ce que fait Claude (« Je lis le fichier README. »)."""
    nom = _nom_fichier(entree)
    if outil == "Read":
        return f"Je lis {nom}." if nom else "Je lis un fichier."
    if outil in ("Edit", "MultiEdit", "NotebookEdit"):
        return f"Je modifie {nom}." if nom else "Je modifie un fichier."
    if outil == "Write":
        return f"J'écris {nom}." if nom else "J'écris un fichier."
    if outil in ("Grep", "Glob", "LS"):
        return "Je cherche dans le projet."
    if outil in ("Bash", "PowerShell"):
        return "Je lance une commande."
    if outil in ("WebFetch", "WebSearch"):
        return "Je cherche sur internet."
    if outil in ("Task", "Agent"):
        return "Je confie une partie du travail à un assistant."
    if outil in ("TodoWrite", "TaskCreate", "TaskUpdate"):
        return ""  # sa liste de tâches : rien à dire
    return "Je travaille."
