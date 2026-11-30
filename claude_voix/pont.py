"""Le pont : Gradbot croit parler à un modèle de langage, c'est Claude Code qui répond.

Gradbot envoie l'historique de la conversation à une adresse « compatible OpenAI »
(`/v1/chat/completions`, réponse en flux). On ne garde que votre dernière phrase :
Claude Code a déjà tout le reste en mémoire. Sa réponse est renvoyée mot à mot à
Gradbot, filtrée pour la voix, pendant que le terminal affiche tout, code compris.

Si vous coupez la parole, Gradbot ferme la connexion et renvoie votre phrase
complétée : on arrête alors Claude Code (il garde ce qu'il avait fait) et on lui
transmet la phrase complète.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time

import fastapi
from fastapi.responses import StreamingResponse

from .claude_code import ErreurClaude, SessionClaude
from .filtre_voix import FiltreVoix, annonce_outil

log = logging.getLogger("claude_voix.pont")

# Après ce délai sans rien dire, la voix annonce ce que fait Claude (« Je lis… »).
SILENCE_AVANT_ANNONCE_S = 2.0
ANNONCES_MAX_PAR_TOUR = 4


class Affichage:
    """Ce qui s'écrit dans le terminal (remplacé dans les tests)."""

    def vous(self, texte: str) -> None:
        print(f"\n\033[1;36mVous :\033[0m {texte}", flush=True)

    def debut_claude(self) -> None:
        print("\033[1;33mClaude :\033[0m ", end="", flush=True)

    def texte_claude(self, texte: str) -> None:
        print(texte, end="", flush=True)

    def outil(self, outil: str, entree: dict) -> None:
        detail = ""
        for cle in ("file_path", "command", "pattern", "url", "query", "description", "path"):
            if entree.get(cle):
                detail = str(entree[cle]).replace("\n", " ")[:100]
                break
        print(f"\n   \033[2m[{outil}] {detail}\033[0m", flush=True)

    def refus(self, outil: str) -> None:
        print(f"   \033[2m[{outil or 'outil'} refusé : pas autorisé avec ces réglages]\033[0m", flush=True)

    def fin_claude(self, erreur: str = "", interrompu: bool = False) -> None:
        if interrompu:
            print("\n   \033[2m(interrompu)\033[0m", flush=True)
        elif erreur:
            print(f"\n   \033[31m(erreur : {erreur})\033[0m", flush=True)
        else:
            print(flush=True)


def _dernier_message_utilisateur(messages: list[dict]) -> str | None:
    if not messages or messages[-1].get("role") != "user":
        return None
    contenu = messages[-1].get("content")
    if isinstance(contenu, list):  # format en morceaux
        contenu = " ".join(m.get("text", "") for m in contenu if isinstance(m, dict))
    return str(contenu or "").strip() or None


# Messages techniques de Gradbot (« [start] » : début de la conversation).
_MARQUEUR = re.compile(r"^\[[a-z_ ]{2,30}\]$")


def _morceau_sse(texte: str | None = None, fin: bool = False) -> str:
    choix = {"index": 0, "delta": {}, "finish_reason": "stop" if fin else None}
    if texte is not None:
        choix["delta"] = {"role": "assistant", "content": texte}
    d = {"id": "claude-voix", "object": "chat.completion.chunk", "created": int(time.time()),
         "model": "claude-code", "choices": [choix]}
    return f"data: {json.dumps(d, ensure_ascii=False)}\n\n"


class Pont:
    def __init__(self, session: SessionClaude, salutation: str = "Je t'écoute.", affichage: Affichage | None = None):
        self.session = session
        self.salutation = salutation
        self.affichage = affichage or Affichage()
        self.derniere_phrase: str | None = None  # dernière phrase transmise à Claude
        self.derniere_interrompue = False
        self.routeur = fastapi.APIRouter()
        self.routeur.add_api_route("/v1/chat/completions", self.completion, methods=["POST"])
        self.routeur.add_api_route("/v1/models", self.modeles, methods=["GET"])

    async def modeles(self):
        return {"object": "list", "data": [{"id": "claude-code", "object": "model"}]}

    def texte_a_envoyer(self, phrase: str) -> str:
        """Votre phrase, ou la phrase complétée après une interruption."""
        avant = self.derniere_phrase
        if self.derniere_interrompue and avant and phrase.startswith(avant[: max(10, len(avant) // 2)]):
            return f"(Je complète ce que je disais, voici ma demande en entier :) {phrase}"
        return phrase

    async def completion(self, requete: fastapi.Request):
        corps = await requete.json()
        messages = corps.get("messages") or []
        phrase = _dernier_message_utilisateur(messages)
        if phrase is None or _MARQUEUR.match(phrase):
            # Début de la conversation (ou relance après un silence) : réponse locale,
            # sans déranger Claude Code.
            async def salut():
                if self.salutation and not any(m.get("role") == "assistant" for m in messages):
                    yield _morceau_sse(self.salutation)
                yield _morceau_sse(fin=True)
                yield "data: [DONE]\n\n"

            return StreamingResponse(salut(), media_type="text/event-stream")
        return StreamingResponse(self._repondre(phrase), media_type="text/event-stream")

    async def _repondre(self, phrase: str):
        # Un tour précédent tourne encore (vous avez coupé la parole) : on l'arrête.
        if self.session.tours:
            await self.session.interrompre()
        texte = self.texte_a_envoyer(phrase)
        self.derniere_phrase, self.derniere_interrompue = phrase, True
        self.affichage.vous(phrase)
        filtre = FiltreVoix()
        dernier_son = time.monotonic()
        annonces = 0
        derniere_annonce = ""
        debut_affiche = False
        try:
            async for m in self.session.demander(texte):
                if not debut_affiche:
                    self.affichage.debut_claude()
                    debut_affiche = True
                if m.genre == "texte":
                    self.affichage.texte_claude(m.texte)
                    a_dire = filtre.pousser(m.texte)
                    if a_dire:
                        dernier_son = time.monotonic()
                        yield _morceau_sse(a_dire)
                elif m.genre == "outil":
                    self.affichage.outil(m.outil, m.entree)
                    reste = filtre.vider()  # la phrase avant l'outil est finie
                    if reste:
                        yield _morceau_sse(reste)
                        dernier_son = time.monotonic()
                    annonce = annonce_outil(m.outil, m.entree)
                    # On annonce le premier outil si Claude n'a encore rien dit, puis les
                    # suivants seulement après un moment de silence.
                    rien_dit = not filtre.a_parle and annonces == 0
                    silence = time.monotonic() - dernier_son > SILENCE_AVANT_ANNONCE_S
                    if (annonce and annonce != derniere_annonce and annonces < ANNONCES_MAX_PAR_TOUR
                            and (rien_dit or silence)):
                        annonces += 1
                        derniere_annonce = annonce
                        dernier_son = time.monotonic()
                        yield _morceau_sse(" " + annonce + " ")
                elif m.genre == "refus":
                    self.affichage.refus(m.outil)
                elif m.genre == "fin":
                    self.affichage.fin_claude(m.erreur, m.interrompu)
                    reste = filtre.vider()
                    if reste:
                        yield _morceau_sse(reste)
                    if m.erreur and not m.interrompu:
                        yield _morceau_sse(" Désolé, Claude Code a rencontré une erreur. Le détail est à l'écran.")
                    elif not filtre.a_parle and not m.interrompu:
                        yield _morceau_sse("C'est fait.")
            self.derniere_interrompue = False
            yield _morceau_sse(fin=True)
            yield "data: [DONE]\n\n"
        except ErreurClaude as exc:
            self.affichage.fin_claude(str(exc))
            yield _morceau_sse("Désolé, je n'arrive pas à joindre Claude Code. Le détail est à l'écran.")
            yield _morceau_sse(fin=True)
            yield "data: [DONE]\n\n"
        finally:
            if self.derniere_interrompue:
                # Gradbot a fermé la connexion : vous avez repris la parole.
                self.affichage.fin_claude(interrompu=True)
                asyncio.get_running_loop().create_task(self.session.interrompre())
