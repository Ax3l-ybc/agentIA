"""Tests de « Parler à Claude Code », sans compte Claude ni micro (faux Claude Code, faux son)."""

from __future__ import annotations

import asyncio
import json
import pathlib
import sys
import time

import numpy as np
import pytest

from claude_voix import claude_code
from claude_voix.filtre_voix import FiltreVoix, annonce_outil
from claude_voix.pont import Pont

ICI = pathlib.Path(__file__).resolve().parent
FAUX = [sys.executable, str(ICI / "faux_claude.py")]


class AffichageMuet:
    def __init__(self):
        self.lignes = []

    def vous(self, t): self.lignes.append(("vous", t))
    def debut_claude(self): pass
    def texte_claude(self, t): self.lignes.append(("claude", t))
    def outil(self, o, e): self.lignes.append(("outil", o))
    def refus(self, o): self.lignes.append(("refus", o))
    def fin_claude(self, erreur="", interrompu=False): self.lignes.append(("fin", erreur, interrompu))


def texte_des_morceaux(morceaux: list[str]) -> str:
    texte = ""
    for m in morceaux:
        if m.startswith("data: {"):
            d = json.loads(m[6:])
            texte += d["choices"][0]["delta"].get("content", "")
    return texte


# ---------------------------------------------------------------------------
# Ce qui est lu à voix haute
# ---------------------------------------------------------------------------


def lire_par_morceaux(texte: str, taille: int = 3) -> str:
    f = FiltreVoix()
    sortie = [f.pousser(texte[i : i + taille]) for i in range(0, len(texte), taille)]
    return "".join(sortie) + f.vider()


def test_filtre_saute_code_tableaux_et_markdown():
    texte = (
        "J'ai regardé `src/app/config.py` : le bug vient de **la fonction** `charger()`.\n\n"
        "```python\ndef charger():\n    return 42\n```\n\n"
        "| A | B |\n|---|---|\n| 1 | 2 |\n\n"
        "- Première chose\n- Voir https://exemple.fr/page.\n## Conclusion\n"
        "C'est corrigé dans C:\\Users\\Jean\\projet\\main.py, tu peux tester."
    )
    for taille in (1, 3, 7, 1000):
        dit = lire_par_morceaux(texte, taille)
        assert "return 42" not in dit and "def" not in dit
        assert "|" not in dit and "*" not in dit and "`" not in dit and "#" not in dit
        assert "config.py" in dit and "src/app" not in dit
        assert "un lien" in dit and "https" not in dit
        assert "main.py" in dit and "Users" not in dit
        assert "Première chose." in dit and "Conclusion." in dit


def test_filtre_rend_les_mots_sans_attendre_la_fin_de_ligne():
    f = FiltreVoix()
    assert f.pousser("Bonjour, je ") == "Bonjour, je "
    assert f.pousser("regarde") == ""  # mot pas encore fini
    assert f.pousser(" ça.") == "regarde "
    assert f.vider() == "ça. "


def test_annonces_des_outils():
    assert annonce_outil("Read", {"file_path": "C:\\projet\\README.md"}) == "Je lis README.md."
    assert annonce_outil("Edit", {"file_path": "/a/b/main.py"}) == "Je modifie main.py."
    assert annonce_outil("Bash", {"command": "rm -rf /"}) == "Je lance une commande."
    assert annonce_outil("TodoWrite", {}) == ""


# ---------------------------------------------------------------------------
# Les autorisations de Claude Code
# ---------------------------------------------------------------------------

AIDE = "--permission-mode (choices: acceptEdits, dontAsk) --permission-prompts <target>"


def test_autorisation_lecture():
    a = claude_code.arguments("lecture", AIDE, "consignes", commandes_autorisees=["Bash(npm test:*)"])
    assert a[a.index("--permission-mode") + 1] == "dontAsk"
    assert "Edit" in a and "Write" in a  # interdits
    assert "--dangerously-skip-permissions" not in a
    assert a[a.index("--permission-prompts") + 1] == "none"
    assert "Bash(npm test:*)" in a and "Bash(git status:*)" in a
    assert a[a.index("--append-system-prompt") + 1] == "consignes"


def test_autorisation_modifications_et_tout():
    a = claude_code.arguments("modifications", AIDE, "")
    assert a[a.index("--permission-mode") + 1] == "acceptEdits"
    assert "--disallowedTools" not in a
    t = claude_code.arguments("tout", AIDE, "", modele="sonnet", reprendre=True)
    assert "--dangerously-skip-permissions" in t and "--permission-prompts" not in t
    assert t[t.index("--model") + 1] == "sonnet" and "--continue" in t


def test_ancienne_version_de_claude_code():
    a = claude_code.arguments("lecture", "--permission-mode (choices: acceptEdits, plan)", "")
    assert a[a.index("--permission-mode") + 1] == "default"
    assert "--permission-prompts" not in a


def test_autorisation_inconnue():
    with pytest.raises(claude_code.ErreurClaude):
        claude_code.arguments("n'importe", AIDE, "")


# ---------------------------------------------------------------------------
# Le pont avec un faux Claude Code
# ---------------------------------------------------------------------------


async def nouvelle_session(tmp_path, monkeypatch):
    journal = tmp_path / "recus.txt"
    monkeypatch.setenv("FAUX_CLAUDE_JOURNAL", str(journal))
    session = claude_code.SessionClaude(FAUX, ["-p"], tmp_path)
    await session.demarrer()
    return session, journal


def test_un_tour_de_parole(tmp_path, monkeypatch):
    async def essai():
        session, journal = await nouvelle_session(tmp_path, monkeypatch)
        affichage = AffichageMuet()
        pont = Pont(session, affichage=affichage)
        morceaux = [m async for m in pont._repondre("Bonjour Claude")]
        await session.arreter()
        return morceaux, journal.read_text(encoding="utf-8"), affichage, session

    morceaux, recus, affichage, session = asyncio.run(essai())
    assert texte_des_morceaux(morceaux).strip() == "Tu as dit : Bonjour Claude."
    assert morceaux[-1] == "data: [DONE]\n\n"
    assert recus == "Bonjour Claude\n"
    assert ("vous", "Bonjour Claude") in affichage.lignes
    assert session.session_id == "faux-0000"


def test_outil_annonce_a_voix_haute(tmp_path, monkeypatch):
    async def essai():
        session, _ = await nouvelle_session(tmp_path, monkeypatch)
        pont = Pont(session, affichage=AffichageMuet())
        morceaux = [m async for m in pont._repondre("utilise un outil")]
        await session.arreter()
        return texte_des_morceaux(morceaux)

    dit = asyncio.run(essai())
    assert dit.strip().startswith("Je lis README.md.")
    assert "Tu as dit : utilise un outil." in dit


def test_commande_refusee_affichee(tmp_path, monkeypatch):
    async def essai():
        session, _ = await nouvelle_session(tmp_path, monkeypatch)
        affichage = AffichageMuet()
        pont = Pont(session, affichage=affichage)
        morceaux = [m async for m in pont._repondre("lance une commande")]
        await session.arreter()
        return texte_des_morceaux(morceaux), affichage.lignes

    dit, lignes = asyncio.run(essai())
    assert ("refus", "Bash") in lignes
    assert "Je lance une commande." in dit and "Tu as dit : lance une commande." in dit


def test_interruption_puis_phrase_completee(tmp_path, monkeypatch):
    async def essai():
        session, journal = await nouvelle_session(tmp_path, monkeypatch)
        affichage = AffichageMuet()
        pont = Pont(session, affichage=affichage)
        flux = pont._repondre("Explique en long le projet")
        recu = [await flux.__anext__() for _ in range(2)]
        t0 = time.monotonic()
        await flux.aclose()  # Gradbot ferme la connexion : vous avez repris la parole
        # Gradbot renvoie la phrase complétée.
        suite = [m async for m in pont._repondre("Explique en long le projet, et surtout le pont")]
        duree = time.monotonic() - t0
        await session.arreter()
        return recu, suite, journal.read_text(encoding="utf-8").splitlines(), affichage, duree

    recu, suite, recus, affichage, duree = asyncio.run(essai())
    assert "réfléchis" in texte_des_morceaux(recu)
    assert duree < 20  # le long discours a bien été arrêté
    assert recus[0] == "Explique en long le projet"
    assert recus[1].startswith("(Je complète ce que je disais")
    assert recus[1].endswith("Explique en long le projet, et surtout le pont")
    assert any(l[0] == "fin" and l[2] for l in affichage.lignes)  # « (interrompu) » affiché


def test_salutation_au_demarrage(tmp_path, monkeypatch):
    class Requete:
        def __init__(self, corps):
            self.corps = corps

        async def json(self):
            return self.corps

    async def essai():
        session, journal = await nouvelle_session(tmp_path, monkeypatch)
        pont = Pont(session, salutation="Je t'écoute.", affichage=AffichageMuet())
        textes = []
        for messages in (
            [{"role": "system", "content": "x"}, {"role": "user", "content": "[start]"}],
            [{"role": "system", "content": "x"}],
        ):
            reponse = await pont.completion(Requete({"stream": True, "messages": messages}))
            textes.append(texte_des_morceaux([m async for m in reponse.body_iterator]))
        await session.arreter()
        return textes, journal.exists()

    textes, claude_derange = asyncio.run(essai())
    assert textes == ["Je t'écoute.", "Je t'écoute."]
    assert not claude_derange  # Claude Code n'a rien reçu


def test_claude_introuvable(tmp_path):
    with pytest.raises(claude_code.ErreurClaude):
        claude_code.trouver_claude(str(tmp_path / "pas-de-claude.exe"))


# ---------------------------------------------------------------------------
# De bout en bout : Gradbot + écoute et voix simulées + faux Claude Code
# ---------------------------------------------------------------------------


def test_conversation_complete_avec_gradbot(tmp_path, monkeypatch):
    gradbot = pytest.importorskip("gradbot")  # noqa: F841
    import fastapi

    from claude_voix import audio, moteurs, serveur_voix
    from claude_voix.__main__ import demarrer_serveur, premier_port_libre
    from claude_voix.seance import converser

    async def essai():
        session, journal = await nouvelle_session(tmp_path, monkeypatch)
        serveur_voix.MOTEURS["ecoute"] = moteurs.MoteurEcouteSimulation("Bonjour Claude, lis le README.")
        serveur_voix.MOTEURS["voix"] = moteurs.MoteurVoixSimulation()
        affichage = AffichageMuet()
        pont = Pont(session, salutation="Je t'écoute.", affichage=affichage)
        app = fastapi.FastAPI()
        app.include_router(serveur_voix.routeur)
        app.include_router(pont.routeur)
        port = premier_port_libre(8790)
        serveur, _ = await demarrer_serveur(app, port)
        voix = (0.3 * np.sin(np.arange(24000 * 2) / 5)).astype(np.float32)
        combine = audio.CombineSimule([(2.0, voix)])
        await combine.demarrer()
        arret = asyncio.Event()
        tache = asyncio.create_task(converser(combine, port, True, arret))
        fin = time.monotonic() + 30
        while time.monotonic() < fin and not journal.exists():
            await asyncio.sleep(0.2)
        await asyncio.sleep(3)
        arret.set()
        await asyncio.wait_for(tache, 10)
        await combine.arreter()
        await session.arreter()
        serveur.should_exit = True
        return journal, combine.audio_joue(), affichage

    journal, joue, affichage = asyncio.run(essai())
    assert journal.read_text(encoding="utf-8").strip() == "Bonjour Claude, lis le README."
    assert float(np.abs(joue).max()) > 0.05  # la voix a parlé (salutation et réponse)
    assert ("claude", "dit : ") in affichage.lignes or any(
        l[0] == "claude" and "README" in l[1] for l in affichage.lignes
    )
