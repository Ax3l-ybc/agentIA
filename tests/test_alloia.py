"""Tests d'AlloIA (version « omni ») sans Jetson : combiné simulé, faux Ollama."""

from __future__ import annotations

import asyncio
import base64
import datetime
import json
import pathlib
import re
import socket
import threading
import time

import fastapi
import numpy as np
import pytest
from fastapi.responses import StreamingResponse

from alloia import doc, ollama_audio
from alloia.appel import Appel, Conversation, attendre_decroche
from alloia.cerveau import CerveauLlamaCpp, CerveauOllama
from alloia.phrases import DecoupeurPhrases
from alloia.reglages import RACINE, Reglages, charger, fusionner
from alloia.voix import VoixSimulee


def port_libre() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def lancer_serveur(app, port):
    import uvicorn

    serveur = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    fil = threading.Thread(target=serveur.run, daemon=True)
    fil.start()
    for _ in range(100):
        if serveur.started:
            return serveur
        time.sleep(0.05)
    raise RuntimeError("serveur non démarré")


TRANSCRIPTIONS = [
    "J'ai fabriqué une lampe en contreplaqué de 3 mm à la découpe laser.",
    "Le plus dur a été de régler la puissance du laser. C'est tout, au revoir.",
]

DOC = """```markdown
---
date: 2026-11-12
type: documentation-projet
projet: Lampe en contreplaqué
---

# Lampe en contreplaqué

## Présentation
Une lampe.
```"""


def ton(secondes: float, taux: int = 24000) -> np.ndarray:
    t = np.arange(int(secondes * taux)) / taux
    return (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)


def detecteur_energie(bloc: np.ndarray) -> float:
    return 0.9 if float(np.abs(bloc).mean()) > 0.01 else 0.1


def faux_ollama(journal: list):
    """Imite Ollama : /api/chat (flux NDJSON, audio dans « images »), transcription, doc."""
    app = fastapi.FastAPI()
    transcriptions = list(TRANSCRIPTIONS)

    def ndjson(morceaux):
        for m in morceaux:
            yield json.dumps({"message": {"role": "assistant", **m}, "done": False}) + "\n"
        yield json.dumps({"message": {"role": "assistant", "content": ""}, "done": True}) + "\n"

    @app.post("/api/chat")
    async def chat(req: fastapi.Request):
        corps = await req.json()
        journal.append(corps)
        if not corps.get("stream"):  # rédaction de la documentation
            return {"message": {"role": "assistant", "content": DOC}, "done": True}
        dernier = corps["messages"][-1]
        historique = " ".join(str(m.get("content")) for m in corps["messages"])
        if "décrocher" in dernier["content"]:
            morceaux = [{"content": "Allô ! Ici AlloIA. "}, {"content": "Quel projet viens-tu de terminer ?"}]
        elif dernier.get("images") and "lampe" in historique:
            # Deuxième message vocal (au revoir) : remerciement puis outil « raccrocher ».
            morceaux = [{"content": "Merci beaucoup, à bientôt !"},
                        {"content": "", "tool_calls": [{"function": {"name": "raccrocher", "arguments": {}}}]}]
        else:
            morceaux = [{"content": "Génial ! Quel réglage de laser as-tu utilisé ?"}]
        return StreamingResponse(ndjson(morceaux), media_type="application/x-ndjson")

    @app.post("/v1/audio/transcriptions")
    async def transcrire(req: fastapi.Request):
        corps = (await req.body()).decode("latin-1")
        champ = lambda nom: re.search(rf'name="{nom}"\r\n\r\n([^\r]*)', corps).group(1)  # noqa: E731
        assert "RIFF" in corps  # le fichier WAV est bien joint
        journal.append({"transcription": champ("model"), "langue": champ("language")})
        return {"text": transcriptions.pop(0) if transcriptions else ""}

    return app


def faux_llamacpp(journal: list, lent_s: float = 0.0):
    """Imite llama-server : /v1/chat/completions (SSE, audio en input_audio), transcription.
    `lent_s` : la réponse à un message vocal met ce temps à commencer."""
    app = fastapi.FastAPI()
    transcriptions = list(TRANSCRIPTIONS)

    async def sse(deltas, attente=0.0):
        await asyncio.sleep(attente)
        for d in deltas:
            yield "data: " + json.dumps({"choices": [{"index": 0, "delta": d}]}) + "\n\n"
        yield "data: [DONE]\n\n"

    @app.post("/v1/chat/completions")
    async def chat(req: fastapi.Request):
        corps = await req.json()
        journal.append(corps)
        if not corps.get("stream"):
            premier = corps["messages"][0]["content"]
            if isinstance(premier, list) and "Transcris" in premier[0]["text"]:
                texte = transcriptions.pop(0) if transcriptions else ""
                journal.append({"transcription": "llama.cpp"})
                return {"choices": [{"message": {"role": "assistant", "content": texte}}]}
            return {"choices": [{"message": {"role": "assistant", "content": DOC}}]}
        if corps.get("max_tokens") == 1:  # lecture anticipée des consignes
            return StreamingResponse(sse([{"content": "Al"}]), media_type="text/event-stream")
        dernier = corps["messages"][-1]
        contenu = dernier["content"]
        audio = isinstance(contenu, list) and any(p.get("type") == "input_audio" for p in contenu)
        historique = " ".join(str(m.get("content")) for m in corps["messages"])
        if isinstance(contenu, str) and "décrocher" in contenu:
            deltas = [{"content": "Allô ! Ici AlloIA. "}, {"content": "Quel projet viens-tu de terminer ?"}]
        elif audio and "lampe" in historique:
            deltas = [{"content": "Merci beaucoup, à bientôt !"},
                      {"tool_calls": [{"index": 0, "function": {"name": "raccro", "arguments": ""}}]},
                      {"tool_calls": [{"index": 0, "function": {"name": "cher", "arguments": "{}"}}]}]
        else:
            deltas = [{"content": "Génial ! Quel réglage de laser as-tu utilisé ?"}]
        return StreamingResponse(sse(deltas, lent_s if audio else 0.0), media_type="text/event-stream")

    @app.post("/slots/{espace}")
    async def memoire(espace: int, action: str, req: fastapi.Request):
        journal.append({"memoire": action, "fichier": (await req.json())["filename"]})
        return {"id_slot": espace, "filename": "conversation.bin"}

    @app.get("/health")
    async def sante():
        return {"status": "ok"}

    return app


def test_reglages_et_fichier_perso(tmp_path):
    r = charger()
    assert r.cerveau_moteur == "llamacpp" and r.llamacpp_modele.name == "gemma-4-E2B-it-Q3_K_M.gguf"
    assert r.ollama_modele == "gemma4:e2b" and r.ollama_reflexion is False
    assert r.voix_moteur == "phonon"
    base = tmp_path / "alloia.yaml"
    base.write_text("ollama:\n  modele: 'gemma4:e2b'\naudio:\n  entree: ''\n", encoding="utf-8")
    perso = tmp_path / "alloia.perso.yaml"
    perso.write_text("jeton_huggingface: 'hf_x'\naudio:\n  entree: 'KT USB'\n", encoding="utf-8")
    r = charger(base, perso)
    assert r.jeton_hf == "hf_x" and r.audio_entree == "KT USB" and r.ollama_modele == "gemma4:e2b"
    assert fusionner({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3, "c": 2}}


def test_decoupeur_phrases():
    d = DecoupeurPhrases(detecteur_energie, pause_s=0.8)
    silence = np.zeros(1920, np.float32)
    voix = ton(0.08)
    sorties = []
    for trame in [silence] * 10 + [voix] * 25 + [silence] * 15:
        sorties += d.ajouter(trame)
    assert len(sorties) == 1 and 2.5 <= len(sorties[0]) / 16000 <= 3.4
    # Un bruit très bref n'est pas une phrase.
    d.reinitialiser()
    assert sum((d.ajouter(t) for t in [voix] * 2 + [silence] * 15), []) == []
    # Combiné reposé en pleine phrase : on récupère ce qui a été dit.
    d.reinitialiser()
    assert not any(d.ajouter(t) for t in [silence] * 5 + [voix] * 20)
    phrase = d.terminer()
    assert phrase is not None and 1.4 <= len(phrase) / 16000 <= 2.1 and not d.en_cours
    assert d.terminer() is None


def test_wav_et_message_vocal():
    wav = ollama_audio.wav_16k(np.zeros(1600, np.float32))
    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
    m = ollama_audio.message_vocal(wav, "consigne")
    assert base64.b64decode(m["images"][0]) == wav and m["content"] == "consigne"


def test_nom_et_ecriture_doc(tmp_path):
    contenu = doc.nettoyer(DOC)
    assert contenu.startswith("---") and "```" not in contenu
    nom = doc.nom_fichier(contenu, datetime.datetime(2026, 11, 12, 14, 5))
    assert nom == "2026-11-12_14h05_lampe-en-contreplaque.md"
    p1, p2 = doc.ecrire(tmp_path, nom, "a"), doc.ecrire(tmp_path, nom, "b")
    assert p1 != p2 and p1.read_text() == "a"


def test_appel_trop_court_sans_doc(tmp_path):
    conv = Conversation(debut=datetime.datetime.now())
    conv.ajouter("alloia", "Allô !")
    assert doc.rediger(conv, "http://x", "m", 100, "", tmp_path) is None


@pytest.mark.parametrize("moteur", ["llamacpp", "ollama"])
def test_appel_complet(tmp_path, moteur):
    from alloia import audio

    journal: list = []
    port = port_libre()
    faux = lancer_serveur((faux_llamacpp if moteur == "llamacpp" else faux_ollama)(journal), port)
    adresse = f"http://127.0.0.1:{port}"
    r = Reglages(dossier_docs=tmp_path / "docs", ollama_adresse=adresse, pause_s=0.8, fin_apres_silence_s=30)
    cerveau = (CerveauLlamaCpp(adresse) if moteur == "llamacpp"
               else CerveauOllama(adresse, "gemma4:e2b", 8192, 0.4, False))
    consignes = (RACINE / "alloia_conduite.md").read_text(encoding="utf-8")

    async def scenario():
        combine = audio.CombineSimule([(1.0, ton(1.0)), (("apres_agent", 0.0), ton(2.0)),
                                       (("apres_agent", 0.0), ton(2.0))])
        await combine.demarrer()
        clavier = asyncio.Event()
        try:
            cause = await asyncio.wait_for(attendre_decroche(combine, detecteur_energie, 0.6, clavier), 10)
            appel = Appel(r, consignes, VoixSimulee(), detecteur_energie, cerveau)
            conv = await asyncio.wait_for(appel.derouler(combine, clavier), 90)
        finally:
            await combine.arreter()
        return cause, conv, combine

    try:
        cause, conv, combine = asyncio.run(scenario())
        chemin = doc.rediger(conv, adresse, "gemma4:e2b", 8192, "MODELE", r.dossier_docs, False, cerveau)
    finally:
        faux.should_exit = True

    assert cause == "voix"
    assert conv.raison_fin == "l'agent a raccroché"
    texte = conv.transcription()
    assert texte.startswith("AlloIA : Allô ! Ici AlloIA.")
    assert "Maker : J'ai fabriqué une lampe en contreplaqué" in texte and "à bientôt" in texte
    assert float(np.abs(combine.audio_joue()).max()) > 0.05  # la voix est sortie

    flux = [c for c in journal if c.get("stream") and c.get("max_tokens") != 1]
    assert "téléphone de la documentation du FabLab" in flux[0]["messages"][0]["content"]
    assert flux[1]["tools"][0]["function"]["name"] == "raccrocher"
    vocal = flux[1]["messages"][-1]
    if moteur == "llamacpp":
        partie = next(p for p in vocal["content"] if p["type"] == "input_audio")
        assert base64.b64decode(partie["input_audio"]["data"])[:4] == b"RIFF"
        assert flux[1]["cache_prompt"] is True
        # Chaque retranscription est encadrée par la sauvegarde et la restauration de la
        # mémoire de la conversation (sinon llama.cpp relirait tout l'historique au tour suivant).
        i = journal.index({"transcription": "llama.cpp"})
        assert journal[i - 2]["memoire"] == "save" and journal[i + 1]["memoire"] == "restore"
    else:
        assert base64.b64decode(vocal["images"][0])[:4] == b"RIFF" and flux[1]["think"] is False
        assert {"transcription": "gemma4:e2b", "langue": "fr"} in journal
    # Au tour suivant, la phrase précédente est dans l'historique sous forme de texte.
    assert any("contreplaqué de 3 mm" in str(m.get("content")) for m in flux[2]["messages"][:-1])

    assert chemin is not None and chemin.name.endswith("_lampe-en-contreplaque.md")
    contenu = chemin.read_text(encoding="utf-8")
    assert contenu.startswith("---") and "Transcription de l'appel" in contenu


def test_serveur_llamacpp_passe_au_mode_econome_et_redemarre(tmp_path):
    import shutil
    import sys

    from alloia.cerveau import PROFILS_MEMOIRE, ServeurLlamaCpp

    faux = tmp_path / "llama-server"
    shutil.copy(RACINE / "tests" / "faux_llama_server.py", faux)
    faux.write_text(f"#!{sys.executable}\n" + faux.read_text().split("\n", 1)[1])
    faux.chmod(0o755)
    (tmp_path / "m.gguf").touch()
    (tmp_path / "p.gguf").touch()
    r = Reglages(dossier_docs=tmp_path, llamacpp_serveur=faux, llamacpp_modele=tmp_path / "m.gguf",
                 llamacpp_mmproj=tmp_path / "p.gguf", llamacpp_port=port_libre(), llamacpp_mode="auto")
    serveur = ServeurLlamaCpp(r, tmp_path / "journal.log")
    try:
        serveur.demarrer()
        # Le message vocal de vérification a fait tomber les deux premiers modes.
        assert serveur.profil == len(PROFILS_MEMOIRE) - 1 and serveur.vivant()
        assert "--no-mmproj-offload" in serveur.processus.args
        serveur.processus.kill()  # llama.cpp s'arrête pendant un appel…
        serveur.processus.wait()
        assert not serveur.vivant()
        serveur.reparer()  # … et AlloIA le redémarre
        assert serveur.vivant()
    finally:
        serveur.arreter()


def test_serveur_llamacpp_demarre_directement_en_tres_econome(tmp_path):
    import shutil
    import sys

    from alloia.cerveau import ServeurLlamaCpp

    faux = tmp_path / "llama-server"
    shutil.copy(RACINE / "tests" / "faux_llama_server.py", faux)
    faux.write_text(f"#!{sys.executable}\n" + faux.read_text().split("\n", 1)[1])
    faux.chmod(0o755)
    (tmp_path / "m.gguf").touch()
    (tmp_path / "p.gguf").touch()
    r = Reglages(dossier_docs=tmp_path, llamacpp_serveur=faux, llamacpp_modele=tmp_path / "m.gguf",
                 llamacpp_mmproj=tmp_path / "p.gguf", llamacpp_port=port_libre())
    assert r.llamacpp_mode == "tres_econome"  # réglage par défaut
    serveur = ServeurLlamaCpp(r, tmp_path / "journal.log")
    try:
        serveur.demarrer()
        # Un seul démarrage, directement avec le module audio hors de la puce graphique.
        assert "--no-mmproj-offload" in serveur.processus.args
        assert (tmp_path / "journal.log").read_text().count("out of memory") == 0
    finally:
        serveur.arreter()


def test_reglages_bouton(tmp_path):
    r = charger(perso=None)
    assert r.bouton_actif is True and r.bouton_broche == 29 and r.bouton_valeur_pose == 0
    assert r.bouton_tirage == "haut"  # pull-up : capteur entre la broche 29 et la masse
    perso = tmp_path / "perso.yaml"
    perso.write_text(
        "bouton:\n  actif: false\n  broche: 7\n  valeur_pose: 1\n  resistance_interne: 'aucune'\n",
        encoding="utf-8",
    )
    r = charger(perso=perso)
    assert r.bouton_actif is False and r.bouton_broche == 7 and r.bouton_valeur_pose == 1
    assert r.bouton_tirage == "aucun"


def test_reglage_resistance_interne():
    from alloia.reglages import ErreurReglages, _tirage

    assert _tirage(None) == _tirage("pull-up") == _tirage("Pull up") == "haut"
    assert _tirage("pull-down") == "bas" and _tirage("aucune") == "aucun"
    with pytest.raises(ErreurReglages):
        _tirage("pull-gauche")


def _module_pull_up():
    import importlib.machinery
    import importlib.util

    chemin = str(pathlib.Path(__file__).resolve().parent.parent / "jetson" / "alloia-pull-up")
    chargeur = importlib.machinery.SourceFileLoader("alloia_pull_up", chemin)
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader("alloia_pull_up", chargeur))
    chargeur.exec_module(module)
    return module


def _fausse_memoire(tmp_path, valeur: int, adresse: int = 0x2430068):
    mem = tmp_path / "mem"
    with open(mem, "wb") as f:
        f.truncate((adresse | 0xFFFF) + 1)  # fichier « creux » : rien n'est vraiment écrit
        f.seek(adresse)
        f.write(valeur.to_bytes(4, "little"))
    carte = tmp_path / "compatible"
    carte.write_bytes(b"nvidia,p3768-0000+p3767-0005-super\x00nvidia,p3767-0005\x00nvidia,tegra234\x00")
    return mem, carte


def _lire_memoire(mem, adresse: int = 0x2430068) -> int:
    with open(mem, "rb") as f:
        f.seek(adresse)
        return int.from_bytes(f.read(4), "little")


def test_pull_up_broche_29(tmp_path):
    pu = _module_pull_up()
    # Broche en GPIO, sortie active, résistance pull-down (valeur typique au démarrage).
    mem, carte = _fausse_memoire(tmp_path, 0x00000004 | (1 << 12))
    avant, apres = pu.regler(29, "haut", memoire=str(mem), carte=str(carte))
    assert avant == 0x1004
    assert (apres >> 2) & 0b11 == 2  # pull-up
    assert apres & (1 << 6) and apres & (1 << 4)  # entrée, sortie coupée
    assert not apres & (1 << 10)  # GPIO
    assert apres & (1 << 12)  # les autres réglages sont gardés
    assert _lire_memoire(mem) == apres
    # Relancé : rien ne change.
    assert pu.regler(29, "haut", memoire=str(mem), carte=str(carte)) == (apres, apres)
    assert "pull-up" in pu.decrire(apres)


def test_pull_up_refuse_ce_qui_est_risque(tmp_path):
    pu = _module_pull_up()
    mem, carte = _fausse_memoire(tmp_path, 0x00000080)  # registre verrouillé
    with pytest.raises(pu.Erreur, match="verrouillé"):
        pu.regler(29, "haut", memoire=str(mem), carte=str(carte))
    with pytest.raises(pu.Erreur, match="inconnue"):
        pu.regler(1, "haut", memoire=str(mem), carte=str(carte))  # broche 1 = 3,3 V
    with pytest.raises(pu.Erreur, match="inconnu"):
        pu.regler(29, "milieu", memoire=str(mem), carte=str(carte))
    autre = tmp_path / "autre"
    autre.write_bytes(b"nvidia,p3449-0000-b00+p3448-0000-b00\x00")  # Jetson Nano (ancienne)
    with pytest.raises(pu.Erreur, match="Orin"):
        pu.regler(29, "haut", memoire=str(mem), carte=str(autre))
    assert _lire_memoire(mem) == 0x80  # rien n'a été écrit


def test_pull_up_sans_autorisation(monkeypatch, caplog):
    import subprocess

    from alloia import bouton

    def refus(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 1, "", "sudo: a password is required")

    monkeypatch.setattr(bouton.subprocess, "run", refus)
    with caplog.at_level("WARNING"):
        assert bouton.regler_tirage(29, "haut") is False
    assert "installer.sh" in caplog.text and "pull-up" in caplog.text
    assert bouton.regler_tirage(29, "aucun") is True


def test_bouton_anti_rebond():
    from alloia.bouton import BoutonSocle

    async def scenario():
        niveau = [0]  # 0 = posé
        b = BoutonSocle(lambda: niveau[0], valeur_pose=0, anti_rebond_s=0.1, periode_s=0.005)
        b.demarrer()
        assert b.decroche is False and b.evt_pose.is_set()
        # Rebonds très courts : ignorés.
        for _ in range(5):
            niveau[0] = 1
            await asyncio.sleep(0.02)
            niveau[0] = 0
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.15)
        assert b.decroche is False
        niveau[0] = 1  # vrai décroché
        await asyncio.wait_for(b.evt_decroche.wait(), 1)
        assert b.decroche is True and not b.evt_pose.is_set()
        niveau[0] = 0
        await asyncio.wait_for(b.evt_pose.wait(), 1)
        b.arreter()

    asyncio.run(scenario())



def test_appel_termine_en_reposant_le_combine(tmp_path):
    from alloia import audio
    from alloia.bouton import BoutonSocle, attendre_decroche_bouton

    journal: list = []
    port = port_libre()
    faux = lancer_serveur(faux_llamacpp(journal, lent_s=20), port)  # cerveau très lent à répondre
    adresse = f"http://127.0.0.1:{port}"
    r = Reglages(dossier_docs=tmp_path / "docs", pause_s=0.8, fin_apres_silence_s=30)
    cerveau = CerveauLlamaCpp(adresse)
    consignes = (RACINE / "alloia_conduite.md").read_text(encoding="utf-8")

    async def scenario():
        niveau = [0]  # combiné posé
        bouton = BoutonSocle(lambda: niveau[0], valeur_pose=0, anti_rebond_s=0.05)
        bouton.demarrer()
        # Le maker écoute l'accueil puis parle une fois.
        combine = audio.CombineSimule([(("apres_agent", 0.0), ton(2.0))])
        await combine.demarrer()
        clavier = asyncio.Event()

        async def maker():
            await asyncio.sleep(0.3)
            niveau[0] = 1  # il soulève le combiné
            # … et le repose dès que sa phrase est partie au cerveau, pendant la réponse.
            while sum(1 for c in journal if c.get("stream")) < 2:
                await asyncio.sleep(0.02)
            await asyncio.sleep(0.3)
            niveau[0] = 0
            repose[0] = asyncio.get_running_loop().time()

        repose = [0.0]
        geste = asyncio.create_task(maker())
        try:
            clavier.set()  # un vieil appui sur Entrée ne lance pas d'appel : seul le décroché compte
            cause = await asyncio.wait_for(attendre_decroche_bouton(bouton), 5)
            assert niveau[0] == 1
            appel = Appel(r, consignes, VoixSimulee(), detecteur_energie, cerveau)
            clavier.clear()
            conv = await asyncio.wait_for(appel.derouler(combine, clavier, bouton.evt_pose), 60)
            # Temps entre le combiné reposé et la fin de l'appel (réponse du cerveau coupée net).
            delai = asyncio.get_running_loop().time() - repose[0]
        finally:
            geste.cancel()
            bouton.arreter()
            await combine.arreter()
        return cause, conv, delai

    try:
        cause, conv, delai = asyncio.run(scenario())
    finally:
        faux.should_exit = True

    assert cause == "bouton"
    assert conv.raison_fin == "combiné raccroché"
    assert delai < 3, delai  # sans attendre la réponse du cerveau (20 s) ni le silence (30 s)
    texte = conv.transcription()
    # La phrase dite juste avant de raccrocher est gardée pour la documentation, mais pas la
    # réponse qu'AlloIA n'a jamais dite.
    assert "Maker : J'ai fabriqué une lampe" in texte
    assert "Génial" not in texte and "à bientôt" not in texte


def test_lecture_anticipee_identique_au_debut_de_l_appel(tmp_path):
    """La lecture anticipée doit envoyer exactement le début du vrai premier tour."""
    from alloia import audio
    from alloia.appel import prechauffer

    journal: list = []
    port = port_libre()
    faux = lancer_serveur(faux_llamacpp(journal), port)
    adresse = f"http://127.0.0.1:{port}"
    r = Reglages(dossier_docs=tmp_path / "docs", pause_s=0.8, fin_apres_silence_s=2, relance_apres_s=60)
    cerveau = CerveauLlamaCpp(adresse)
    consignes = (RACINE / "alloia_conduite.md").read_text(encoding="utf-8")

    async def scenario():
        await asyncio.to_thread(prechauffer, cerveau, consignes)
        combine = audio.CombineSimule([])
        await combine.demarrer()
        try:
            appel = Appel(r, consignes, VoixSimulee(), detecteur_energie, cerveau)
            await asyncio.wait_for(appel.derouler(combine, asyncio.Event()), 30)
        finally:
            await combine.arreter()

    try:
        asyncio.run(scenario())
    finally:
        faux.should_exit = True
    anticipee, premier_tour = journal[0], journal[1]
    assert anticipee["max_tokens"] == 1
    assert anticipee["messages"] == premier_tour["messages"]
    assert anticipee["tools"] == premier_tour["tools"]


def test_detection_des_questions_reposees():
    from alloia.appel import deja_posee, derniere_question

    assert derniere_question("Super ! Quelle épaisseur de contreplaqué as-tu utilisée ?") \
        == "Quelle épaisseur de contreplaqué as-tu utilisée ?"
    assert derniere_question("Merci, à bientôt !") == ""
    poses = ["Quelle épaisseur de contreplaqué as-tu utilisée ?", "Combien de temps ça t'a pris ?"]
    assert deja_posee("Et le contreplaqué, il faisait quelle épaisseur ?", poses)
    assert not deja_posee("Quels réglages de laser as-tu choisis ?", poses)


def test_question_reposee_fait_passer_a_autre_chose(tmp_path):
    from alloia.appel import CONSIGNE_VOCALE, PASSER_A_AUTRE_CHOSE

    class CerveauQuiInsiste:
        def __init__(self):
            self.consignes = []

        def message_vocal(self, wav, consigne):
            self.consignes.append(consigne)
            return {"role": "user", "content": consigne}

        def discuter_en_flux(self, messages, outils=None):
            yield {"texte": "D'accord. Quelle épaisseur de contreplaqué as-tu utilisée ?"}

        def transcrire(self, wav):
            return "je ne sais plus"

    from alloia import audio

    cerveau = CerveauQuiInsiste()
    r = Reglages(dossier_docs=tmp_path)
    appel = Appel(r, "Consignes.", VoixSimulee(), detecteur_energie, cerveau)

    async def scenario():
        combine = audio.CombineSimule([])
        await combine.demarrer()
        conv = Conversation(debut=datetime.datetime.now())
        try:
            for _ in range(3):
                await appel.tour(combine, conv, ton(0.5, 16000))
        finally:
            await combine.arreter()

    asyncio.run(scenario())
    # 1er tour : rien de spécial ; 2e tour : la question n'a pas encore été répétée ;
    # 3e tour : AlloIA a reposé la même question au 2e tour -> on lui dit de passer à autre chose.
    assert cerveau.consignes[0].endswith(CONSIGNE_VOCALE) and "Ne la repose pas" not in cerveau.consignes[0]
    assert "Pour commencer ta réponse, choisis" in cerveau.consignes[0]
    # Dès le 2e tour, la dernière question est rappelée au cerveau, avec la piste suivante.
    assert "Ne la repose pas" in cerveau.consignes[1] and "épaisseur de contreplaqué" in cerveau.consignes[1]
    # Deux questions sur les matériaux : le sujet est clos, AlloIA doit passer à autre chose.
    assert "n'y reviens plus : les matériaux" in cerveau.consignes[2]
    assert not cerveau.consignes[1].startswith(PASSER_A_AUTRE_CHOSE)
    assert cerveau.consignes[2].startswith(PASSER_A_AUTRE_CHOSE)
    assert all(c.endswith(CONSIGNE_VOCALE) for c in cerveau.consignes)


def test_fil_conducteur_et_au_revoir_d_alloia(tmp_path):
    from alloia import audio
    from alloia.appel import PISTES, pistes_de

    assert [PISTES[i][0] for i in pistes_de("Quels réglages de laser as-tu choisis ?")] \
        == ["les machines et leurs réglages"]

    class CerveauPoli:
        def message_vocal(self, wav, consigne):
            return {"role": "user", "content": consigne}

        def discuter_en_flux(self, messages, outils=None):
            yield {"texte": "Merci beaucoup, je vais rédiger la documentation. Au revoir !"}

        def transcrire(self, wav):
            return "C'est tout, au revoir"

    appel = Appel(Reglages(dossier_docs=tmp_path), "Consignes.", VoixSimulee(), detecteur_energie,
                  CerveauPoli())

    async def scenario():
        combine = audio.CombineSimule([])
        await combine.demarrer()
        try:
            await appel.tour(combine, Conversation(debut=datetime.datetime.now()), ton(0.5, 16000))
        finally:
            await combine.arreter()

    asyncio.run(scenario())
    # Gemma n'appelle pas toujours l'outil « raccrocher » : un au revoir d'AlloIA suffit.
    assert appel.raccrocher


def test_panel_de_reactions_et_tics():
    import random

    from alloia.appel import proposer_reactions, retirer_tic

    neutre, enthousiaste = proposer_reactions(["super", "génial", "chouette"], random.Random(1))
    assert enthousiaste.split()[0].lower() not in ("super", "génial", "chouette")
    # « Ah » vient d'être dit : on le retire ; sinon on le garde.
    assert retirer_tic("Ah, la découpe laser, c'est précis.", ["ah"]) == "La découpe laser, c'est précis."
    assert retirer_tic("Ah, la découpe laser.", ["je"]) == "Ah, la découpe laser."


def test_memoire_de_travail_pleine_on_oublie_les_vieux_echanges(tmp_path):
    appel = Appel(Reglages(dossier_docs=tmp_path, llamacpp_contexte=2048), "Consignes. " * 100,
                  VoixSimulee(), detecteur_energie, None)
    appel.historique = [{"role": "user", "content": "(décroché)"}, {"role": "assistant", "content": "Allô !"}]
    for i in range(40):
        appel.historique += [{"role": "user", "content": f"Réponse {i} " + "blabla " * 20},
                             {"role": "assistant", "content": f"Question {i} ?"}]
    appel._faire_de_la_place(5.0)
    assert appel.historique[1]["content"] == "Allô !"  # la salutation est gardée
    assert "Réponse 39" in appel.historique[-2]["content"]  # les derniers échanges aussi
    assert len(appel.historique) < 40
