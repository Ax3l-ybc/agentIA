"""Lecture du fichier alloia.yaml."""

from __future__ import annotations

import dataclasses
import os
import pathlib
import re

import yaml

RACINE = pathlib.Path(__file__).resolve().parent.parent
FICHIER_CONFIG = RACINE / "alloia.yaml"
# Dossier des gros fichiers (llama.cpp compilé, modèles), hors du dépôt git.
DOSSIER_ALLOIA = pathlib.Path(os.path.expanduser("~/AlloIA"))
# Réglages personnels (jeton, carte son…) : jamais modifiés par les mises à jour (git pull).
FICHIER_PERSO = RACINE / "alloia.perso.yaml"


class ErreurReglages(Exception):
    """Erreur de configuration, avec un message lisible par un non-codeur."""


_LIGNE_APOSTROPHES = re.compile(r"^(\s*[\w-]+:\s*)'(.*)'(\s*(?:#.*)?)$")


def reparer_apostrophes(texte: str) -> str:
    """Double les apostrophes à l'intérieur des valeurs écrites 'comme ceci'."""
    lignes = []
    for ligne in texte.splitlines():
        m = _LIGNE_APOSTROPHES.match(ligne)
        if m and "'" in m.group(2):
            interieur = m.group(2).replace("''", "'").replace("'", "''")
            ligne = f"{m.group(1)}'{interieur}'{m.group(3)}"
        lignes.append(ligne)
    return "\n".join(lignes)


@dataclasses.dataclass
class Reglages:
    dossier_docs: pathlib.Path
    mode_de_conduite: pathlib.Path = RACINE / "alloia_conduite.md"
    modele_doc: pathlib.Path = RACINE / "alloia_modele_doc.md"
    cerveau_moteur: str = "llamacpp"  # "llamacpp" (rapide) ou "ollama"
    llamacpp_serveur: pathlib.Path = DOSSIER_ALLOIA / "llama.cpp" / "build" / "bin" / "llama-server"
    llamacpp_modele: pathlib.Path = DOSSIER_ALLOIA / "modeles" / "gemma-4-E2B-it-Q3_K_M.gguf"
    llamacpp_mmproj: pathlib.Path = DOSSIER_ALLOIA / "modeles" / "mmproj-F16.gguf"
    llamacpp_contexte: int = 8192
    llamacpp_port: int = 8090
    # Réglage mémoire de départ : "tres_econome" (défaut), "econome", "normal" ou "auto"
    # ("auto" = du plus rapide au plus économe, jusqu'à ce que ça tienne en mémoire).
    llamacpp_mode: str = "tres_econome"
    ollama_adresse: str = "http://127.0.0.1:11434"
    ollama_modele: str = "gemma4:e2b"
    ollama_contexte: int = 8192
    ollama_temperature: float = 0.4
    ollama_reflexion: bool = False
    pause_s: float = 1.3
    # Envoi anticipé : la réponse est préparée dès ce silence (0 = désactivé).
    anticipation_s: float = 0.4
    voix_moteur: str = "phonon"  # "phonon" ou "ollama"
    voix_ollama_modele: str = "lfm3-omni"
    voix_ollama_nom: str = "female-french"
    voix_modele: str = "hf://gradium/phonon-40m-fr"
    voix_nom: str = ""
    voix_vitesse: float = 0.0
    jeton_hf: str = ""
    audio_entree: str = ""
    audio_sortie: str = ""
    micro_coupe_quand_agent_parle: bool = True
    volume: float = 1.0
    parole_pour_decrocher_s: float = 0.6
    relance_apres_s: float = 12.0
    fin_apres_silence_s: float = 60.0
    duree_max_min: float = 25.0
    # Bouton du socle (connecteur 40 broches de la Jetson) : soulever le combiné lance l'appel.
    bouton_actif: bool = False
    bouton_broche: int = 29
    bouton_valeur_pose: int = 0
    bouton_tirage: str = "haut"  # résistance interne : "haut" (pull-up), "bas" (pull-down), "aucun"
    port: int = 8765


def _chemin(valeur, defaut: pathlib.Path) -> pathlib.Path:
    if not isinstance(valeur, str) or not valeur.strip():
        return defaut
    p = pathlib.Path(os.path.expandvars(os.path.expanduser(valeur.strip())))
    return p if p.is_absolute() else RACINE / p


def lire_yaml(fichier: pathlib.Path) -> dict:
    texte = fichier.read_text(encoding="utf-8-sig")
    try:
        return yaml.safe_load(texte) or {}
    except yaml.YAMLError:
        try:
            return yaml.safe_load(reparer_apostrophes(texte)) or {}
        except yaml.YAMLError as exc:
            raise ErreurReglages(f"{fichier.name} est mal écrit.\nDétail : {exc}") from exc


def fusionner(base: dict, dessus: dict) -> dict:
    resultat = dict(base)
    for cle, valeur in dessus.items():
        if isinstance(valeur, dict) and isinstance(resultat.get(cle), dict):
            resultat[cle] = fusionner(resultat[cle], valeur)
        else:
            resultat[cle] = valeur
    return resultat


def _tirage(valeur) -> str:
    """« pull-up » (par défaut), « pull-down » ou « aucune »."""
    v = str(valeur or "pull-up").strip().lower().replace("_", "-").replace(" ", "-")
    if v in ("aucune", "aucun", "non", "false", "none", "externe"):
        return "aucun"
    if v in ("pull-down", "bas", "down"):
        return "bas"
    if v in ("pull-up", "haut", "up", "oui", "true"):
        return "haut"
    raise ErreurReglages(
        f"bouton → resistance_interne : « {valeur} » inconnu. Choix : 'pull-up', 'pull-down' ou 'aucune'."
    )


def charger(fichier: pathlib.Path = FICHIER_CONFIG, perso: pathlib.Path | None = FICHIER_PERSO) -> Reglages:
    if not fichier.exists():
        raise ErreurReglages(f"Fichier de réglages introuvable : {fichier}")
    brut = lire_yaml(fichier)
    if perso is not None and perso.exists():
        brut = fusionner(brut, lire_yaml(perso))

    c = brut.get("cerveau") or {}
    lc = c.get("llamacpp") or {}
    o = brut.get("ollama") or {}
    e = brut.get("ecoute") or {}
    v = brut.get("voix") or {}
    a = brut.get("audio") or {}
    ap = brut.get("appel") or {}
    b = brut.get("bouton") or {}
    d = Reglages(dossier_docs=_chemin(brut.get("dossier_docs"), RACINE / "docs"))

    def val(dico, cle, defaut, conv):
        x = dico.get(cle)
        return defaut if x is None or x == "" else conv(x)

    r = Reglages(
        dossier_docs=d.dossier_docs,
        mode_de_conduite=_chemin(brut.get("mode_de_conduite"), d.mode_de_conduite),
        modele_doc=_chemin(brut.get("modele_doc"), d.modele_doc),
        cerveau_moteur=str(c.get("moteur") or d.cerveau_moteur).lower(),
        llamacpp_serveur=_chemin(lc.get("serveur"), d.llamacpp_serveur),
        llamacpp_modele=_chemin(lc.get("modele"), d.llamacpp_modele),
        llamacpp_mmproj=_chemin(lc.get("mmproj"), d.llamacpp_mmproj),
        llamacpp_contexte=val(lc, "taille_contexte", d.llamacpp_contexte, int),
        llamacpp_port=val(lc, "port", d.llamacpp_port, int),
        llamacpp_mode=str(lc.get("mode") or d.llamacpp_mode).lower().replace("è", "e").replace(" ", "_"),
        ollama_adresse=str(val(o, "adresse", d.ollama_adresse, str)).rstrip("/"),
        ollama_modele=val(o, "modele", d.ollama_modele, str),
        ollama_contexte=val(o, "taille_contexte", d.ollama_contexte, int),
        ollama_temperature=val(o, "temperature", d.ollama_temperature, float),
        ollama_reflexion=bool(o.get("reflexion", False)),
        pause_s=val(e, "pause_fin_de_phrase_s", d.pause_s, float),
        anticipation_s=val(e, "anticipation_s", d.anticipation_s, float),
        voix_moteur=str(v.get("moteur") or d.voix_moteur).lower(),
        voix_ollama_modele=val(v, "modele_ollama", d.voix_ollama_modele, str),
        voix_ollama_nom=val(v, "voix_ollama", d.voix_ollama_nom, str),
        voix_modele=val(v, "modele", d.voix_modele, str),
        voix_nom=str(v.get("nom") or "").strip(),
        voix_vitesse=val(v, "vitesse", 0.0, float),
        jeton_hf=str(brut.get("jeton_huggingface") or "").strip(),
        audio_entree=str(a.get("entree") or "").strip(),
        audio_sortie=str(a.get("sortie") or "").strip(),
        micro_coupe_quand_agent_parle=bool(a.get("couper_micro_quand_agent_parle", True)),
        volume=val(a, "volume", 1.0, float),
        parole_pour_decrocher_s=val(ap, "parole_pour_decrocher_s", d.parole_pour_decrocher_s, float),
        relance_apres_s=val(ap, "relance_apres_s", d.relance_apres_s, float),
        fin_apres_silence_s=val(ap, "fin_apres_silence_s", d.fin_apres_silence_s, float),
        duree_max_min=val(ap, "duree_max_min", d.duree_max_min, float),
        bouton_actif=b.get("actif") is True or str(b.get("actif")).lower() in ("oui", "true", "1"),
        bouton_broche=val(b, "broche", d.bouton_broche, int),
        bouton_valeur_pose=1 if str(b.get("valeur_pose", 0)).strip() == "1" else 0,
        bouton_tirage=_tirage(b.get("resistance_interne")),
        port=val(brut, "port", d.port, int),
    )
    r.dossier_docs.mkdir(parents=True, exist_ok=True)
    return r
