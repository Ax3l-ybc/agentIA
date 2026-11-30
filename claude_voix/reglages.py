"""Lecture du fichier config.yaml (à côté du programme)."""

from __future__ import annotations

import dataclasses
import pathlib

import yaml

RACINE = pathlib.Path(__file__).resolve().parent.parent
FICHIER_CONFIG = RACINE / "config.yaml"


class ErreurReglages(RuntimeError):
    pass


@dataclasses.dataclass
class Reglages:
    # Claude Code
    autorisation: str = "lecture"
    modele: str = ""
    commandes_autorisees: list[str] = dataclasses.field(default_factory=list)
    chemin_claude: str = ""
    consignes_en_plus: str = ""
    # Écoute
    whisper_modele: str = "small"
    pause_s: float = 1.0
    vocabulaire: str = ""
    # Voix (Phonon)
    voix_modele: str = "hf://gradium/phonon-40m-fr"
    voix_nom: str = ""
    voix_vitesse: float = 0.0
    jeton_hf: str = ""
    # Son
    micro: str = ""
    ecouteurs: str = ""
    couper_micro_quand_claude_parle: bool = True
    volume: float = 1.0
    # Conversation
    salutation: str = "Je t'écoute."
    port: int = 8770


def _reparer_apostrophes(texte: str) -> str:
    """'J'aime' → 'J''aime' : l'erreur la plus courante en modifiant le fichier."""
    lignes = []
    for ligne in texte.splitlines():
        cle, sep, valeur = ligne.partition(": ")
        v = valeur.strip()
        if sep and len(v) >= 2 and v[0] == "'" and v[-1] == "'" and "'" in v[1:-1]:
            interieur = v[1:-1].replace("''", "'").replace("'", "''")
            ligne = f"{cle}{sep}'{interieur}'"
        lignes.append(ligne)
    return "\n".join(lignes)


def charger(fichier: pathlib.Path = FICHIER_CONFIG) -> Reglages:
    d = Reglages()
    if not fichier.exists():
        return d
    texte = fichier.read_text(encoding="utf-8-sig")
    try:
        brut = yaml.safe_load(texte) or {}
    except yaml.YAMLError:
        try:
            brut = yaml.safe_load(_reparer_apostrophes(texte)) or {}
        except yaml.YAMLError as exc:
            raise ErreurReglages(
                f"config.yaml est mal écrit (vérifiez les apostrophes ' ' et les espaces en début de ligne).\n"
                f"Détail : {exc}"
            ) from exc

    c = brut.get("claude") or {}
    e = brut.get("ecoute") or {}
    v = brut.get("voix") or {}
    s = brut.get("son") or {}

    def val(dico, cle, defaut, conv):
        x = dico.get(cle)
        return defaut if x is None or x == "" else conv(x)

    def booleen(x) -> bool:
        if isinstance(x, str):
            return x.strip().lower() in ("oui", "true", "vrai", "1", "yes")
        return bool(x)

    commandes = c.get("commandes_autorisees") or []
    if isinstance(commandes, str):
        commandes = [commandes]
    r = Reglages(
        autorisation=val(c, "autorisation", d.autorisation, lambda x: str(x).strip().lower()),
        modele=val(c, "modele", d.modele, str),
        commandes_autorisees=[str(x) for x in commandes],
        chemin_claude=val(c, "chemin", d.chemin_claude, str),
        consignes_en_plus=val(c, "consignes_en_plus", d.consignes_en_plus, str),
        whisper_modele=val(e, "modele_whisper", d.whisper_modele, str),
        pause_s=val(e, "pause_fin_de_phrase_s", d.pause_s, float),
        vocabulaire=val(e, "vocabulaire", d.vocabulaire, str),
        voix_modele=val(v, "modele", d.voix_modele, str),
        voix_nom=val(v, "nom", d.voix_nom, str),
        voix_vitesse=val(v, "vitesse", d.voix_vitesse, float),
        jeton_hf=val(brut, "jeton_huggingface", d.jeton_hf, str),
        micro=val(s, "micro", d.micro, str),
        ecouteurs=val(s, "ecouteurs", d.ecouteurs, str),
        couper_micro_quand_claude_parle=val(s, "couper_micro_quand_claude_parle", d.couper_micro_quand_claude_parle, booleen),
        volume=val(s, "volume", d.volume, float),
        salutation=val(brut, "salutation", d.salutation, str),
        port=val(brut, "port", d.port, int),
    )
    from .claude_code import AUTORISATIONS

    if r.autorisation not in AUTORISATIONS:
        raise ErreurReglages(
            f"config.yaml : autorisation « {r.autorisation} » inconnue. Choix : {', '.join(AUTORISATIONS)}."
        )
    return r
