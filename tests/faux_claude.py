"""Un faux `claude -p --input-format stream-json` pour les tests (sans compte ni internet).

- un message qui contient « outil » : lit un fichier (outil Read) avant de répondre ;
- un message qui contient « commande » : essaie une commande, qui est refusée ;
- un message qui contient « long » : répond très lentement (pour tester l'interruption),
  sauf la phrase complétée après une interruption ;
- sinon : répond « Tu as dit : <message>. »
Chaque message reçu est noté dans le fichier indiqué par FAUX_CLAUDE_JOURNAL.
"""

import json
import os
import sys
import threading
import time

SESSION = "faux-0000"
sortie_verrou = threading.Lock()
interrompu = threading.Event()


def ecrire(o):
    with sortie_verrou:
        sys.stdout.write(json.dumps(o, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def delta(texte):
    ecrire({"type": "stream_event", "session_id": SESSION,
            "event": {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": texte}}})


def fin_message(raison):
    ecrire({"type": "stream_event", "session_id": SESSION,
            "event": {"type": "message_delta", "delta": {"stop_reason": raison}}})


def resultat(raison="end_turn"):
    ecrire({"type": "result", "subtype": "success", "is_error": False, "session_id": SESSION,
            "stop_reason": raison, "result": ""})


def repondre(texte):
    interrompu.clear()
    lent = "long" in texte and not texte.startswith("(Je complète")
    if "commande" in texte:
        ecrire({"type": "assistant", "session_id": SESSION, "message": {"content": [
            {"type": "tool_use", "id": "t2", "name": "Bash", "input": {"command": "npm test"}}]}})
        ecrire({"type": "user", "session_id": SESSION, "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t2", "is_error": True,
             "content": "Claude requested permissions to use Bash, but you haven't granted it yet."}]}})
    if "outil" in texte:
        ecrire({"type": "assistant", "session_id": SESSION, "message": {"content": [
            {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "/projet/README.md"}}]}})
        fin_message("tool_use")
        time.sleep(2.5)
    mots = ("Je " + "réfléchis longuement " * 30).split(" ") if lent else \
        ["Tu ", "as ", "dit : ", texte.rstrip(".") + "."]
    for m in mots:
        if interrompu.is_set():
            ecrire({"type": "user", "session_id": SESSION,
                    "message": {"content": [{"type": "text", "text": "[Request interrupted by user]"}]}})
            resultat("interrupted")
            return
        delta(m if m.endswith(" ") or m.endswith(".") else m + " ")
        time.sleep(0.4 if lent else 0.02)
    fin_message("end_turn")
    resultat()


def main():
    journal = os.environ.get("FAUX_CLAUDE_JOURNAL")
    ecrire({"type": "system", "subtype": "init", "session_id": SESSION, "args": sys.argv[1:]})
    travail = None
    for ligne in sys.stdin:
        d = json.loads(ligne)
        if d.get("type") == "control_request":
            interrompu.set()
            ecrire({"type": "control_response", "response": {"subtype": "success", "request_id": d["request_id"]}})
            continue
        if d.get("type") == "user":
            texte = d["message"]["content"]
            if journal:
                with open(journal, "a", encoding="utf-8") as f:
                    f.write(texte + "\n")
            if travail is not None:
                travail.join()
            travail = threading.Thread(target=repondre, args=(texte,))
            travail.start()


if __name__ == "__main__":
    main()
