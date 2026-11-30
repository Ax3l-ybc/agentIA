"""La conversation à la voix : Gradbot entre votre micro, vos écouteurs et Claude Code."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time

import gradbot
import numpy as np

from .audio import Combine

log = logging.getLogger("claude_voix.seance")

# Gradbot relance la conversation après un silence : ici, on ne veut jamais qu'il le fasse
# (vous réfléchissez, ou Claude travaille). Une journée suffit.
PAS_DE_RELANCE_S = 24 * 3600.0


def config_session() -> gradbot.SessionConfig:
    return gradbot.SessionConfig(
        # Les vraies consignes sont données à Claude Code (voir __main__.py).
        instructions="Tu réponds à voix haute, en français.",
        language=gradbot.Lang.Fr,
        assistant_speaks_first=True,  # « Je t'écoute. » : tout est prêt
        silence_timeout_s=PAS_DE_RELANCE_S,
        flush_duration_s=0.5,
    )


async def converser(
    combine: Combine,
    port: int,
    couper_micro_quand_claude_parle: bool,
    arret: asyncio.Event,
) -> None:
    """Une session Gradbot (elle dure tant que le programme tourne)."""
    entree, sortie = await gradbot.run(
        gradium_api_key="local",  # pas de clé Gradium : l'écoute et la voix sont locales
        gradium_base_url=f"http://127.0.0.1:{port}/api",
        llm_base_url=f"http://127.0.0.1:{port}/v1",
        llm_model_name="claude-code",
        llm_api_key="local",
        max_completion_tokens=8192,
        session_config=config_session(),
        input_format=gradbot.AudioFormat.Pcm,
        output_format=gradbot.AudioFormat.Pcm,
    )
    fin = asyncio.Event()
    combine.vider_micro()

    async def envoyer_micro():
        silence = np.zeros(1920, dtype=np.float32)
        while not fin.is_set():
            try:
                trame = await asyncio.wait_for(combine.micro.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            if couper_micro_quand_claude_parle and combine.agent_parle():
                trame = silence  # Claude ne doit pas s'entendre lui-même
            pcm16 = (np.clip(trame, -1, 1) * 32767).astype("<i2").tobytes()
            try:
                await entree.send_audio(pcm16)
            except RuntimeError:  # session Gradbot fermée
                break
        fin.set()

    async def recevoir():
        chrono = 0.0
        while not fin.is_set():
            try:
                msg = await sortie.receive()
            except RuntimeError:  # session Gradbot fermée
                break
            if msg is None:
                break
            if msg.msg_type == "audio" and msg.data:
                combine.jouer(bytes(msg.data))
            elif msg.msg_type == "event" and msg.event is not None:
                ev = msg.event.event_type
                if ev == "interrupted":
                    combine.vider_haut_parleur()
                elif ev == "push_to_llm":
                    combine.muet = False  # nouvelle réponse : la voix reprend
                    chrono = time.monotonic()
                elif ev == "first_tts_audio" and chrono:
                    log.debug("Première parole %.1f s après votre phrase.", time.monotonic() - chrono)
                    chrono = 0.0
        fin.set()

    async def surveiller_arret():
        await arret.wait()
        fin.set()

    taches = [asyncio.create_task(c) for c in (envoyer_micro(), recevoir(), surveiller_arret())]
    try:
        await fin.wait()
    finally:
        await _fermer(entree, taches)


async def _fermer(entree, taches) -> None:
    with contextlib.suppress(Exception):
        await entree.close()
    for t in taches:
        t.cancel()
    with contextlib.suppress(BaseException):
        await asyncio.gather(*taches, return_exceptions=True)
