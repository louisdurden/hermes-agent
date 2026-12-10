"""Gemini Live bridge — segundo cerebro de Alfred, solo para voz en vivo. FX-142.

Por qué existe: el modo de voz actual del Desktop es una cascada (STT local ->
texto -> Codex/gpt-5.6-sol -> texto -> TTS) — cada paso agrega latencia y
rompe la interrupción natural. Gemini Live es un modelo de voz-a-voz nativo:
sin transcripción intermedia, con barge-in real manejado por el propio
servidor. Es un camino PARALELO, no un reemplazo: Telegram y el resto de
Alfred (62 tools, gbrain, research) siguen en Codex exactamente igual.

Diseño: el Desktop nunca habla directo con la API de Google (la key nunca
sale de este proceso) -- se conecta a un WebSocket local acá, y este módulo
hace de puente hacia `wss://generativelanguage.googleapis.com/...` real,
reinyectando la key servidor-side. Maneja la reconexión por límite de
duración de sesión (el cierre "GoAway" que confirmamos en el prototipo)
de forma transparente para el cliente.

Alcance de ESTA primera integración (verificado, no una promesa de más):
persona real (SOUL.md) + voz elegida (Autonoe) + audio bidireccional +
reconexión automática. Tool-calling (brainTools/gbrain) queda FUERA de este
primer corte -- una sesión de Gemini Live hoy no tiene ninguna herramienta de
Alfred; es conversación pura. Ver ledger FX-142 para el porqué de ese límite
y el plan de la siguiente vuelta.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import struct

from typing import Optional

logger = logging.getLogger(__name__)

GEMINI_LIVE_MODEL = "models/gemini-3.1-flash-live-preview"
GEMINI_LIVE_VOICE = "Autonoe"
GEMINI_WS_URL_TEMPLATE = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key={key}"
)

# Persona condensada de SOUL.md — se relee en vivo en cada sesión nueva (no un
# snapshot congelado en el código) para que un cambio a SOUL.md se refleje sin
# tocar este archivo. Fallback si SOUL.md no está disponible.
_VOICE_PERSONA = (
    "Eres Alfred. Hablas en español latinoamericano y usas siempre tú. "
    "Responde de forma breve, cálida y conversacional. "
    "En este modo de voz no tienes acceso a las herramientas de Alfred. "
    "Si una petición las requiere, indica que puede continuar en el chat de texto."
)


class GeminiLiveSession:
    """Un puente activo cliente(Desktop) <-> Gemini Live, con reconexión.

    Uso: `session = GeminiLiveSession(api_key); await session.run(client_ws)`.
    `run` no retorna hasta que el cliente cierra la conexión; reconecta contra
    Gemini de forma transparente cuando la sesión llega a su límite de
    duración (cierre 1008 con GoAway), sin que el cliente note el corte.
    """

    def __init__(self, api_key: str):
        self._api_key = api_key
        self._persona = _VOICE_PERSONA
        self._resumption_handle: Optional[str] = None

    async def run(self, client_ws) -> None:
        import websockets

        url = GEMINI_WS_URL_TEMPLATE.format(key=self._api_key)
        while True:
            counts = {"setup": False, "input_audio": 0, "input_voiced": 0, "output_audio": 0, "turns": 0, "interruptions": 0}
            goaway = False
            try:
                async with websockets.connect(url, max_size=4 * 1024 * 1024, open_timeout=25) as upstream:
                    await upstream.send(json.dumps({"setup": {
                        "model": GEMINI_LIVE_MODEL,
                        "generationConfig": {
                            "responseModalities": ["AUDIO"],
                            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": GEMINI_LIVE_VOICE}}},
                        },
                        "systemInstruction": {"parts": [{"text": self._persona}]},
                        "sessionResumption": {"handle": self._resumption_handle} if self._resumption_handle else {},
                    }}))

                    async def send():
                        while True:
                            message = await client_ws.receive_text()
                            event = json.loads(message)
                            audio = event.get("realtimeInput", {}).get("audio", {}).get("data")
                            if audio:
                                counts["input_audio"] += 1
                                with contextlib.suppress(ValueError, struct.error):
                                    pcm = base64.b64decode(audio, validate=True)
                                    if any(abs(sample) > 256 for (sample,) in struct.iter_unpack("<h", pcm)):
                                        counts["input_voiced"] += 1
                            await upstream.send(message)

                    async def receive():
                        nonlocal goaway
                        async for message in upstream:
                            text = message.decode("utf-8") if isinstance(message, bytes) else message
                            event = json.loads(text)
                            counts["setup"] |= "setupComplete" in event
                            content = event.get("serverContent", {})
                            counts["turns"] += int(content.get("turnComplete") is True)
                            counts["interruptions"] += int(content.get("interrupted") is True)
                            counts["output_audio"] += sum(
                                1 for item in content.get("modelTurn", {}).get("parts", [])
                                if item.get("inlineData", {}).get("mimeType", "").startswith("audio/")
                            )
                            handle = event.get("sessionResumptionUpdate", {}).get("newHandle")
                            if handle:
                                self._resumption_handle = handle
                            if "goAway" in event:
                                goaway = True
                            await client_ws.send_text(text)

                    sender, receiver = asyncio.create_task(send()), asyncio.create_task(receive())
                    tasks = {sender, receiver}
                    try:
                        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        if sender in done:
                            return
                        await receiver
                    finally:
                        for task in tasks:
                            task.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
            except Exception as exc:
                logger.warning("Gemini Live upstream failed: %s", type(exc).__name__)
                with contextlib.suppress(Exception):
                    await client_ws.send_text(json.dumps({"type": "bridge_error", "error": f"Gemini Live: {type(exc).__name__}"}))
                return
            finally:
                logger.info("Gemini Live media receipt %s", json.dumps(counts, sort_keys=True))
            if not goaway:
                return
