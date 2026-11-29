"""app.py — turn any TTS function + voice getter into an OpenAI-compatible FastAPI app.

The ``create_app`` factory is the core reusable piece.  ``serve`` wraps it
with uvicorn for simple blocking usage.

API surface exposed by the returned app
---------------------------------------
``POST /v1/audio/speech``
    Body: ``{"model": str, "input": str, "voice": str, "speed": float,
    "response_format": str, "stream": bool, "params": dict}``

    Response: ``audio/wav`` bytes.

``GET /v1/audio/voices/{model}``
    Response: ``{"voices": [{"value": str, "label": str}, ...]}``
"""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Callable, Optional

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class SpeechRequest(BaseModel):
    model: str = Field(default="tts-1")
    input: str
    voice: Optional[str] = Field(default=None)
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    response_format: str = Field(default="wav")
    params: Optional[dict] = None
    stream: bool = Field(default=False)

    @property
    def resolved_voice(self) -> Optional[str]:
        if not self.voice or self.voice.strip().lower() == "none":
            return None
        return self.voice


def create_app(
    tts_fn: Callable[[str, str, str, float, dict], "bytes | dict"],
    get_voices_fn: Callable[[str], list],
    api_key: Optional[str] = None,
    on_startup: Optional[Callable] = None,
    on_shutdown: Optional[Callable] = None,
    stream_fn: Optional[Callable] = None,
) -> FastAPI:
    """Create and return a minimal OpenAI-compatible TTS FastAPI app.

    Parameters
    ----------
    tts_fn:
        ``(model, text, voice, speed, params) -> bytes | dict`` — returns either
        raw WAV bytes or a tts-webui result dict
        ``{"audio_out": (sample_rate, numpy_array)}``.  The latter is
        automatically converted to WAV bytes by the server.
    get_voices_fn:
        ``(model) -> list[dict]`` — returns ``[{"value": ..., "label": ...}]``.
    api_key:
        Optional bearer token.  If *None*, no authentication is required.
        Falls back to the ``OAI_TTS_API_KEY`` environment variable.
    on_startup:
        Optional zero-argument callable invoked (in a thread) after the server
        starts accepting connections.  Useful for self-registration.
    on_shutdown:
        Optional zero-argument callable invoked (in a thread) before the server
        shuts down.  Useful for self-unregistration.
    stream_fn:
        Optional ``(model, text, voice, speed, params) -> iterable of bytes``: a streamed
        WAV (see ``helpers.wav_stream``). It answers requests with ``stream: true``;
        without it those get the whole WAV like any other.
    """
    _key = api_key or os.environ.get("OAI_TTS_API_KEY") or None

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        if on_startup:
            await asyncio.to_thread(on_startup)
        yield
        if on_shutdown:
            await asyncio.to_thread(on_shutdown)

    app = FastAPI(
        title="OpenAI-compatible TTS Server",
        description="Minimal OpenAI-compatible TTS endpoint.",
        version="0.1.0",
        lifespan=_lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def _auth(request: Request, call_next):
        if not _key:
            return await call_next(request)
        if request.url.path in ("/", "/docs", "/openapi.json"):
            return await call_next(request)
        auth = request.headers.get("authorization") or ""
        provided: Optional[str] = None
        if auth.lower().startswith("bearer "):
            provided = auth.split(" ", 1)[1].strip()
        if not provided:
            provided = request.query_params.get("api_key")
        if provided == _key:
            return await call_next(request)
        return Response(status_code=401, content=b"Unauthorized")

    @app.post("/v1/audio/speech")
    async def speech(req: SpeechRequest):
        try:
            if req.stream and stream_fn is not None:
                chunks = iter(stream_fn(req.model, req.input, req.resolved_voice, req.speed, req.params or {}))
                # pulled here so a failure before any audio is still an HTTP 500
                first = await asyncio.to_thread(next, chunks, None)

                def body():
                    if first is not None:
                        yield first
                    yield from chunks

                return StreamingResponse(body(), media_type="audio/wav")
            result = tts_fn(req.model, req.input, req.resolved_voice, req.speed, req.params or {})
            if isinstance(result, dict):
                from .helpers import result_to_wav
                result = result_to_wav(result)
            # Detect if (SAMPLE_RATE, audio_numpy) format is returned and convert to WAV if so
            elif isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], int):
                from .helpers import result_to_wav
                result = result_to_wav({"audio_out": result})
            return Response(content=result, media_type="audio/wav")
        except Exception as exc:
            logger.exception("tts_fn raised an error")
            raise HTTPException(status_code=500, detail=str(exc))

    @app.get("/v1/audio/voices/{model}")
    async def voices(model: str):
        try:
            return {"voices": get_voices_fn(model)}
        except Exception as exc:
            logger.exception("get_voices_fn raised an error")
            raise HTTPException(status_code=500, detail=str(exc))

    return app


def serve(
    app: FastAPI,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Run *app* with uvicorn.  Blocks until the server exits."""
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host=host, port=port)
