"""
Audio routes for speech generation and transcription.
"""
import logging
import uuid

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from fastapi.concurrency import run_in_threadpool

from ..models import CreateSpeechRequest, ResponseFormatEnum
from ..services import (
    generate_speech,
    generate_speech_stream,
    get_content_type,
    transcribe_audio,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/audio", tags=["audio"])

# The formats the Go core can make from our WAV (core/internal/audioenc): flac, opus
# and pcm itself; mp3 and aac by running ffmpeg, when the core finds one.
_CORE_FORMATS = {
    ResponseFormatEnum.FLAC,
    ResponseFormatEnum.OPUS,
    ResponseFormatEnum.PCM,
    ResponseFormatEnum.MP3,
    ResponseFormatEnum.AAC,
}


def _in_requested_format(wav: bytes, fmt: ResponseFormatEnum):
    """Return (bytes, content_type, extension) for the response.

    flac, opus and pcm (24 kHz, raw) are made by the Go core, mp3 and aac by ffmpeg
    through it. Without the core (the API started on its own), or without an ffmpeg
    for mp3 and aac, the answer stays WAV and says so.
    """
    if fmt in _CORE_FORMATS:
        try:
            from tts_webui.core_bridge import bridge

            data, content_type = bridge.audio.encode(wav, fmt.value)
            return data, content_type, fmt.value
        except Exception as e:  # CoreBridgeError, or no tts_webui when run standalone
            logger.warning("could not make %s in the core (%s); answering WAV", fmt.value, e)
    return wav, get_content_type(ResponseFormatEnum.WAV), "wav"


class _ClosingStreamingResponse(StreamingResponse):
    """A StreamingResponse that closes its generator however the response ends.

    Starlette does not close a sync generator whose client went away. The generator
    of a speech stream holds its model's lock, which would stay taken until the
    garbage collector got to it, and every later request would wait for it.
    """

    def __init__(self, generator, **kwargs):
        super().__init__(generator, **kwargs)
        self._generator = generator

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._generator.close()


@router.post("/speech")
async def create_speech(
    request: CreateSpeechRequest, background_tasks: BackgroundTasks
):
    """Generate speech from text using various TTS models."""
    try:
        # Every engine path returns WAV (generate_speech ends in webui_to_wav and the
        # streaming adapters send a WAV header). A streamed response stays WAV; a whole
        # one may be converted (_in_requested_format). Either way the headers must
        # describe the body: claiming audio/mpeg for WAV bytes breaks clients.
        content_type = get_content_type(ResponseFormatEnum.WAV)

        if request.stream and request.model == "chatterbox":
            # Return streaming response for chatterbox
            return _ClosingStreamingResponse(
                generate_speech_stream(request),
                media_type=content_type,
                headers={
                    "Content-Disposition": f"attachment; filename=speech_{uuid.uuid4()}.wav",
                    "Transfer-Encoding": "chunked",
                },
            )
        else:
            # Return regular response for non-streaming models or when streaming is disabled
            # In a worker thread: generating takes seconds and must not block the event
            # loop, which also has to answer /v1/models, the voice lists and other requests.
            audio_data = await run_in_threadpool(generate_speech, request)
            audio_data, content_type, extension = await run_in_threadpool(
                _in_requested_format, audio_data, request.response_format
            )
            return Response(
                content=audio_data,
                media_type=content_type,
                headers={
                    "Content-Disposition": f"attachment; filename=speech_{uuid.uuid4()}.{extension}"
                },
            )

    except Exception as e:
        logger.error(f"Error generating speech: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/transcriptions")
async def transcribe_audio_endpoint(request: Request):
    """Transcribe audio to text using Whisper."""
    return await transcribe_audio(request)
