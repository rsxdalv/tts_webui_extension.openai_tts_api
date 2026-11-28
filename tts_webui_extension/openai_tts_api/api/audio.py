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


@router.post("/speech")
async def create_speech(
    request: CreateSpeechRequest, background_tasks: BackgroundTasks
):
    """Generate speech from text using various TTS models."""
    try:
        # Every engine path returns WAV (generate_speech ends in webui_to_wav and the
        # streaming adapters send a WAV header). response_format is accepted for
        # OpenAI compatibility but nothing converts, so the headers must describe the
        # body: claiming audio/mpeg for WAV bytes breaks clients that trust them.
        content_type = get_content_type(ResponseFormatEnum.WAV)

        if request.stream and request.model == "chatterbox":
            # Return streaming response for chatterbox
            return StreamingResponse(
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
            return Response(
                content=audio_data,
                media_type=content_type,
                headers={
                    "Content-Disposition": f"attachment; filename=speech_{uuid.uuid4()}.wav"
                },
            )

    except Exception as e:
        logger.error(f"Error generating speech: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/transcriptions")
async def transcribe_audio_endpoint(request: Request):
    """Transcribe audio to text using Whisper."""
    return await transcribe_audio(request)
