"""
Routes for managing models and voices.
"""
import logging

from fastapi import APIRouter, HTTPException

from ..services import get_voices_by_model, get_available_models

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/audio", tags=["models", "voices"])

# OpenAI's own listing lives at /v1/models. Clients and platforms that verify a
# provider (Open WebUI, MCP clients, ...) call that path, not /v1/audio/models.
openai_router = APIRouter(prefix="/v1", tags=["models"])


def _openai_model(model: dict) -> dict:
    return {
        "id": model["id"],
        "object": "model",
        "created": 0,
        "owned_by": "tts-webui",
    }


@openai_router.get("/models")
async def list_openai_models():
    """OpenAI-compatible model list: {"object": "list", "data": [{"id": ...}]}."""
    return {
        "object": "list",
        "data": [_openai_model(m) for m in get_available_models()],
    }


@openai_router.get("/models/{model_id}")
async def retrieve_openai_model(model_id: str):
    """OpenAI-compatible single model lookup."""
    for model in get_available_models():
        if model["id"] == model_id:
            return _openai_model(model)
    raise HTTPException(status_code=404, detail=f"The model '{model_id}' does not exist")


@router.get("/models")
async def get_models():
    """Get available TTS models."""
    return {"models": get_available_models()}


@router.get("/voices/{model}")
async def get_voices(model: str):
    """Get available voices for a specific model."""
    try:
        voices = get_voices_by_model(model)
        return {"voices": voices}
    except Exception as e:
        logger.error(f"Error getting voices for model {model}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/voices")
async def get_all_voices():
    """Get all available voices from all models."""
    try:
        voices = []
        for model in ["chatterbox", "kokoro", "global_preset", "styletts2", "f5-tts"]:
            try:
                voices.extend(get_voices_by_model(model))
            except Exception as e:
                logger.warning(f"Could not get voices for model {model}: {e}")
                pass

        for voice in voices:
            voice["id"] = voice.pop("value")
            voice["name"] = voice.pop("label")

        return {"voices": voices}
    except Exception as e:
        logger.error(f"Error getting voices: {e}")
        raise HTTPException(status_code=500, detail=str(e))
