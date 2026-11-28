"""TTS adapter implementations. Each adapter auto-registers on import."""
from typing import Iterator

from tts_webui_extension.openai_tts_api.services.tts_adapter_registry import (
    register_tts_adapter,
    register_tts_streaming_adapter,
)


_KOKORO_DEFAULT_REPO = "hexgrad/Kokoro-82M"


def _kokoro_adapter(model: str, text: str, voice: str | None, speed: float | None, params: dict) -> dict:
    from tts_webui_extension.kokoro.main import tts

    # "kokoro" is the short id this API lists; Kokoro itself wants a Hugging Face
    # repo id, and passing "kokoro" made it look for a repo of that name.
    kwargs = {"model_name": _KOKORO_DEFAULT_REPO if model == "kokoro" else model, **params}
    return tts(text=text, voice=voice, speed=speed, **kwargs)


register_tts_adapter("kokoro", _kokoro_adapter)
register_tts_adapter("hexgrad/Kokoro-82M", _kokoro_adapter)


def _chatterbox_adapter(model: str, text: str, voice: str | None, speed: float | None, params: dict) -> dict:
    from tts_webui_extension.chatterbox.api import tts

    # The reference clip is the request's voice, or params.audio_prompt_path (what a
    # preset uses). Chatterbox's language is params.language_id, not "language".
    params = dict(params)
    audio_prompt_path = params.pop("audio_prompt_path", None)
    if audio_prompt_path is None and voice != "random":
        audio_prompt_path = voice

    if "chunked" not in params:
        params["chunked"] = True
    return tts(text, audio_prompt_path=audio_prompt_path, **params)

register_tts_adapter("chatterbox", _chatterbox_adapter)


def _styletts2_adapter(model: str, text: str, voice: str | None, speed: float | None, params: dict) -> dict:
    from tts_webui_extension.styletts2.main import tts

    return tts(text, voice=voice, speed=speed, **params)


register_tts_adapter("styletts2", _styletts2_adapter)


def _f5_tts_adapter(model: str, text: str, voice: str | None, speed: float | None, params: dict) -> dict:
    import json

    from tts_webui_extension.f5_tts.gradio_app import infer_decorated as tts

    # infer_decorated(ref_audio_orig, ref_text, text, model, remove_silence, ...) has no
    # `voice`: F5 clones a reference clip. The clip is the request's voice (a file from
    # voices/f5-tts) or params.ref_audio_orig / params.ref_audio; params.ref_text is what
    # the clip says (empty means F5 transcribes it).
    params = dict(params)
    ref_audio = params.pop("ref_audio_orig", None) or params.pop("ref_audio", None) or voice
    params.pop("ref_audio", None)
    params.pop("voice", None)
    params.pop("text", None)
    if not ref_audio or ref_audio in ("default", "random"):
        raise ValueError(
            "f5-tts needs a reference clip: set voice to a file under voices/f5-tts "
            "(for example voices/f5-tts/name.wav) or pass params.ref_audio_orig"
        )
    # F5's own model choice is a JSON string such as {"type": "F5-TTS_v1"}; the API's
    # model id ("f5-tts") is not one, so it means the default.
    f5_model = params.pop("model", None)
    if not f5_model or f5_model == "f5-tts":
        f5_model = {"type": "F5-TTS_v1"}
    if not isinstance(f5_model, str):
        f5_model = json.dumps(f5_model)
    return tts(
        ref_audio_orig=ref_audio,
        ref_text=params.pop("ref_text", ""),
        text=text,
        model=f5_model,
        remove_silence=params.pop("remove_silence", False),
        speed=params.pop("speed", speed if speed is not None else 1),
        **params,
    )


register_tts_adapter("f5-tts", _f5_tts_adapter)


def _vall_e_x_adapter(model: str, text: str, voice: str | None, speed: float | None, params: dict) -> dict:
    from tts_webui_extension.vall_e_x.api import tts

    return tts(
        text=text,
        prompt=params.get("prompt", ""),
        language=params.get("language", "English"),
        accent=params.get("accent", "no-accent"),
        mode=params.get("mode", "short"),
        **params,
    )


register_tts_adapter("vall-e-x", _vall_e_x_adapter)


def _chatterbox_streaming_adapter(model: str, text: str, voice: str | None, speed: float | None, params: dict) -> Iterator[bytes]:
    from tts_webui_extension.chatterbox.api import tts_stream
    from ..utils import to_wav_streaming_header

    header_sent = False
    sample_rate = None

    stream_params = dict(params)
    if voice is not None:
        stream_params["audio_prompt_path"] = None if voice == "random" else voice
    if speed is not None and "speed" not in stream_params:
        stream_params["speed"] = speed

    for partial_result in tts_stream(text, **stream_params):
        if partial_result and "audio_out" in partial_result:
            current_sample_rate, audio_data = partial_result["audio_out"]

            if not header_sent:
                sample_rate = current_sample_rate
                header = to_wav_streaming_header(sample_rate)
                yield header
                header_sent = True

            import numpy as np

            if audio_data.dtype == np.float32 or audio_data.dtype == np.float64:
                if np.max(np.abs(audio_data)) > 1.0:
                    audio_data = audio_data / np.max(np.abs(audio_data))
                audio_data = (audio_data * 32767).astype(np.int16)
            elif audio_data.dtype != np.int16:
                if np.max(np.abs(audio_data)) > 32767:
                    audio_data = audio_data * (32767 / np.max(np.abs(audio_data)))
                audio_data = audio_data.astype(np.int16)

            yield audio_data.tobytes()


register_tts_streaming_adapter("chatterbox", _chatterbox_streaming_adapter)
