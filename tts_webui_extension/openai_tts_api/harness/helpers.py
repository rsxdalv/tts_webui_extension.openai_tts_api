"""helpers.py — utilities for TTS engine providers using the harness.

The main helper is ``result_to_wav``, which converts the standard tts-webui
result dict ``{"audio_out": (sample_rate, numpy_array)}`` into WAV bytes
suitable for returning from a ``tts_fn`` passed to ``setup_oai_server``.
"""

import io


def result_to_wav(result: dict) -> bytes:
    """Convert a tts-webui result dict to WAV bytes.

    Parameters
    ----------
    result:
        Dict with key ``"audio_out"`` containing a ``(sample_rate, data)``
        tuple, where *data* is a NumPy array (float32, float64, or int16).

    Returns
    -------
    bytes
        Raw WAV file bytes.
    """
    import numpy as np
    from scipy.io import wavfile

    sample_rate, audio_data = result["audio_out"]
    # Normalise layout: scipy expects (samples,) or (samples, channels).
    # Some engines return (channels, samples) — detect by a plausible channel count.
    if audio_data.ndim == 2 and audio_data.shape[0] <= 32:
        audio_data = audio_data.T  # (channels, samples) -> (samples, channels)
    buf = io.BytesIO()
    if audio_data.dtype in (np.float32, np.float64):
        if abs(audio_data).max() > 1.0:
            audio_data = audio_data / abs(audio_data).max()
        wavfile.write(buf, sample_rate, audio_data.astype(np.float32))
    else:
        if audio_data.dtype != np.int16:
            audio_data = audio_data.astype(np.int16)
        wavfile.write(buf, sample_rate, audio_data)
    buf.seek(0)
    return buf.read()


def wav_streaming_header(sample_rate: int, channels: int = 1, bits: int = 16) -> bytes:
    """A WAV header for audio of unknown length (sizes 0xFFFFFFFF), followed by 16-bit PCM."""
    import struct

    byte_rate = sample_rate * channels * bits // 8
    return (
        b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, channels, sample_rate, byte_rate, channels * bits // 8, bits)
        + b"data" + struct.pack("<I", 0xFFFFFFFF)
    )


def to_pcm16(audio) -> bytes:
    """One chunk of mono audio (float in [-1, 1] or int) as 16-bit PCM bytes."""
    import numpy as np

    audio = np.asarray(audio)
    if audio.dtype in (np.float32, np.float64):
        peak = abs(audio).max() if audio.size else 0
        if peak > 1.0:
            audio = audio / peak
        audio = (audio * 32767).astype(np.int16)
    elif audio.dtype != np.int16:
        peak = abs(audio).max() if audio.size else 0
        if peak > 32767:
            audio = audio * (32767 / peak)
        audio = audio.astype(np.int16)
    return audio.tobytes()


def wav_stream(results):
    """Turns the chunks an engine yields (``{"audio_out": (sample_rate, array)}``) into a
    streamed WAV: the header with the first chunk's rate, then PCM for every chunk. Pass a
    function returning it as ``stream_fn`` to ``setup_oai_server``."""
    header_sent = False
    for result in results:
        if not result or "audio_out" not in result:
            continue
        sample_rate, audio = result["audio_out"]
        if not header_sent:
            yield wav_streaming_header(sample_rate)
            header_sent = True
        yield to_pcm16(audio)
