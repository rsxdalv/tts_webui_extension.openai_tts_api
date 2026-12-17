# Using the API from Open WebUI, SillyTavern and other clients

The extension serves an OpenAI-style text-to-speech API on port **7778** (start it with
"Activate API" in the extension's tab). Base URL: `http://<host>:7778/v1`.

## Endpoints

| Route | What it does |
|---|---|
| `POST /v1/audio/speech` | Generate speech: a **WAV** file, or flac, opus, pcm, mp3 or aac when the TTS WebUI core is running (see below). |
| `GET /v1/models`, `GET /v1/models/{id}` | OpenAI-style model list (`{"object":"list","data":[{"id":...}]}`), for clients that check a provider. |
| `GET /v1/audio/models` | The same ids as `{"models":[{"id":...}]}`. |
| `GET /v1/audio/voices`, `GET /v1/audio/voices/{model}` | Voices, or the voices of one model (for `global_preset`: the preset names). |

If an API key is set (environment variable `OPENAI_API_KEY`, or the extension's "API Key" setting),
every route except `/`, `/docs` and `/openapi.json` needs `Authorization: Bearer <key>`.

Model ids: `kokoro` (same as `hexgrad/Kokoro-82M`), `chatterbox`, `f5-tts`, `styletts2`, `vall-e-x`,
`higgs_v2`, `piper-tts`, and `global_preset` (see [Presets](#presets)). Each engine needs its own extension installed.

## The speech request

```json
{
  "model": "chatterbox",
  "input": "Hello there.",
  "voice": "voices/chatterbox/Alice.wav",
  "speed": 1.0,
  "stream": false,
  "params": { "exaggeration": 0.5 }
}
```

- `voice`: what it means depends on the engine, see the next section.
- `params`: engine arguments, passed by name. Clients that cannot send `params` (Open WebUI) use a
  [preset](#presets) instead.
- `response_format`: `wav` is the default. `flac`, `opus` (Ogg Opus) and `pcm` (raw 16-bit samples at 24 kHz, as
  OpenAI's) are made by the TTS WebUI core (the launcher). `mp3` (128 kbps) and `aac` (AAC-LC in ADTS) are made by
  the core running **ffmpeg**, which the launcher installs with the uv platform. `Content-Type` says what you got:
  **when the core is not running, or has no ffmpeg, you get a WAV and the response says `audio/wav`.** A streamed
  response (`stream: true`) is always WAV.
- Requests for the same model run **one at a time**: a second request waits for the first to finish. Other routes
  (`/v1/models`, the voice lists) stay responsive meanwhile. Different models can run at the same time.
- `stream` is `false` unless you send `true` (only `chatterbox` streams). A streamed WAV has no final length in
  its header, so players that need a seekable file want `stream: false`.

## Per engine

Voice and reference files are paths on the machine running the WebUI, relative to its folder (in Docker: inside
the container). The voice lists show `.wav` files from `voices/<engine>/`.

**Kokoro**: `voice` is a Kokoro voice name such as `af_heart`. Params: `use_gpu`.

**Chatterbox**: `voice` is a reference clip (`voices/chatterbox/Alice.wav`), or `random` for the default
voice. Params: `exaggeration`, `cfg_weight`, `temperature`, `device`, `dtype`.
Multilingual: `"model_name": "multilingual"` and `"language_id": "de"` (the parameter is `language_id`; a
`language` parameter is ignored).

**F5-TTS** clones a reference clip, so it needs one: `voice` is a clip (`voices/f5-tts/paget.wav`), or send
`params.ref_audio_orig`. `params.ref_text` is what the clip says (empty: F5 transcribes it). Other params:
`remove_silence`, `nfe_step`, `cross_fade_duration`. Without a clip the API answers an error that says so.

**Piper**: model `piper-tts`; `voice` is the name of a voice you downloaded in the Piper tab (a file in
`data/models/piper`), such as `en_US-lessac-medium`. The voice list shows those names. Params: `length_scale`,
`noise_scale`, `noise_w`, `sentence_silence`.

## Presets

A preset is a saved set of `model` + `params`, picked by name. Use it when the client can only send a model
and a voice, like Open WebUI.

In the client: model `global_preset`, voice = the preset name.

Presets live in `data/api/presets/global.json` and are edited in the extension's **Presets** tab ("Save Presets"
applies them at once; a hand edit of the file needs a WebUI restart).

```json
{
  "_version": "1.0.0",
  "global_preset": {
    "chatterbox_de": {
      "model": "chatterbox",
      "params": {
        "model_name": "multilingual",
        "language_id": "de",
        "audio_prompt_path": "voices/chatterbox/Alice.wav",
        "exaggeration": 0.5,
        "cfg_weight": 0.5,
        "temperature": 0.8
      }
    },
    "kokoro_heart": {
      "model": "kokoro",
      "params": { "voice": "af_heart", "use_gpu": true }
    },
    "f5_paget": {
      "model": "f5-tts",
      "params": { "voice": "voices/f5-tts/paget.wav", "ref_text": "What the clip says." }
    }
  }
}
```

Rules:

- The key is the name clients pick (the "voice").
- `model` is the engine; `params` are its arguments.
- The engine's own voice goes in `params.voice` (Kokoro, F5, StyleTTS2) or `params.audio_prompt_path`
  (Chatterbox).
- `rvc_params` adds an RVC step and needs the RVC extension and that model. The shipped `af_heart` example
  has one: delete the block unless RVC is installed.

## Open WebUI

Admin Settings, Audio, Text-to-Speech: engine OpenAI, API base URL `http://<host>:7778/v1`, API key (anything if none is
set), TTS model `global_preset`, TTS voice = a preset name.

**Docker:** `localhost` inside the Open WebUI container is that container, not the machine running the WebUI. Use
the host's address (or `host.docker.internal`), and publish port 7778 from the TTS WebUI container.

## SillyTavern

Use the [sillytavern-tts-webui](https://github.com/rsxdalv/sillytavern-tts-webui) extension: it sends `stream`
and the engine params itself, and has a streaming mode `blob` for browsers without AudioWorklet. SillyTavern's
built-in OpenAI-compatible provider cannot send params, so use `global_preset` with it.

Two things can still go wrong: a second program already on port 7778 (the voice list then comes from the wrong
server), and the extension's streaming playback overlapping when a new generation starts while audio is still
playing (see TTS-WebUI#601; that part is in the SillyTavern extension, not in this API).
