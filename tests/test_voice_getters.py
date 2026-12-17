"""The voice getters list what is on disk. Runs without starting a server.

    python -m unittest tests.test_voice_getters
"""

import os
import sys
import tempfile
import unittest
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tts_webui_extension.openai_tts_api.services import (  # noqa: E402
    get_available_models,
    get_voices_by_model,
)
from tts_webui_extension.openai_tts_api.services import voice_getters  # noqa: E402


class PiperVoices(unittest.TestCase):
    def test_model_is_listed_without_voices_on_disk(self):
        self.assertIn({"id": "piper-tts"}, get_available_models())

    def test_lists_downloaded_voices_sorted(self):
        with tempfile.TemporaryDirectory() as d:
            for name in (
                "en_US-lessac-medium.onnx",
                "en_US-lessac-medium.onnx.json",
                "de_DE-thorsten-high.onnx",
                "de_DE-thorsten-high.onnx.json",
                "notes.txt",
            ):
                open(os.path.join(d, name), "w").close()
            with mock.patch.object(voice_getters, "PIPER_VOICE_DIR", d):
                voices = get_voices_by_model("piper-tts")
        self.assertEqual(
            voices,
            [
                {"label": "de_DE-thorsten-high", "value": "de_DE-thorsten-high"},
                {"label": "en_US-lessac-medium", "value": "en_US-lessac-medium"},
            ],
        )

    def test_no_voice_folder_is_an_empty_list(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(voice_getters, "PIPER_VOICE_DIR", os.path.join(d, "missing")):
                self.assertEqual(get_voices_by_model("piper-tts"), [])


if __name__ == "__main__":
    unittest.main()
