"""The harness server must not be reachable from the network by default, and the key it
enforces must be the key it registers with. Runs without starting a server.

    python -m unittest tests.test_harness_defaults
"""

import os
import sys
import unittest
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tts_webui_extension.openai_tts_api import harness  # noqa: E402


def _setup(**kw):
    """Calls setup_oai_server with the server, the thread and the HTTP calls replaced."""
    with mock.patch("uvicorn.Config") as config, mock.patch("uvicorn.Server"), mock.patch.object(
        harness.threading, "Thread"
    ), mock.patch.object(harness, "create_app") as create_app, mock.patch.object(harness, "register") as reg:
        harness.setup_oai_server(tts_fn=lambda *a: b"", get_voices_fn=lambda m: [], **kw)
        # What the server does when it has started (inside the patches: it calls register).
        on_startup = create_app.call_args.kwargs.get("on_startup")
        if on_startup:
            on_startup()
    return config, create_app, reg


class HarnessDefaults(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ, {"GRADIO_SERVER_PORT": "41000"})
        self._env.start()
        os.environ.pop("OAI_TTS_API_KEY", None)

    def tearDown(self):
        self._env.stop()

    def test_listens_on_this_machine_only_by_default(self):
        config, _, _ = _setup()
        self.assertEqual(config.call_args.kwargs["host"], "127.0.0.1")
        self.assertEqual(config.call_args.kwargs["port"], 43000)

    def test_an_explicit_host_is_still_honoured(self):
        config, _, _ = _setup(host="0.0.0.0")
        self.assertEqual(config.call_args.kwargs["host"], "0.0.0.0")

    def test_registers_by_address_with_the_key_it_enforces(self):
        os.environ["OAI_TTS_API_KEY"] = "env-key"
        _, create_app, reg = _setup(model="m", register_with="http://127.0.0.1:7778")
        self.assertEqual(create_app.call_args.kwargs["api_key"], "env-key")
        kw = reg.call_args.kwargs
        self.assertEqual((kw["model"], kw["url"], kw["api_key"]), ("m", "http://127.0.0.1:43000", "env-key"))

    def test_the_argument_wins_over_the_environment(self):
        os.environ["OAI_TTS_API_KEY"] = "env-key"
        _, create_app, reg = _setup(api_key="arg-key", model="m", register_with="http://127.0.0.1:7778")
        self.assertEqual(create_app.call_args.kwargs["api_key"], "arg-key")
        self.assertEqual(reg.call_args.kwargs["api_key"], "arg-key")

    def test_no_key_anywhere_registers_none(self):
        _, create_app, reg = _setup(model="m", register_with="http://127.0.0.1:7778")
        self.assertIsNone(create_app.call_args.kwargs["api_key"])
        self.assertIsNone(reg.call_args.kwargs["api_key"])


if __name__ == "__main__":
    unittest.main()
