"""stream_fn: a request with stream:true gets a streamed WAV, the chunks arrive while the
engine is still generating, and a failure before the first chunk is an HTTP 500.

    python -m unittest tests.test_harness_stream
"""

import http.client
import json
import os
import socket
import struct
import sys
import threading
import time
import unittest

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tts_webui_extension.openai_tts_api import harness  # noqa: E402
from tts_webui_extension.openai_tts_api.harness import helpers  # noqa: E402


def chunk(n, rate=24000):
    return {"audio_out": (rate, np.full(n, 0.5, dtype=np.float32))}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def serve(stream_fn):
    port = free_port()
    harness.setup_oai_server(
        tts_fn=lambda *a: b"RIFFxxxxWAVE", get_voices_fn=lambda m: [], stream_fn=stream_fn,
        host="127.0.0.1", port=port, register_with=None,
    )
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            return port
        except OSError:
            time.sleep(0.1)
    raise AssertionError("server did not start")


def post(port, **body):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("POST", "/v1/audio/speech", json.dumps({"model": "m", "input": "x", **body}),
                 {"Content-Type": "application/json"})
    return conn, conn.getresponse()


class HelpersTest(unittest.TestCase):
    def test_header_then_pcm(self):
        parts = list(helpers.wav_stream([chunk(10), {}, chunk(5, rate=16000)]))
        self.assertEqual(len(parts), 3)
        self.assertEqual(parts[0][:4], b"RIFF")
        self.assertEqual(struct.unpack("<I", parts[0][4:8])[0], 0xFFFFFFFF)
        self.assertEqual(struct.unpack("<I", parts[0][24:28])[0], 24000)
        self.assertEqual((len(parts[1]), len(parts[2])), (20, 10))
        self.assertEqual(list(helpers.wav_stream([])), [])

    def test_pcm_conversion(self):
        loud = np.array([2.0, -2.0], dtype=np.float32)
        self.assertEqual(list(np.frombuffer(helpers.to_pcm16(loud), dtype=np.int16)), [32767, -32767])


class StreamTest(unittest.TestCase):
    def test_chunks_arrive_before_the_engine_finishes(self):
        gate = threading.Event()

        def stream_fn(*a):
            def gen():
                yield chunk(100)
                if not gate.wait(5):
                    raise RuntimeError("the client did not get the first chunk in time")
                yield chunk(50)

            return helpers.wav_stream(gen())

        conn, resp = post(serve(stream_fn), stream=True)
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader("content-type"), "audio/wav")
        self.assertEqual(len(resp.read(44 + 200)), 244)
        gate.set()
        self.assertEqual(len(resp.read()), 100)
        conn.close()

    def test_without_stream_true_or_a_stream_fn_the_whole_wav_is_returned(self):
        port = serve(lambda *a: self.fail("not a streaming request"))
        conn, resp = post(port)
        self.assertEqual(resp.read(), b"RIFFxxxxWAVE")
        conn.close()
        conn, resp = post(serve(None), stream=True)
        self.assertEqual(resp.read(), b"RIFFxxxxWAVE")
        conn.close()

    def test_a_failure_before_the_first_chunk_is_a_500(self):
        def stream_fn(*a):
            raise RuntimeError("no gpu")
            yield

        conn, resp = post(serve(stream_fn), stream=True)
        self.assertEqual(resp.status, 500)
        self.assertIn("no gpu", resp.read().decode())
        conn.close()


if __name__ == "__main__":
    unittest.main()
