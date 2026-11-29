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


def serve(stream_fn, tts_fn=None):
    port = free_port()
    harness.setup_oai_server(
        tts_fn=tts_fn or (lambda *a: b"RIFFxxxxWAVE"), get_voices_fn=lambda m: [{"value": "v", "label": "V"}],
        stream_fn=stream_fn,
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


def get(port, path, timeout=10):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("GET", path)
    resp = conn.getresponse()
    body = resp.read()
    conn.close()
    return resp.status, body


class OneAtATimeTest(unittest.TestCase):
    """A generation never blocks the event loop and never overlaps another one."""

    def test_voices_are_answered_while_a_generation_runs(self):
        entered, gate = threading.Event(), threading.Event()

        def tts_fn(*a):
            entered.set()
            gate.wait(10)
            return b"RIFFxxxxWAVE"

        port = serve(None, tts_fn)
        out = {}
        t = threading.Thread(target=lambda: out.update(r=post(port)[1].read()))
        t.start()
        self.assertTrue(entered.wait(5))
        started = time.time()
        status, _ = get(port, "/v1/audio/voices/m", timeout=3)  # would time out if the loop were blocked
        self.assertEqual(status, 200)
        self.assertLess(time.time() - started, 2)
        gate.set()
        t.join()
        self.assertEqual(out["r"], b"RIFFxxxxWAVE")

    def test_two_generations_never_overlap(self):
        lock, state = threading.Lock(), {"now": 0, "max": 0}

        def tts_fn(*a):
            with lock:
                state["now"] += 1
                state["max"] = max(state["max"], state["now"])
            time.sleep(0.3)
            with lock:
                state["now"] -= 1
            return b"RIFFxxxxWAVE"

        port = serve(None, tts_fn)
        threads = [threading.Thread(target=lambda: post(port)[1].read()) for _ in range(3)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(state["max"], 1)

    def test_a_stream_holds_the_slot_until_it_ends(self):
        gate = threading.Event()

        def stream_fn(*a):
            def gen():
                yield chunk(10)
                gate.wait(10)
                yield chunk(10)

            return helpers.wav_stream(gen())

        port = serve(stream_fn)
        conn, resp = post(port, stream=True)
        self.assertEqual(len(resp.read(44 + 20)), 64)
        done = {}

        def other():
            c, r = post(port)  # waits for the stream
            done["body"] = r.read()
            done["at"] = time.time()
            c.close()

        t = threading.Thread(target=other)
        t.start()
        time.sleep(0.5)
        self.assertNotIn("body", done)
        released = time.time()
        gate.set()
        resp.read()
        conn.close()
        t.join(10)
        self.assertEqual(done["body"], b"RIFFxxxxWAVE")
        self.assertGreaterEqual(done["at"], released)

    def test_the_slot_is_freed_when_the_client_leaves_mid_stream(self):
        gate = threading.Event()

        def stream_fn(*a):
            def gen():
                yield chunk(10)
                gate.wait(10)
                yield chunk(10)

            return helpers.wav_stream(gen())

        port = serve(stream_fn)
        conn, resp = post(port, stream=True)
        resp.read(44 + 20)
        conn.close()  # the client goes away while the engine is still generating
        gate.set()
        conn2, resp2 = post(port)
        self.assertEqual(resp2.read(), b"RIFFxxxxWAVE")
        conn2.close()

    def test_the_slot_is_freed_when_a_stream_fails_first(self):
        def stream_fn(*a):
            raise RuntimeError("no gpu")
            yield

        port = serve(stream_fn)
        conn, resp = post(port, stream=True)
        self.assertEqual(resp.status, 500)
        resp.read()
        conn.close()
        conn2, resp2 = post(port)
        self.assertEqual(resp2.read(), b"RIFFxxxxWAVE")
        conn2.close()

    def test_a_failed_generation_frees_the_slot_too(self):
        calls = []

        def tts_fn(*a):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("boom")
            return b"RIFFxxxxWAVE"

        port = serve(None, tts_fn)
        conn, resp = post(port)
        self.assertEqual(resp.status, 500)
        resp.read()
        conn.close()
        conn2, resp2 = post(port)
        self.assertEqual(resp2.read(), b"RIFFxxxxWAVE")
        conn2.close()


if __name__ == "__main__":
    unittest.main()
