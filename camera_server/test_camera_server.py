"""Offline HTTP protocol tests with synthetic frames; no RealSense SDK or camera needed."""

import base64
import io
import json
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import ProxyHandler, build_opener

from PIL import Image

from camera_server import Frame, FrameStore, make_handler, select_device, stream_settings


def frame():
    # Two rows of one RGB pixel with a padding byte per row.
    return Frame(b"\xff\x00\x00\x00\x00\xff\x00\x00", 1, 2, 4,
                 time.monotonic(), "2026-10-12T12:00:00+00:00", 7,
                 123.0, "hardware_clock", {"serial": "TEST-ONLY"})


class ObservedStore(FrameStore):
    def __init__(self):
        super().__init__()
        self.request_started = threading.Event()

    def next_frame(self, timeout=2.0):
        # Keep the condition held until the parent's wait atomically releases it.
        with self.condition:
            self.request_started.set()
            return super().next_frame(timeout)


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.store = ObservedStore()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.store))
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.02})
        self.thread.start()
        self.pool = ThreadPoolExecutor(2)

    def tearDown(self):
        self.pool.shutdown(wait=True)
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def get(self, path):
        url = f"http://127.0.0.1:{self.server.server_port}{path}"
        try:
            result = build_opener(ProxyHandler({})).open(url, timeout=4)
        except HTTPError as exc:
            result = exc
        with result:
            return result.status, result.headers, result.read()

    def test_missing_camera_is_503_not_a_placeholder(self):
        for path in ("/healthz", "/camera-info", "/snapshot.png"):
            status, headers, body = self.get(path)
            self.assertEqual(status, 503)
            self.assertEqual(headers["Content-Type"], "application/json")
            self.assertIn("Camera starting", body.decode())

    def test_snapshot_waits_for_new_frame_and_preserves_rgb_stride(self):
        self.store.publish(replace(frame(), number=6))
        future = self.pool.submit(self.get, "/snapshot.png")
        self.assertTrue(self.store.request_started.wait(1))
        self.assertFalse(future.done())
        self.store.publish(frame())
        status, headers, body = future.result(timeout=3)
        self.assertEqual(status, 200)
        self.assertEqual(headers["X-Frame-Number"], "7")
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(headers["Content-Type"], "image/png")
        self.assertEqual(int(headers["Content-Length"]), len(body))
        with Image.open(io.BytesIO(body)) as image:
            self.assertEqual(image.size, (1, 2))
            self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))
            self.assertEqual(image.getpixel((0, 1)), (0, 255, 0))

    def test_disconnect_invalidates_frame_and_wakes_request(self):
        self.store.publish(frame())
        future = self.pool.submit(self.get, "/snapshot.png")
        self.assertTrue(self.store.request_started.wait(1))
        self.store.fail("USB disconnected")
        status, _, body = future.result(timeout=1)
        self.assertEqual(status, 503)
        self.assertIn("USB disconnected", body.decode())
        self.assertIsNone(self.store.frame)
        self.assertFalse(self.store.status()["ready"])

    def test_stalled_camera_does_not_reuse_old_frame(self):
        self.store.publish(frame())
        status, _, body = self.get("/snapshot.png")
        self.assertEqual(status, 503)
        self.assertIn("Timed out", body.decode())

    def test_health_reports_stale_frame(self):
        self.store.publish(replace(frame(), received_monotonic=time.monotonic() - 5))
        status, _, body = self.get("/healthz")
        self.assertEqual(status, 503)
        self.assertFalse(json.loads(body)["ready"])

    def test_recovery_restores_readiness_and_camera_info(self):
        self.store.fail("USB disconnected")
        self.store.publish(frame())
        status, _, body = self.get("/camera-info")
        self.assertEqual(status, 200)
        info = json.loads(body)
        self.assertTrue(info["ready"])
        self.assertEqual(info["camera"]["serial"], "TEST-ONLY")

    def test_unknown_endpoint(self):
        self.assertEqual(self.get("/unknown")[0], 404)

    def test_atomic_image_and_intrinsics_belong_to_same_frame(self):
        self.store.publish(replace(frame(), number=6))
        future = self.pool.submit(self.get, '/snapshot.json')
        self.assertTrue(self.store.request_started.wait(1))
        camera = {'serial': 'ONE', 'width': 1, 'height': 2, 'intrinsics': {'fx': 123.}}
        self.store.publish(replace(frame(), camera=camera))
        status, _, raw = future.result()
        self.store.publish(replace(frame(), camera={'serial':'OTHER'}, number=8))
        bundle = json.loads(raw)
        self.assertEqual(status,200)
        self.assertEqual(bundle['camera'],camera)
        self.assertEqual(bundle['frame_number'],7)
        image = Image.open(io.BytesIO(base64.b64decode(bundle['image_png_base64'])))
        self.assertEqual(image.getpixel((0,0)),(255,0,0))


class ConfigurationTests(unittest.TestCase):
    def test_stream_settings(self):
        self.assertEqual(stream_settings({}), (1280, 720, 30))
        self.assertEqual(stream_settings({'CAMERA_WIDTH': '1280', 'CAMERA_HEIGHT': '720',
                                         'CAMERA_FPS': '15'}), (1280, 720, 15))
        for value in ('0', '-1', 'abc', '1.5'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                stream_settings({'CAMERA_FPS': value})

    def test_device_selection_never_chooses_arbitrarily(self):
        rs = SimpleNamespace(camera_info=SimpleNamespace(name='name', serial_number='serial'))
        def device(name, serial):
            return SimpleNamespace(get_info={'name': name, 'serial': serial}.__getitem__)
        a, b, other = device('Intel RealSense D405', 'A'), device('Intel RealSense D405', 'B'), device('D435', 'C')
        for devices, serial in (([], ''), ([other], ''), ([a, b], ''), ([a], 'B')):
            with self.subTest(serial=serial), self.assertRaises(RuntimeError):
                select_device(rs, SimpleNamespace(query_devices=lambda: devices), serial)
        context = SimpleNamespace(query_devices=lambda: [a, b, other])
        self.assertIs(select_device(rs, context, 'B'), b)


if __name__ == "__main__":
    unittest.main()
