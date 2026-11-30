"""HTTP snapshot server for an Intel RealSense D405 colour stream.

A background worker keeps the camera streaming and holds only the latest frame in
memory; each snapshot request waits for a frame newer than the request. Intended for
a trusted LAN: no authentication and no robot control endpoints.
"""

import base64
import io
import json
import logging
import os
import signal
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from PIL import Image


def stream_settings(environ=None):
    env = os.environ if environ is None else environ
    values = tuple(int(env.get(key, default)) for key, default in
                   (("CAMERA_WIDTH", "1280"), ("CAMERA_HEIGHT", "720"), ("CAMERA_FPS", "30")))
    if any(v <= 0 for v in values):
        raise ValueError("Camera width, height and fps must be positive integers")
    return values


def select_device(rs, context, serial):
    devices = [d for d in context.query_devices()
               if d.get_info(rs.camera_info.name).endswith("D405")
               and (not serial or d.get_info(rs.camera_info.serial_number) == serial)]
    if len(devices) != 1:
        raise RuntimeError(f"Expected one D405, found {len(devices)}; check USB / CAMERA_SERIAL")
    return devices[0]


@dataclass(frozen=True)
class Frame:
    rgb: bytes
    width: int
    height: int
    stride: int
    received_monotonic: float
    received_utc: str
    number: int
    camera_timestamp_ms: float
    timestamp_domain: str
    camera: dict


class FrameStore:
    """Holds the latest frame; a failed or disconnected camera never serves a cached image."""

    def __init__(self):
        self.condition = threading.Condition()
        self.frame = None
        self.generation = 0
        self.error = "Camera starting"

    def publish(self, frame):
        with self.condition:
            self.frame = frame
            self.generation += 1
            self.error = None
            self.condition.notify_all()

    def fail(self, error):
        with self.condition:
            self.frame = None
            self.error = str(error)
            self.condition.notify_all()

    def status(self):
        with self.condition:
            age = (time.monotonic() - self.frame.received_monotonic
                   if self.frame else None)
            ready = age is not None and age <= 1.0 and self.error is None
            return {
                "ready": ready,
                "error": None if ready else self.error or "No recent frame",
                "frame_age_seconds": age,
                "camera": self.frame.camera if self.frame else None,
            }

    def next_frame(self, timeout=2.0):
        with self.condition:
            generation = self.generation
            if self.error:
                raise RuntimeError(self.error)
            changed = self.condition.wait_for(
                lambda: self.generation > generation or self.error is not None,
                timeout=timeout,
            )
            if self.error:
                raise RuntimeError(self.error)
            if not changed or self.frame is None:
                raise RuntimeError("Timed out waiting for a new camera frame")
            if time.monotonic() - self.frame.received_monotonic > 1.0:
                raise RuntimeError("Camera frame is stale")
            return self.frame


def camera_worker(store, stop, serial, settings=(1280, 720, 30)):
    # Imported only by the hardware worker so HTTP tests need no SDK or camera.
    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        store.fail(f"RealSense SDK unavailable: {exc}")
        logging.exception("RealSense import failed")
        return
    while not stop.is_set():
        pipeline = None
        started = False
        try:
            context = rs.context()
            device = select_device(rs, context, serial)
            selected = device.get_info(rs.camera_info.serial_number)
            pipeline = rs.pipeline(context)
            config = rs.config()
            config.enable_device(selected)
            width, height, fps = settings
            config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
            profile = pipeline.start(config)
            started = True
            intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            camera = {
                "name": device.get_info(rs.camera_info.name), "serial": selected,
                "firmware": device.get_info(rs.camera_info.firmware_version),
                "sdk_version": getattr(rs, "__version__", "2.59.1 (build pin)"),
                "width": intr.width, "height": intr.height,
                "fps": profile.get_stream(rs.stream.color).fps(), "format": "rgb8",
                "intrinsics": {"fx": intr.fx, "fy": intr.fy, "ppx": intr.ppx,
                               "ppy": intr.ppy, "model": str(intr.model),
                               "coeffs": list(intr.coeffs)},
            }
            logging.info("Streaming D405 serial=%s profile=%sx%s@%s", selected, intr.width, intr.height, camera["fps"])
            # Let auto-exposure settle before accepting snapshots.
            warmup = 30
            while not stop.is_set():
                color = pipeline.wait_for_frames(2000).get_color_frame()
                if not color:
                    raise RuntimeError("No RGB frame in frameset")
                if warmup:
                    warmup -= 1
                    continue
                store.publish(Frame(
                    rgb=bytes(color.get_data()), width=color.get_width(),
                    height=color.get_height(), stride=color.get_stride_in_bytes(),
                    received_monotonic=time.monotonic(),
                    received_utc=datetime.now(timezone.utc).isoformat(),
                    number=color.get_frame_number(),
                    camera_timestamp_ms=color.get_timestamp(),
                    timestamp_domain=str(color.get_frame_timestamp_domain()), camera=camera,
                ))
        except Exception as exc:
            store.fail(exc)
            logging.warning("Camera unavailable: %s", exc)
        finally:
            if stop.is_set():
                store.fail("Camera stopped")
            if pipeline is not None and started:
                try:
                    pipeline.stop()
                except Exception:
                    logging.exception("Camera pipeline stop failed")
        stop.wait(2.0)


def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(5.0)

        def send_body(self, status, body, content_type, headers=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for key, value in (headers or {}).items():
                self.send_header(key, str(value))
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status, data):
            self.send_body(status, json.dumps(data).encode(), "application/json")

        def do_GET(self):
            path = urlsplit(self.path).path
            if path in ("/healthz", "/camera-info"):
                status = store.status()
                self.send_json(200 if status["ready"] else 503, status)
            elif path in ("/snapshot.png", "/snapshot.json"):
                try:
                    frame = store.next_frame()
                    picture = Image.frombytes("RGB", (frame.width, frame.height),
                                              frame.rgb, "raw", "RGB", frame.stride, 1)
                    buffer = io.BytesIO()
                    picture.save(buffer, format="PNG")
                    if path == "/snapshot.json":
                        # Image and camera metadata from the same frame in one response.
                        self.send_json(200, {
                            "schema": 1,
                            "camera": frame.camera,
                            "frame_number": frame.number,
                            "received_utc": frame.received_utc,
                            "camera_timestamp_ms": frame.camera_timestamp_ms,
                            "timestamp_domain": frame.timestamp_domain,
                            "image_png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
                        })
                        return
                    self.send_body(200, buffer.getvalue(), "image/png", {
                        "X-Frame-Number": frame.number,
                        "X-Received-UTC": frame.received_utc,
                        "X-Camera-Timestamp-Ms": frame.camera_timestamp_ms,
                        "X-Camera-Timestamp-Domain": frame.timestamp_domain,
                        "X-Camera-Serial": frame.camera["serial"],
                    })
                except RuntimeError as exc:
                    self.send_json(503, {"error": str(exc)})
            else:
                self.send_json(404, {"error": "Unknown endpoint"})

    return Handler


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    store = FrameStore()
    stop = threading.Event()
    settings = stream_settings()
    server = ThreadingHTTPServer(("0.0.0.0", 8080), make_handler(store))
    server.timeout = 0.5
    worker = threading.Thread(target=camera_worker,
                              args=(store, stop, os.getenv("CAMERA_SERIAL", ""), settings), daemon=True)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    worker.start()
    logging.info("Snapshot server listening on port 8080")
    try:
        while not stop.is_set():
            server.handle_request()
    finally:
        stop.set()
        server.server_close()
        worker.join(timeout=5)


if __name__ == "__main__":
    main()
