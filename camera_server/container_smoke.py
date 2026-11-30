"""Run inside a built image without USB; verifies real SDK import and HTTP 503."""
import json
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import pyrealsense2 as rs


def main():
    if list(rs.context().query_devices()):
        raise RuntimeError('This smoke test requires a container without camera access')
    process = subprocess.Popen([sys.executable, '/app/camera_server.py'])
    try:
        for _ in range(50):
            try:
                urlopen('http://127.0.0.1:8080/healthz', timeout=1)
                raise AssertionError('Missing camera reported healthy')
            except HTTPError as error:
                assert error.code == 503
                assert json.load(error)['ready'] is False
                break
            except URLError:
                if process.poll() is not None:
                    raise RuntimeError('Camera server exited prematurely')
                time.sleep(.1)
        else:
            raise RuntimeError('HTTP server did not start')
        for endpoint in ('camera-info', 'snapshot.png'):
            try:
                urlopen(f'http://127.0.0.1:8080/{endpoint}', timeout=3)
                raise AssertionError('Missing camera unexpectedly returned 200')
            except HTTPError as error:
                assert error.code == 503
                json.load(error)
    finally:
        process.terminate()
        try:
            code = process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise
    assert code == 0, code
    print('PASS: real SDK import, no-device HTTP 503, graceful SIGTERM')


if __name__ == '__main__':
    main()
