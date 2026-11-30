"""Client of the local MoveIt bridge (motion_bridge/README.md). Status polling keeps the bridge's panel lease."""
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

DEFAULT_URL = 'http://127.0.0.1:8081'
REQUEST_TIMEOUT_S = 2.
RESPONSE_LIMIT = 1024*1024
POLL_S = .2                     # well inside the bridge's 3 s lease
PLANNING_LIMIT_S = 240.         # planning may try several grasp orientations and openings
EXECUTION_LIMIT_S = 60.         # at least; else twice the planned duration + EXECUTION_MARGIN_S
EXECUTION_MARGIN_S = 15.
RUNNING_STATES = ('planning', 'executing', 'cancelling')


class MotionClient:
    def __init__(self, config):
        self.config = config

    def request(self, endpoint, body=None):
        base = self.config.get('base_url', DEFAULT_URL)
        parsed = urlsplit(base)
        if parsed.scheme != 'http' or parsed.hostname not in ('localhost', '127.0.0.1', '::1'):
            raise ValueError('The MoveIt bridge is only used on a local HTTP address.')
        token = os.getenv('MOTION_TOKEN') or self.config.get('token', '')
        if len(token) < 24:
            raise ValueError('The MOTION_TOKEN environment variable must hold the token of the bridge '
                             '(panel/lab.sh panel sets it).')
        data = None if body is None else json.dumps(body).encode()
        request = Request(base.rstrip('/')+endpoint, data=data,
                          headers={'Authorization': 'Bearer '+token, 'Content-Type': 'application/json'})
        try:
            with build_opener(ProxyHandler({})).open(request, timeout=REQUEST_TIMEOUT_S) as response:
                return json.loads(response.read(RESPONSE_LIMIT))
        except HTTPError as error:
            raise RuntimeError(json.loads(error.read()).get('error', str(error))) from error
        except URLError as error:
            if isinstance(error.reason, ConnectionRefusedError):
                raise RuntimeError(f'The MoveIt bridge is not running ({parsed.netloc}). Start it: '
                                   'panel/lab.sh bridge real (without hardware: bridge mock)') from error
            raise

    def wait(self, starting, log=lambda *_: None, cancel=None):
        """Poll /status until the operation ends. `cancel` (threading.Event, the panel STOP) stops the bridge
        operation and raises even if the bridge's own /stop did not arrive."""
        result = starting
        started = time.monotonic()
        while result['state'] in RUNNING_STATES:
            if cancel is not None and cancel.is_set():
                try:
                    self.stop()
                except Exception as error:  # the panel STOP also sends /stop; report, but end the wait anyway
                    log('moveit_stop_error', str(error))
                log('moveit_cancelled', result)
                raise RuntimeError('STOP: the MoveIt operation was cancelled.')
            limit = (PLANNING_LIMIT_S if result['state'] == 'planning' else
                     max(EXECUTION_LIMIT_S, (result.get('duration_seconds') or 0)*2+EXECUTION_MARGIN_S))
            if time.monotonic()-started > limit:
                self.stop()
                raise RuntimeError('The MoveIt operation timed out.')
            time.sleep(POLL_S)
            result = self.request('/status')
        log('moveit_result', result)
        if result['state'] in ('failed', 'cancelled'):
            raise RuntimeError(result.get('error') or 'MoveIt operation cancelled.')
        return result

    def stop(self):
        return self.request('/stop', {})

    def clear_attached(self):
        """Operator confirmation that a piece still attached after a failed move was removed or placed by hand."""
        return self.request('/clear-attached', {})
