"""Loopback-only Stencil Spotlight HTTP transport. The caller owns the scorer."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import sys
import threading
from typing import Callable
import uuid
import zlib

try:
    from compression import zstd
except ImportError:  # Python < 3.14 still supports identity and gzip.
    zstd = None


_LIMIT = 32 << 20
_PATH = '/v1/spotlight'


def _finite(value):
    # math.isfinite coerces arbitrary-size JSON integers to float and can overflow.
    if type(value) is int:
        return -sys.float_info.max <= value <= sys.float_info.max
    return type(value) is float and math.isfinite(value)


def _text(value):
    if not isinstance(value, str):
        return False
    # json.loads also accepts escaped lone surrogates, which cannot be tokenized.
    if not value.isascii():
        value.encode('utf-8')
    return True


def _strings(values):
    return isinstance(values, list) and all(_text(v) for v in values)


def _head(spec):
    if isinstance(spec, dict) and spec.keys() <= {'layer', 'head', 'weight'}:
        layer, head, weight = spec.get('layer'), spec.get('head'), spec.get('weight', 1.0)
    elif isinstance(spec, list) and len(spec) in (2, 3):
        layer, head = spec[:2]
        weight = spec[2] if len(spec) == 3 else 1.0
    else:
        raise ValueError
    if not (type(layer) is int and 0 <= layer < 40 and type(head) is int and 0 <= head < 64
            and _finite(weight) and weight >= 0):
        raise ValueError
    return {'layer': layer, 'head': head, 'weight': weight}


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def _request(data):
    req = json.loads(data.decode('utf-8'), object_pairs_hook=_unique)
    if not isinstance(req, dict) or req.keys() - {
        'items', 'questions', 'state', 'model', 'source', 'thinking', 'chat_template', 'heads', 'ranker'
    }:
        raise ValueError
    items, questions = req.get('items'), req.get('questions')
    if not isinstance(items, list) or not 1 <= len(items) <= 262144 or not _strings(items):
        raise ValueError
    if not isinstance(questions, dict) or not 1 <= len(questions) <= 32:
        raise ValueError
    for key, question in questions.items():
        if not key or not _text(key) or not isinstance(question, dict) or question.keys() != {'probe'}:
            raise ValueError
        if not _text(question['probe']) or not question['probe'].strip():
            raise ValueError
    state = req.get('state', {})
    if not isinstance(state, dict) or state.keys() - {'task', 'said', 'intent', 'commands'}:
        raise ValueError
    if not _strings(state.get('commands', [])) or not all(_text(state.get(k, '')) for k in ('task', 'said', 'intent')):
        raise ValueError
    if not all(_text(req.get(k, '')) for k in ('model', 'source')):
        raise ValueError
    if req.get('thinking', 'med') not in ('low', 'med', 'medium', 'high', 'max'):
        raise ValueError
    if not isinstance(req.get('chat_template', True), bool):
        raise ValueError
    if req.get('ranker', 'spotlight') not in ('spotlight', 'hybrid'):
        raise ValueError
    if 'heads' in req and req.get('ranker') == 'hybrid':
        raise ValueError
    if 'heads' in req:
        heads = req['heads']
        if not isinstance(heads, list) or not 1 <= len(heads) <= 40 * 64:
            raise ValueError
        parsed = [_head(spec) for spec in heads]
        if len({(h['layer'], h['head']) for h in parsed}) != len(parsed) or not any(h['weight'] for h in parsed):
            raise ValueError
        req['heads'] = parsed
    return req


def _result(req, result):
    answers = result['answers']
    if answers.keys() != req['questions'].keys():
        raise ValueError
    for answer in answers.values():
        scores = answer['scores']
        if not isinstance(scores, list) or len(scores) != len(req['items']) or not all(map(_finite, scores)):
            raise ValueError
    tokens = result['usage']['input_tokens']
    if type(tokens) is not int or tokens < 0:
        raise ValueError
    return json.dumps(result, allow_nan=False, separators=(',', ':')).encode()


def _decode(body, encoding):
    if encoding == 'identity':
        return body
    if encoding == 'gzip':
        decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            data = decoder.decompress(body, _LIMIT + 1)
        except zlib.error as e:
            raise ValueError from e
    else:
        decoder = zstd.ZstdDecompressor(options={zstd.DecompressionParameter.window_log_max: 25})
        try:
            data = decoder.decompress(body, _LIMIT + 1)
        except zstd.ZstdError as e:
            raise ValueError from e
    if len(data) > _LIMIT:
        raise OverflowError
    if not decoder.eof or decoder.unused_data:
        raise ValueError
    return data


class _Server(ThreadingHTTPServer):
    # Drain the active callback before its owner closes the worker.
    daemon_threads = False

    def __init__(self, port, score, ready):
        self.ready = ready
        self.score = score
        self.busy = threading.Lock()
        self.slots = threading.BoundedSemaphore(8)
        super().__init__(('127.0.0.1', port), _Handler)

    def handle_error(self, request, client_address):
        # socketserver's default traceback may expose a prompt in an exception.
        print('Spotlight HTTP handler failed', file=sys.stderr)

    def process_request(self, request, address):
        # Cap threads even for clients that never finish sending their headers.
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        super().process_request(request, address)

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()


class _Handler(BaseHTTPRequestHandler):
    timeout = 15

    def log_message(self, *args):
        pass  # Request targets and parser errors may include user data.

    def handle(self):
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            pass  # A disconnected client is not a scorer failure.

    def _reply(self, status, body=b''):
        self.send_response(status)
        self.send_header('Stencil-Cost-Usd', '0')
        self.send_header('X-Request-Id', uuid.uuid4().hex)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Connection', 'close')
        if status == 204 and self.command == 'OPTIONS':
            self.send_header('Allow', 'GET, OPTIONS, POST')
        if body:
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        if body and self.command != 'HEAD':
            self.wfile.write(body)

    def send_error(self, code, message=None, explain=None, *, error=None):
        # Never echo stdlib parser diagnostics, exception text or input.
        if error is None:
            error = {
                403: 'forbidden', 404: 'not_found', 405: 'method_not_allowed', 408: 'request_timeout',
                411: 'length_required', 413: 'payload_too_large', 415: 'unsupported_media_type',
                500: 'internal_error', 503: 'engine_unavailable',
            }.get(code, 'invalid_request')
        self._reply(code, json.dumps({'error': error, 'message': self.responses[code][0]}).encode())

    def parse_request(self):
        if not super().parse_request():
            return False
        hosts = self.headers.get_all('Host', [])
        port = self.server.server_port
        allowed = ('127.0.0.1', 'localhost', f'127.0.0.1:{port}', f'localhost:{port}')
        if (len(hosts) != 1 or hosts[0].lower() not in allowed or 'Origin' in self.headers
                or self.headers.get('Sec-Fetch-Site', 'none') not in ('none', 'same-origin')):
            self.send_error(403)
            return False
        if self.path not in (_PATH, '/health'):
            self.send_error(404)
            return False
        if self.command != 'GET' and (self.path != _PATH or self.command not in ('POST', 'OPTIONS')):
            self.send_error(405)
            return False
        return True

    def do_GET(self):
        if not self.server.ready():
            return self.send_error(503)
        if self.path == '/health':
            self._reply(200, b'{"status":"ok"}')
        else:
            self._reply(204)

    def do_OPTIONS(self):
        self._reply(204)

    def do_POST(self):
        if 'Transfer-Encoding' in self.headers:
            return self.send_error(400)
        lengths = self.headers.get_all('Content-Length', [])
        if not lengths:
            return self.send_error(411)
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            return self.send_error(400)
        if len(lengths[0]) > 10 or int(lengths[0]) > _LIMIT:
            return self.send_error(413)
        encodings = self.headers.get_all('Content-Encoding', ['identity'])
        encoding = encodings[0].lower()
        supported = ('gzip', 'identity', 'zstd') if zstd else ('gzip', 'identity')
        if len(encodings) != 1 or encoding not in supported:
            return self.send_error(415, error='unsupported_encoding')
        if 'Content-Type' in self.headers and self.headers.get_content_type() != 'application/json':
            return self.send_error(415)
        if not self.server.busy.acquire(blocking=False):
            return self.send_error(503, error='engine_busy')
        try:
            self._score(int(lengths[0]), encoding)
        finally:
            self.server.busy.release()

    def _score(self, length, encoding):
        try:
            body = self.rfile.read(length)
            if len(body) != length:
                return self.send_error(400)
            try:
                decoded = _decode(body, encoding)
            except ValueError:
                return self.send_error(400, error='invalid_compression')
            req = _request(decoded)
            del decoded
            del body
        except TimeoutError:
            return self.send_error(408)
        except OverflowError:
            return self.send_error(413)
        except (ValueError, RecursionError):
            return self.send_error(400)
        try:
            result = self.server.score(req)
        except ValueError:
            return self.send_error(400)
        except OverflowError:
            return self.send_error(413)
        except (RuntimeError, OSError):
            return self.send_error(503)
        try:
            response = _result(req, result)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
            return self.send_error(500)
        self._reply(200, response)


def make_server(port: int, score: Callable[[dict], dict],
                ready: Callable[[], bool] = lambda: True) -> ThreadingHTTPServer:
    """Bind IPv4 loopback; one active scoring request, no queue of prompts."""
    return _Server(port, score, ready)
