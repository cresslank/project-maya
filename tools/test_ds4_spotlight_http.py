"""Socket coverage for the Stencil transport; no model or GPU required."""
from concurrent.futures import ThreadPoolExecutor
import gzip
from http.client import HTTPConnection
import json
import threading
import unittest

from tools.ds4.spotlight_http import make_server

try:
    from compression import zstd
except ImportError:
    zstd = None


REQUEST = {'items': ['one', 'é'], 'questions': {'q': {'probe': 'Where?'}, 'b': {'probe': 'Why?'}}}
RESULT = {'answers': {'q': {'scores': [0, 0.75]}, 'b': {'scores': [0.5, 1]}}, 'usage': {'input_tokens': 12}}


class SpotlightHTTP(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.score = lambda req: RESULT

        def dispatch(req):
            self.calls.append(req)
            return self.score(req)

        self.ready = True
        self.server = make_server(0, dispatch, ready=lambda: self.ready)
        thread = threading.Thread(target=self.server.serve_forever, args=(0.02,))
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def request(self, status, body=REQUEST, *, method='POST', path='/v1/spotlight', headers=None):
        connection = HTTPConnection(*self.server.server_address, timeout=5)
        try:
            if isinstance(body, dict):
                body = json.dumps(body, ensure_ascii=False).encode()
            connection.request(method, path, body, {'Content-Type': 'application/json', **(headers or {})})
            response = connection.getresponse()
            data = response.read()
            self.assertEqual(response.status, status, data[:120])
            self.assertEqual(response.getheader('Stencil-Cost-Usd'), '0')
            self.assertTrue(response.getheader('X-Request-Id'))
            self.assertIsNone(response.getheader('Access-Control-Allow-Origin'))
            if status == 204:
                self.assertEqual(data, b'')
                return
            self.assertEqual(response.getheader('Content-Type'), 'application/json')
            parsed = json.loads(data)
            if status >= 400:
                self.assertIsInstance(parsed['error'], str)
                self.assertTrue(parsed['message'])
                self.assertNotIn(b'private-sentinel', data)
            return parsed
        finally:
            connection.close()

    def test_discovery_and_loopback_policy(self):
        self.assertEqual(self.server.server_address[0], '127.0.0.1')
        for method in ('GET', 'OPTIONS'):
            self.request(204, None, method=method)
        self.ready = False
        for path in ('/health', '/v1/spotlight'):
            self.assertEqual(self.request(503, None, method='GET', path=path)['error'], 'engine_unavailable')
        self.ready = True
        self.request(204, None, method='GET')
        self.request(405, None, method='DELETE')
        self.request(404, path='/v1/spotlight?file=private-sentinel')
        for headers in ({'Host': 'evil.example'}, {'Origin': 'null'}, {'Origin': 'https://evil.example'},
                        {'Sec-Fetch-Site': 'cross-site'}):
            self.request(403, headers=headers)
        self.assertEqual(self.calls, [])

    def test_scoring_and_content_encodings(self):
        payload = dict(REQUEST, state={'task': 't', 'said': 's', 'intent': 'i', 'commands': ['cmd']},
                       source='omp', model='local', thinking='med', chat_template=False,
                       heads=[[0, 1], {'layer': 39, 'head': 63, 'weight': 0.5}])
        raw = json.dumps(payload, ensure_ascii=False).encode()
        encoded = {'gzip': gzip.compress(raw)}
        if zstd:
            encoded['zstd'] = zstd.compress(raw)
        for encoding, data in encoded.items():
            headers = {'Content-Encoding': encoding}
            for bad in (data[:-1], data + b'extra', b'private-sentinel'):
                self.assertEqual(self.request(400, bad, headers=headers)['error'], 'invalid_compression')
        self.assertEqual(self.calls, [])
        for encoding, data in {'identity': raw, **encoded}.items():
            with self.subTest(encoding=encoding):
                self.assertEqual(self.request(200, data, headers={'Content-Encoding': encoding}), RESULT)
                self.assertEqual(self.calls[-1], dict(payload, heads=[{'layer': 0, 'head': 1, 'weight': 1.0},
                                                                     payload['heads'][1]]))

    def test_size_and_framing_before_dispatch(self):
        too_large = self.request(413, b'', headers={'Content-Length': str((32 << 20) + 1)})
        self.assertEqual(too_large['error'], 'payload_too_large')
        self.request(400, b'', headers={'Content-Length': '-1'})
        self.request(400, b'', headers={'Transfer-Encoding': 'chunked'})
        self.request(415, headers={'Content-Encoding': 'br'})
        self.request(415, headers={'Content-Type': 'text/plain'})
        bomb = b' ' * ((32 << 20) + 1)
        self.request(413, gzip.compress(bomb, compresslevel=1), headers={'Content-Encoding': 'gzip'})
        if zstd:
            self.request(413, zstd.compress(bomb), headers={'Content-Encoding': 'zstd'})
        self.assertEqual(self.calls, [])

    def test_invalid_json_and_schema_never_reach_scorer(self):
        for data in (b'\xff', b'[]', b'{', b'{"items":["x"],"items":["y"],"questions":{"q":{"probe":"p"}}}',
                     b'{"items":["\\ud800"],"questions":{"q":{"probe":"p"}}}'):
            self.request(400, data)
        self.request(400, dict(REQUEST, heads=[[0, 1]], ranker='hybrid'))
        for field, values in {
            'items': [[], [''] * 262145, [None], 'path'],
            'ranker': [None, 'unknown', 'bm25', []],
            'questions': [{}, {'q': {'probe': ' '}}, {'q': 'abc'}, {str(i): {'probe': 'p'} for i in range(33)}],
            'state': [[], {'task': False}, {'commands': 'ls'}, {'commands': [1]}],
            'model': [None], 'source': [{}], 'chat_template': [1], 'thinking': ['off'], 'file': ['/etc/passwd'],
            'heads': [[], [[0, 0], [0, 0]], [[0, 0, 0]], [[0, 1, -1]], [[40, 1]], [[1, 64]], [[True, 0]],
                      [[0, 1, float('nan')]], [[0, 1, float('inf')]], [[0, 1, 10**400]],
                      [{'layer': 0}], [[0, 1, True]]],
        }.items():
            for i, value in enumerate(values):
                with self.subTest(field=field, case=i):
                    self.request(400, {**REQUEST, field: value})
        self.assertEqual(self.calls, [])

    def test_score_failures_and_alignment(self):
        for error, status in ((ValueError, 400), (OverflowError, 413), (RuntimeError, 503), (OSError, 503)):
            def fail(req):
                raise error('private-sentinel')
            self.score = fail
            self.request(status)
        for scores in ([1], [False, 2], [1, float('nan')], [float('inf'), 0]):
            self.score = lambda req: dict(RESULT, answers={**RESULT['answers'], 'q': {'scores': scores}})
            self.request(500)
        self.score = lambda req: dict(RESULT, answers={'q': RESULT['answers']['q']})
        self.request(500)

    def test_busy_does_not_interleave_and_health_stays_available(self):
        entered, release = threading.Event(), threading.Event()

        def block(req):
            if entered.is_set():
                return RESULT
            entered.set()
            if not release.wait(5):
                raise RuntimeError('dispatch timeout')
            return RESULT

        self.score = block
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(self.request, 200)
            try:
                self.assertTrue(entered.wait(5))
                self.request(503)
                self.assertEqual(self.request(200, None, method='GET', path='/health')['status'], 'ok')
                self.assertEqual(self.calls, [REQUEST])
            finally:
                release.set()
            self.assertEqual(first.result(), RESULT)
        self.assertEqual(self.request(200), RESULT)
