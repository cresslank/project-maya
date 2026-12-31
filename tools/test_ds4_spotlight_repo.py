"""Repository search contracts, using an isolated HTTP scoring peer."""
from pathlib import Path
import tempfile
import threading
import unittest

from tools.ds4.spotlight_http import make_server
from tools.ds4.spotlight_repo import query


class RepositorySearch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = []

    def add(self, name, text):
        path = Path(name)
        (self.root / path).write_text(text, encoding='utf-8')
        self.paths.append(path)

    def peer(self, score):
        server = make_server(0, score, lambda: True)
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        return server.server_port

    def test_default_line_search_still_works_with_a_pre_hybrid_server(self):
        self.add('a.py', 'first\nsecond')

        def legacy(req):
            if req.keys() - {'source', 'questions', 'items'}:
                raise ValueError('unsupported request')
            return {'answers': {'0': {'scores': [1, 0.1, 0.7]}}, 'usage': {'input_tokens': 12}}

        result = query(self.root, self.paths, ['target'], 1, self.peer(legacy))
        self.assertEqual(result['answers'][0]['ranking'][0]['text'], 'second')

    def test_local_identifier_and_source_coordinates(self):
        self.add('a.py', 'def http_reader(): pass')
        self.add('b.py', '\n' + 'x' * 1024 + ' HTTPReader()\n')
        result = query(self.root, self.paths, ['HTTPReader', 'reader', 'missing'], 2, 0, 'bm25')
        exact, component, miss = [a['ranking'] for a in result['answers']]
        self.assertEqual(exact[0]['path'], 'b.py')
        self.assertEqual((exact[0]['line'], exact[0]['column'], exact[0]['end_line']), (2, 1025, 2))
        self.assertEqual(exact[0]['text'], ' HTTPReader()')
        self.assertEqual({r['path'] for r in component}, {'a.py', 'b.py'})
        self.assertEqual(miss, [])
        self.assertEqual(result['usage']['input_tokens'], 0)

    def test_rerank_ties_preserve_query_order_and_omit_unrelated_files(self):
        self.add('z.py', 'unrelated secret')
        self.add('b.py', 'connect retry')
        self.add('a.py', 'retry connect')
        self.add('c.py', 'timeout callback')
        received = []

        def score(req):
            received.append(req['items'])
            answers = {k: {'scores': [float(item.startswith('b.py')) for item in req['items']]}
                       for k in req['questions']}
            return {'answers': answers, 'usage': {'input_tokens': 20, 'prefix_tokens': 12, 'cached_tokens': 0}}

        port = self.peer(score)
        result = query(self.root, self.paths, ['retry', 'timeout', 'connect', 'absent'], 2, port, 'hybrid', 2)
        self.assertEqual([[h['path'] for h in a['ranking']] for a in result['answers']],
                         [['b.py', 'a.py'], ['c.py'], ['b.py', 'a.py'], []])
        self.assertEqual(len(received), 2)
        self.assertTrue(all(len(batch) <= 2 for batch in received))
        self.assertNotIn('secret', str(received))
        self.assertEqual(result['usage']['input_tokens'], 40)

    def test_exact_identifier_beats_unrelated_attention_and_responds_to_edits(self):
        self.add('a.py', 'def reload_catalog(): pass')
        self.add('b.py', 'other')

        def score(req):
            return {'answers': {k: {'scores': [0.1, 0.9]} for k in req['questions']},
                    'usage': {'input_tokens': 12, 'prefix_tokens': 7, 'cached_tokens': 0}}

        port = self.peer(score)

        def first():
            answers = query(self.root, self.paths, ['reload_catalog'], 1, port, 'hybrid')['answers']
            return answers[0]['ranking'][0]['path']

        self.assertEqual(first(), 'a.py')
        (self.root / 'a.py').write_text('other')
        self.assertEqual(first(), 'b.py')  # semantic-only when the entire set fits

    def test_bad_limits_and_escape_rejected_before_ranking(self):
        self.add('a.py', 'needle')
        for paths, probes, limit in [([Path('../escape')], ['test'], 2), (self.paths, [' '], 2),
                                     (self.paths, ['test'], 1), (self.paths, ['test'], 513)]:
            with self.subTest(paths=paths, probes=probes, limit=limit), self.assertRaises(ValueError):
                query(self.root, paths, probes, 2, 0, 'hybrid', limit)
