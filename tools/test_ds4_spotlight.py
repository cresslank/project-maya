"""A code token's attention must stay with the source bytes it covers."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from tools.ds4.spotlight import (ROW, accumulate, attribution, calibrated, pack_stencil,
                                 pool_trace, prepare, read_layer, score, source_text)
from tools.strata_tokenizer import BYTE_TO_UNICODE, Tokenizer


def single(source, lengths):
    return {"source": source, "files": [{"path": "a.py", "chars": len(source)}], "lengths": lengths}


class LineAttribution(unittest.TestCase):
    def test_split_codepoint_and_shared_line_breaks(self):
        # The two bytes of é fall in different tokens. The second token
        # also includes CRLF, a blank line, and one byte on the final line.
        lines, ptr, line, weights = attribution(single('é\r\n\nx=0', [1, 5, 2]))
        self.assertEqual(lines, [('a.py', 1, 'é'), ('a.py', 2, ''), ('a.py', 3, 'x=0')])
        np.testing.assert_array_equal(ptr, [0, 1, 4, 5])
        np.testing.assert_array_equal(line, [0, 0, 1, 2, 2])
        np.testing.assert_allclose(weights, [1, .6, .2, .2, 1])

    def test_truncated_or_empty_token_is_not_ranked(self):
        for lengths in ([1, 1], [0, 3], [-1, 4]):
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                attribution(single('abc', lengths))

    def test_compressed_mass_split_before_line_pooling(self):
        # Group [2,3] straddles lines. [0,1] includes BOS and [4,5] includes
        # the separator; their non-source halves must not be redistributed.
        _, *mapping = attribution(single('a\nbc', [1] * 4))
        rows = np.zeros(2, ROW)
        rows['position'] = -1
        rows['position'][:, 0] = 2
        rows['prob'][:, 0, 0] = [.1, .2]
        rows['position'][0, 128:131] = [0, 2, 4]
        rows['prob'][0, 0, 128:131] = [.2, .4, .2]
        weights = np.zeros(64)
        weights[0] = 1
        for ratio, expected, pooled in [(2, [.05, .25, .1, .05], [.7, .45]),
                                        (0, [0, .15, 0, 0], [.35, 0]),
                                        (1, [0, .35, 0, .1], [.85, .3])]:
            with self.subTest(ratio=ratio):
                evidence, tokens = np.zeros(2), np.zeros(4)
                accumulate(rows, ratio, weights, mapping, evidence, tokens)
                np.testing.assert_allclose(tokens, expected)
                np.testing.assert_allclose(np.expm1(evidence), pooled)

    def test_short_trace_linear_includes_compressed_keys_but_peak_does_not(self):
        meta = dict(single("a\nb", [1, 1, 1]), ids=list(range(7)), query_start=5)
        weights = np.zeros((3, 64), dtype=np.float32)
        weights[2, :2] = [2, 3]
        rows = np.zeros(2, ROW)
        rows["position"] = -1
        for i in range(2):
            rows["position"][i, :6+i] = np.arange(6+i)
        with TemporaryDirectory() as directory:
            trace = Path(directory)
            for layer in (0, 1):
                rows.tofile(trace / f"{layer}.sparse")
            rows["position"][:, 128:131] = [0, 2, 4]
            rows["prob"][0, 0, 129] = .4  # positions 2 and 3 split across lines
            rows["prob"][1, 0, 1] = .2
            rows["prob"][0, 1, 3] = .2
            rows.tofile(trace / "2.sparse")
            _, mass, tokens = pool_trace(trace, meta, weights, "linear", show_tokens=True)
            np.testing.assert_allclose([t["weighted_mean_attention"] for t in tokens], [.2, .2, .5])
            np.testing.assert_allclose(mass, [.4, .5])
            np.testing.assert_allclose(calibrated(mass, 2, -1), [1 / (1 + np.exp(.2)), .5])
            _, peak, _ = pool_trace(trace, meta, weights, "peak")
            np.testing.assert_allclose(peak, np.log1p(.3) * np.array([2, 3]))

    def test_invalid_positions_and_mass_are_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / '2.sparse'
            rows = np.zeros(1, ROW)
            rows['position'] = -1
            rows['position'][0, :128] = np.arange(2, 130)
            rows['position'][0, 128:193] = np.arange(0, 130, 2)
            rows['prob'][0, 0, 128] = .5
            rows.tofile(path)
            np.testing.assert_array_equal(read_layer(path, 129, 130, 2), rows)
            for field, index, value in [('position', (0, 0), 1), ('position', (0, 128), 3),
                                        ('position', (0, 128), 130), ('position', (0, 129), 0),
                                        ('position', (0, 129), -1), ('prob', (0, 0, 0), .6),
                                        ('prob', (0, 0, 193), .01),
                                        ('prob', (0, 1, 1), np.nan), ('prob', (0, 1, 2), -.01)]:
                with self.subTest(field=field, index=index, value=value), self.assertRaises(ValueError):
                    broken = rows.copy()
                    broken[field][index] = value
                    broken.tofile(path)
                    read_layer(path, 129, 130, 2)

    def test_file_boundaries_and_prompt_binding(self):
        with TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            tok = base / 'tokenizer'
            tok.mkdir()
            vocab = {ch: i for i, ch in BYTE_TO_UNICODE.items()}
            vocab['aa'] = 256
            (tok / 'vocab.json').write_text(json.dumps(vocab), encoding='utf-8')
            (tok / 'merges.txt').write_text('a a', encoding='ascii')
            (tok / 'tokenizer.json').write_text('{"pre":"deepseek3","special_ids":{"bos":0}}')
            a, b = base / 'src' / 'a.py', base / 'b.py'
            a.parent.mkdir()
            a.write_bytes(b'a\r\n' * 22000)
            b.write_bytes('é'.encode())
            probe = base / 'run'
            args = SimpleNamespace(pack=base, code=[a, b], query='find', out=probe, probe=probe)
            summary = prepare(args)
            self.assertGreater(summary['source_tokens'], 65536)
            prompt = probe / 'prompt.json'
            meta = json.loads(prompt.read_bytes())
            lines, _, _, fraction = attribution(meta)
            self.assertEqual(lines[0], ('src/a.py', 1, 'a'))
            self.assertEqual(lines[-1], ('b.py', 1, 'é'))
            self.assertEqual(len(lines), 22001)
            self.assertEqual(fraction.sum(), 66002)  # Neither synthetic header was counted.
            (probe / 'trace').mkdir()
            complete = probe / 'trace' / 'complete.txt'
            request = (probe / 'request.txt').read_text()
            complete.write_text(request.replace(' 0 ', ' 1 ', 1))
            with self.assertRaisesRegex(ValueError, 'does not match'):
                score(args)
            complete.write_text(request)
            prompt.write_bytes(prompt.read_bytes().replace(b'find', b'lost'))
            with self.assertRaisesRegex(ValueError, 'metadata changed'):
                score(args)
            if os.name == "posix":
                other = base / 'other'
                (other / 'sub').mkdir(parents=True)
                (other / 'b.py').write_text('different file')
                (base / 'link').symlink_to(other / 'sub')
                (base / 'alias.py').symlink_to(b)
                args.out = base / 'ambiguous'
                for path in (base / 'link' / '..' / 'b.py', a.parent / '..' / 'alias.py'):
                    args.code = [path]
                    with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'symlink'):
                        prepare(args)

    def test_untrusted_source(self):
        with TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            file = base / 'binary'
            file.write_bytes(b'abc\x00')
            for path in (base, file):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    source_text(path, 100)
            file.write_bytes(b'abc\xff')
            with self.assertRaises(UnicodeDecodeError):
                source_text(file, 100)


class StencilPacking(unittest.TestCase):
    def setUp(self):
        lf = BYTE_TO_UNICODE[10]
        tokens = [BYTE_TO_UNICODE[i] for i in range(256)] + [lf * 2, lf * 4, "<｜User｜>", "<think>"]
        self.tok = Tokenizer(tokens, [f"{lf} {lf}", f"{lf*2} {lf*2}"], [1]*258 + [3, 4],
                             pre="deepseek3", special_ids={"bos": 0})

    def test_item_intersections_and_independent_question_tails(self):
        items = ["é\n", "", "\nα", "<think>"]
        state = {"task": "find", "said": "a", "commands": ["b", "c"], "intent": "inspect"}
        probes = ["why", "<think>"]
        prefix, tails, project = pack_stencil(self.tok, state, "src", items, probes, 512)
        self.assertEqual(prefix[:2], [0, 258])
        self.assertNotIn(259, prefix)
        self.assertEqual(self.tok.decode(prefix[2:]),
                         "[Task]\nfind\n\n[Said]\na\n\n[Intent]\ninspect\n\n[Commands]\nb\nc\n\n"
                         "[Source]\nsrc\n\n[Items]\n" + "\n".join(items))
        self.assertEqual(len(tails), 2)
        for probe, (skip, ids) in zip(probes, tails):
            self.assertNotIn(259, ids)
            self.assertEqual(self.tok.decode(ids[:skip]), "\n\n[Question]\n")
            self.assertEqual(self.tok.decode(ids[skip:]), probe)
        # Each two-byte code point spans two tokens. Of one four-LF token,
        # only its first and last bytes belong to items.
        np.testing.assert_allclose(project(np.ones(len(prefix))), [2.25, 0, 2.25, 7])
        mass = np.zeros(len(prefix))
        mass[[0, prefix.index(257), -1]] = [1, .8, .1]
        np.testing.assert_allclose(project(mass), [.2, 0, .2, .1])
        with self.assertRaises(ValueError):
            project(np.zeros(len(prefix) - 1))

    def test_blank_items_and_probe_limits(self):
        def pack(probes, limit=512, state=None):
            return pack_stencil(self.tok, {} if state is None else state, "", [""], probes, limit, False)

        probes = ["x", "é" * 64]
        prefix, tails, project = pack(probes)
        self.assertEqual(self.tok.decode(prefix[1:]), "[Items]\n")
        np.testing.assert_array_equal(project(np.ones(len(prefix))), [0])
        skip, ids = tails[-1]
        self.assertEqual(len(ids) - skip, 128)
        limit = len(prefix) + len(ids)
        self.assertEqual(pack(probes, limit)[:2], (prefix, tails))
        with self.assertRaises(ValueError):
            pack(probes, limit - 1)
        for invalid in ([], [" "], ["é" * 64 + "x"], ["\ud800"], ["x", 2], "query"):
            with self.subTest(probes=invalid), self.assertRaises(ValueError):
                pack(invalid)
        for invalid in ({"commands": "ls"}, {"task": 5}, {"extra": ""}):
            with self.subTest(state=invalid), self.assertRaises(ValueError):
                pack(probes, state=invalid)
