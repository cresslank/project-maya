"""A published prefix is reusable only with the same model and source."""
from contextlib import closing
import errno
import hashlib
from http.client import HTTPConnection
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

if sys.platform.startswith('linux'):
    from tools.ds4.spotlight_cache import Snapshots
    from tools.ds4.spotlight_http import make_server
    from tools.ds4.spotlight_server import Scorer, Worker
    from tools.strata_tokenizer import BYTE_TO_UNICODE, Tokenizer


@unittest.skipUnless(sys.platform.startswith('linux'), 'the Spotlight worker requires Linux')
class SnapshotsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.key = hashlib.sha256(b'project').digest()
        self.model = hashlib.sha256(b'model').digest()
        self.loaded = []

    def open_cache(self, model=None):
        cache = Snapshots(self.root, 1, model or self.model)
        self.addCleanup(cache.close)
        return cache

    def receive(self, n, size, stream):
        self.loaded.append((n, stream.read(size)))

    def test_restart_replacement_and_interrupted_publication(self):
        cache = Snapshots(self.root, 1, self.model)
        try:
            cache.publish(self.key, 80, 4, io.BytesIO(b'good').read)
            committed, = self.root.iterdir()
            pending = self.root / '.spotlight.pending'
            for partial in (b'', b'MAY', committed.read_bytes()[:24]):
                pending.touch(mode=0o600)
                pending.write_bytes(partial)
                with self.assertRaises(OSError):
                    cache.publish(self.key, 85, 7, io.BytesIO(b'cut').read)
                self.assertFalse(pending.exists())
            with self.assertRaises(BlockingIOError):
                Snapshots(self.root, 1, self.model)
        finally:
            cache.close()
        cache = self.open_cache()
        self.assertTrue(cache.restore(self.key, self.receive))
        self.assertEqual(self.loaded, [(80, b'good')])
        other = hashlib.sha256(b'other').digest()
        cache.publish(other, 12, 3, io.BytesIO(b'new').read)
        self.assertFalse(cache.restore(self.key, self.receive))
        self.assertTrue(cache.restore(other, self.receive))
        self.assertEqual(self.loaded, [(80, b'good'), (12, b'new')])

    def test_reject_wrong_model_and_corrupt_slot_before_loading(self):
        cache = Snapshots(self.root, 1, self.model)
        try:
            cache.publish(self.key, 64, 4, io.BytesIO(b'data').read)
        finally:
            cache.close()
        cache = Snapshots(self.root, 1, hashlib.sha256(b'repacked').digest())
        try:
            self.assertFalse(cache.restore(self.key, self.receive))
        finally:
            cache.close()
        cache = self.open_cache()
        path, = self.root.iterdir()
        raw = bytearray(path.read_bytes())
        raw[-33] ^= 1
        path.write_bytes(raw)
        self.assertFalse(cache.restore(self.key, self.receive))
        path.write_bytes(raw[:16])
        self.assertFalse(cache.restore(self.key, self.receive))
        self.assertEqual(self.loaded, [])

    def test_reject_symlink_and_nonprivate_directory(self):
        cache = self.open_cache()
        cache.publish(self.key, 7, 3, io.BytesIO(b'old').read)
        path, = self.root.iterdir()
        target = self.root / 'unrelated'
        path.write_bytes(b'unrelated')
        with self.assertRaises(OSError):
            cache.publish(self.key, 7, 3, io.BytesIO(b'new').read)
        self.assertEqual(path.read_bytes(), b'unrelated')
        path.rename(target)
        original = target.read_bytes()
        path.symlink_to(target)
        with self.assertRaises(ValueError):
            cache.publish(self.key, 7, 3, io.BytesIO(b'new').read)
        with self.assertRaises(ValueError):
            cache.restore(self.key, self.receive)
        self.assertEqual(original, target.read_bytes())
        self.assertTrue(path.is_symlink())
        public = self.root / 'public'
        public.mkdir()
        os.chmod(public, 0o755)
        with self.assertRaises(ValueError):
            Snapshots(public, 1, self.model)

    def test_staging_replaced_during_write_is_neither_committed_nor_deleted(self):
        cache = self.open_cache()
        cache.publish(self.key, 7, 3, io.BytesIO(b'old').read)
        tmp = self.root / '.spotlight.pending'

        def swap(size):
            tmp.rename(self.root / 'moved')
            tmp.write_bytes(b'unrelated')
            return b'new'

        with self.assertRaises(ValueError):
            cache.publish(self.key, 7, 3, swap)
        self.assertEqual(tmp.read_bytes(), b'unrelated')
        self.assertTrue(cache.restore(self.key, self.receive))
        self.assertEqual(self.loaded, [(7, b'old')])


# A pipe peer in place of the GPU executable. The snapshot spans multiple
# blocks and exceeds the OS pipe capacity, so an unread tail breaks the next RPC.
PEER = """
import struct, sys
read, write = sys.stdin.buffer.read, sys.stdout.buffer.write
write(b'RDY1')
previous = b''
while op := read(4):
    if op == b'SCR1':
        n, count = struct.unpack('<II', read(8))
        read(40 * 64 * 4)
        prefix = read(n * 4)
        for _ in range(count):
            skip, length = struct.unpack('<II', read(8))
            read((skip + length) * 4)
        write(struct.pack('<4sI', b'OKAY', n if prefix == previous else 0))
        previous = prefix
        write((bytes((n - 1) * 4) + struct.pack('<f', 1)) * count)
    elif op == b'SAV1':
        size = 2 * 1024 * 1024 + 13
        write(struct.pack('<4sIQ', b'OKAY', n, size))
        if sys.argv[1] == 'truncate':
            write(b'cut')
            break
        write(b'x' * size)
    else:
        raise RuntimeError('misaligned request')
"""


@unittest.skipUnless(sys.platform.startswith('linux'), 'the Spotlight worker requires Linux')
class ScoringWithSnapshots(unittest.TestCase):
    def start(self, mode='complete'):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.cache = Snapshots(self.root, 1, bytes(32))
        self.addCleanup(self.cache.close)
        worker = Worker([sys.executable, '-I', '-u', '-c', PEER, mode], {}, 10)
        self.addCleanup(worker.close)
        tokens = [BYTE_TO_UNICODE[i] for i in range(256)]
        tok = Tokenizer(tokens, [], [1] * 256, pre='deepseek3', special_ids={'bos': 0})
        score = Scorer(worker, tok, (bytes(40 * 64 * 4), 1, 0), 512, self.cache)
        self.server = make_server(0, score, worker.ready)
        thread = threading.Thread(target=self.server.serve_forever, args=(0.02,))
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        return worker

    def query(self, status=200, **fields):
        body = {'chat_template': False, 'items': ['a', 'b'], 'questions': {'q': {'probe': 'which?'}}, **fields}
        with closing(HTTPConnection(*self.server.server_address, timeout=5)) as client:
            client.request('POST', '/v1/spotlight', json.dumps(body), {'Content-Type': 'application/json'})
            response = client.getresponse()
            result = json.load(response)
            self.assertEqual(response.status, status, result)
            if status == 200 and not fields:
                a, b = result['answers']['q']['scores']
                self.assertEqual(a, 0.5)
                self.assertGreater(b, a)
            return result

    def test_hybrid_keeps_question_alignment_and_shares_the_raw_prefix(self):
        self.start()
        probes = {'first': {'probe': 'a'}, 'second': {'probe': 'b'}}
        fused = self.query(ranker='hybrid', questions=probes)
        raw = self.query(ranker='spotlight', questions=probes)
        self.assertEqual(raw['usage']['cached_tokens'], fused['usage']['prefix_tokens'])
        a, b = fused['answers']['first']['scores']
        self.assertGreater(a, b)
        for result in [fused['answers']['second'], raw['answers']['first'], raw['answers']['second']]:
            a, b = result['scores']
            self.assertGreater(b, a)

    def test_full_disk_mid_frame_preserves_scores_prefix_and_retry(self):
        self.start()

        def full(key, count, size, read):
            read(12345)
            raise OSError(errno.ENOSPC, 'disk full')

        with patch.object(self.cache, 'publish', full):
            cold = self.query()
        warm = self.query()
        self.assertEqual(warm['answers'], cold['answers'])
        self.assertEqual(warm['usage']['cached_tokens'], cold['usage']['prefix_tokens'])

        def receive(n, size, f):
            self.assertEqual(f.read(1), b'x')

        self.assertTrue(self.cache.restore(hashlib.sha256(b'').digest(), receive))

    def test_sync_error_after_frame_does_not_consume_next_response(self):
        self.start()
        with patch('tools.ds4.spotlight_cache.os.fsync', side_effect=OSError(errno.EIO, 'sync')):
            first = self.query()
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertEqual(self.query()['answers'], first['answers'])

    def test_unsafe_slot_falls_back_without_replacing_link(self):
        self.start()
        target = self.root / 'unrelated'
        target.write_bytes(b'keep')
        slot = self.root / 'spotlight-00.kv'
        slot.symlink_to(target)
        self.assertEqual(self.query()['usage']['cached_tokens'], 0)
        self.assertGreater(self.query()['usage']['cached_tokens'], 0)
        self.assertTrue(slot.is_symlink())
        self.assertEqual(target.read_bytes(), b'keep')

    def test_truncated_frame_during_drain_is_fatal(self):
        worker = self.start('truncate')
        with patch.object(self.cache, 'publish', side_effect=OSError(errno.ENOSPC, 'disk full')):
            self.query(503)
        worker.process.wait(timeout=5)
        self.assertFalse(worker.ready())
