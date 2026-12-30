"""A published prefix is reusable only with the same model and source."""
import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest

if sys.platform.startswith('linux'):
    from tools.ds4.spotlight_cache import Snapshots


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
