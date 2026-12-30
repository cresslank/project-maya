"""Private, bounded DS4 source snapshots. No client-supplied file names."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import struct


# Worker frames are little endian. Hash the entire native slot before asking
# the engine to deserialize it (the slot also validates its own model identity).
HEADER = struct.Struct('<8s32s32sIQ')
MAGIC = b'MAYASPK1'
MAX_SLOT = 4 << 30
PENDING = '.spotlight.pending'
BLOCK = 1 << 20


class UnsafeEntry(ValueError):
    """A runtime slot is not a private, single-link regular file."""


def _private(st):
    return st.st_uid == os.getuid() and not st.st_mode & 0o077


def identity(engine, pack, profile, args, env):
    """Bind snapshots to the actual runtime, model layout and immutable shard generations."""
    h = hashlib.sha256()
    for path in (engine, pack / 'ds4.txt', pack / 'tensors.txt', pack / 'engram.bin', profile):
        if path is not None:
            with path.open('rb') as file:
                h.update(hashlib.file_digest(file, 'sha256').digest())
    # Stat rather than reread hundreds of GiB. Repacking or replacing a
    # shard, even with a same-size file, must invalidate the previous slot.
    model_dir = next(line[10:] for line in (pack / 'ds4.txt').read_text().splitlines() if line.startswith('model_dir '))
    with (pack / 'tensors.txt').open() as f:
        for line in f:
            if line.startswith('file '):
                shard = (Path(model_dir) / line.split()[2]).resolve(strict=True)
                s = shard.stat()
                h.update(json.dumps([str(shard), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]).encode())
    h.update(json.dumps([args, env], sort_keys=True).encode())
    return h.digest()


class Snapshots:
    """Fixed, direct-mapped slots. An eviction affects speed only, never prefix matching."""
    def __init__(self, path, count, model):
        if not 1 <= count <= 16 or len(model) != 32:
            raise ValueError('invalid cache geometry')
        self.count = count
        self.model = model
        # Use a directory descriptor throughout so renaming a parent never
        # redirects publication. The owner supplies an existing private dir.
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        path = Path(path).absolute()
        fd = os.open('/', flags)
        try:
            for part in path.parts[1:]:
                if part == '..':
                    raise ValueError('use a cache path without ..')
                child = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = child
            if not _private(os.fstat(fd)):
                raise ValueError('cache directory must be user-owned and private (0700)')
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            os.close(fd)
            raise
        self.fd = fd

    def close(self):
        os.close(self.fd)

    def _name(self, key):
        return f'spotlight-{int.from_bytes(key[:4], "little") % self.count:02d}.kv'

    def _existing(self, name):
        try:
            st = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
        except FileNotFoundError:
            return False
        if not _private(st) or not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise UnsafeEntry('unsafe cache entry')
        return True

    def restore(self, key, load):
        name = self._name(key)
        if not self._existing(name):
            return False
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.fd)
        with os.fdopen(fd, 'rb') as f:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or not _private(st) or st.st_nlink != 1:
                raise UnsafeEntry('unsafe cache file')
            header = f.read(HEADER.size)
            if len(header) != HEADER.size:
                return False
            magic, model, stored, n, size = HEADER.unpack(header)
            if (magic, model, stored) != (MAGIC, self.model, key) or not 2 <= n < 1048576:
                return False
            if not 0 < size <= MAX_SLOT or st.st_size != HEADER.size + size + 32:
                return False
            h = hashlib.sha256(header)
            left = size
            while left:
                chunk = f.read(min(BLOCK, left))
                if not chunk:
                    return False
                h.update(chunk)
                left -= len(chunk)
            if h.digest() != f.read(32):
                return False
            f.seek(HEADER.size)
            load(n, size, f)
            return True

    def _owned(self, name):
        if not self._existing(name):
            return False
        old = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.fd)
        with os.fdopen(old, 'rb') as f:
            st = os.fstat(old)
            # A crash between O_EXCL and the first buffered write leaves an
            # empty staging file. Only this reserved name may have a partial magic.
            magic = f.read(len(MAGIC))
            known = MAGIC.startswith(magic) if name == PENDING else magic == MAGIC
            if (not _private(st) or not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or not known or
                    not os.path.samestat(st, os.stat(name, dir_fd=self.fd, follow_symlinks=False))):
                raise OSError('refusing to overwrite an unknown cache file')
        return True

    def check_target(self, key):
        """Reject unsafe slots before asking the engine to serialize a prefix."""
        self._owned(self._name(key))
        self._owned(PENDING)

    def publish(self, key, n, size, read):
        if not 2 <= n < 1048576 or not 0 < size <= MAX_SLOT:
            raise ValueError('invalid native snapshot dimensions')
        name = self._name(key)
        # One writer owns the directory lock. A crash may leave at most
        # one incomplete slot; never read it as a committed snapshot.
        tmp = PENDING
        if self._owned(tmp):
            os.unlink(tmp, dir_fd=self.fd)
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=self.fd)
        staged = None
        try:
            with os.fdopen(fd, 'wb') as f:
                staged = os.fstat(fd)
                header = HEADER.pack(MAGIC, self.model, key, n, size)
                f.write(header)
                h = hashlib.sha256(header)
                while size:
                    chunk = read(min(BLOCK, size))
                    if not chunk or len(chunk) > size:
                        raise OSError('incomplete Spotlight snapshot')
                    f.write(chunk)
                    h.update(chunk)
                    size -= len(chunk)
                f.write(h.digest())
                f.flush()
                os.fsync(f.fileno())
            # Serialization can take seconds. Never commit a staging file
            # that was swapped out, or overwrite an unrelated destination.
            current = os.stat(tmp, dir_fd=self.fd, follow_symlinks=False)
            if not os.path.samestat(staged, current) or not _private(current) or current.st_nlink != 1:
                raise UnsafeEntry('cache staging file changed')
            self._owned(name)
            os.replace(tmp, name, src_dir_fd=self.fd, dst_dir_fd=self.fd)
        except BaseException:
            # Preserve the original failure, especially a broken native pipe.
            with contextlib.suppress(OSError):
                if staged and os.path.samestat(staged, os.stat(tmp, dir_fd=self.fd, follow_symlinks=False)):
                    os.unlink(tmp, dir_fd=self.fd)
            raise
        os.fsync(self.fd)
