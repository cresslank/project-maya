#!/usr/bin/env python3
"""Serve a dedicated, local DeepSeek 1214 Spotlight worker. No chat or file access over HTTP."""
import argparse
import contextlib
import hashlib
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import threading

import numpy as np

if __package__:
    from . import spotlight, spotlight_cache, spotlight_http, spotlight_rank
    from ..strata_tokenizer import Tokenizer
else:
    import spotlight
    import spotlight_cache
    import spotlight_http
    import spotlight_rank
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from strata_tokenizer import Tokenizer


def cache_warning(operation, error):
    # Do not include source labels, paths or arbitrary exception messages.
    reason = f'errno={error.errno}' if isinstance(error, OSError) and error.errno else type(error).__name__
    print(f'Spotlight: disk cache {operation} failed ({reason}); continuing in memory', file=sys.stderr)


class Worker:
    """One synchronous pipe. On interruption discard the process, never resume a partial frame."""
    def __init__(self, cmd, env, timeout):
        self.timeout = timeout
        self.process = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.send = self.process.stdin.write
        try:
            with self.transaction():
                if self.read(4) != b'RDY1':
                    raise RuntimeError('Spotlight worker did not initialize')
        except BaseException:
            self.close()
            raise

    def ready(self):
        return self.process.poll() is None

    def close(self):
        if self.ready():
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()
        with contextlib.suppress(BrokenPipeError):
            self.process.stdin.close()

    @contextlib.contextmanager
    def transaction(self):
        timer = threading.Timer(self.timeout, self.process.kill)
        timer.start()
        try:
            yield
        except BaseException:
            self.process.kill()
            raise
        finally:
            timer.cancel()
            timer.join()

    def read(self, size):
        data = self.process.stdout.read(size)
        if len(data) != size:
            raise RuntimeError('Spotlight worker closed its response pipe')
        return data

    def ack(self):
        self.process.stdin.flush()
        status = self.read(4)
        if status == b'FAIL':
            length, = struct.unpack('<I', self.read(4))
            message = self.read(min(length, 4096)).decode(errors='replace')
            print(f'Spotlight worker: {message}', file=sys.stderr)
        if status != b'OKAY':
            raise RuntimeError('Spotlight request failed')

    def load(self, count, size, stream):
        self.send(struct.pack('<4sIQ', b'LOD1', count, size))
        while size:
            data = stream.read(min(spotlight_cache.BLOCK, size))
            if not data:
                raise OSError('snapshot changed during load')
            self.send(data)
            size -= len(data)
        self.ack()

    def save(self, cache, key, prefix_size):
        try:
            cache.check_target(key)
        except (OSError, spotlight_cache.UnsafeEntry) as exc:
            cache_warning('save', exc)
            return False
        self.send(b'SAV1')
        self.ack()
        n, size = struct.unpack('<IQ', self.read(12))
        if n != prefix_size:
            raise RuntimeError('worker snapshot is not at the source boundary')
        if not 0 < size <= spotlight_cache.MAX_SLOT:
            raise RuntimeError('invalid worker snapshot size')

        # SAV1 is already in flight. Only a disk failure is recoverable, and
        # only after consuming the exact remainder of this response.
        remaining = size
        reading = False

        def read(amount):
            nonlocal remaining, reading
            reading = True
            data = self.read(amount)
            remaining -= len(data)
            reading = False
            return data

        try:
            cache.publish(key, n, size, read)
        except (OSError, spotlight_cache.UnsafeEntry) as exc:
            if reading:
                raise
            while remaining:
                read(min(remaining, spotlight_cache.BLOCK))
            cache_warning('save', exc)
            return False
        return True

    def score(self, prefix, tails, weights):
        self.send(struct.pack('<4sII', b'SCR1', len(prefix), len(tails)))
        self.send(memoryview(weights).cast('B'))
        self.send(np.asarray(prefix, dtype='<u4'))
        for skip, ids in tails:
            self.send(struct.pack('<II', skip, len(ids) - skip))
            self.send(np.asarray(ids, dtype='<u4'))
        self.ack()
        reused, = struct.unpack('<I', self.read(4))
        if reused > len(prefix):
            raise RuntimeError('worker reported an invalid reuse boundary')
        return reused


class Scorer:
    def __init__(self, worker, tokenizer, head, context, cache, ranker='spotlight'):
        self.worker = worker
        self.tokenizer = tokenizer
        self.weights, self.scale, self.bias = head
        self.context = context
        self.cache = cache
        self.ranker = ranker
        self.active = None
        self.prefix_size = 0

    def __call__(self, req):
        source = req.get('source', '')
        probes = [q['probe'] for q in req['questions'].values()]
        prefix, tails, project = spotlight.pack_stencil(
            self.tokenizer, req.get('state', {}), source, req['items'], probes,
            self.context, req.get('chat_template', True))
        weights = self.weights
        if 'heads' in req:
            # Explicit heads are a training-free control. Normalize before
            # casting to FP32 so very large input weights cannot overflow.
            weights = np.zeros((40, 64), dtype=np.float64)
            for spec in req['heads']:
                weights[spec['layer'], spec['head']] = spec['weight']
            weights /= weights.max()
            weights = (weights / weights.sum()).astype('<f4')
        key = hashlib.sha256(source.encode()).digest()
        worker = self.worker
        restored = False
        answers = {}
        with worker.transaction():
            if key != self.active:
                self.prefix_size = 0
                if self.active is not None:
                    worker.send(b'RST1')
                    worker.ack()
                if self.cache:
                    loading = False

                    def load(count, size, f):
                        nonlocal loading
                        loading = True
                        worker.load(count, size, f)
                        loading = False
                        self.prefix_size = count

                    try:
                        restored = self.cache.restore(key, load)
                    except (OSError, spotlight_cache.UnsafeEntry) as exc:
                        if loading:  # A partial LOD1 cannot be rolled back.
                            raise
                        cache_warning('restore', exc)
            reused = worker.score(prefix, tails, weights)
            for qid in req['questions']:
                mass = np.frombuffer(worker.read(len(prefix) * 4), dtype='<f4')
                sums = project(mass)
                if 'heads' in req:
                    total = sums.sum()
                    scores = sums / total if total else sums
                else:
                    scores = spotlight.calibrated(sums, self.scale, self.bias)
                answers[qid] = {'scores': scores.tolist()}
            if self.cache and (reused != len(prefix) or self.prefix_size != len(prefix)):
                saved = worker.save(self.cache, key, len(prefix))
                self.prefix_size = len(prefix) if saved else 0
            self.active = key
        if 'heads' not in req and req.get('ranker', self.ranker) == 'hybrid':
            # Fuse after completing the wire transaction. Lexical work cannot
            # change the cached prefix or leave any native frames outstanding.
            for answer, lexical in zip(answers.values(), spotlight_rank.bm25(req['items'], probes), strict=True):
                answer['scores'] = spotlight_rank.hybrid(lexical, answer['scores'])
        usage = {'input_tokens': len(prefix) + sum(len(ids) for _, ids in tails),
                 'prefix_tokens': len(prefix), 'cached_tokens': reused}
        print(f'Spotlight: questions={len(probes)} prefix={len(prefix)} reused={reused} disk={int(restored)}',
              file=sys.stderr, flush=True)
        return {'answers': answers, 'usage': usage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True, help='local maya-ds4 binary')
    parser.add_argument('--pack', type=Path, required=True, help='unmodified 1214 GGUF pack')
    parser.add_argument('--adapter', type=Path, required=True, help='pinned Spotlight adapter directory')
    parser.add_argument('--port', type=int, default=18992)
    parser.add_argument('--max-context', type=int, default=spotlight.MAX_TOKENS)
    parser.add_argument('--gpus', help='comma-separated CUDA devices (default: all visible)')
    parser.add_argument('--expert-profile', type=Path, help='read-only expert placement profile')
    parser.add_argument('--cache-dir', type=Path, help='existing private directory for opt-in persistent KV slots')
    parser.add_argument('--cache-slots', type=int, default=4, help='bounded disk slots (1-16, default 4)')
    parser.add_argument('--timeout', type=int, default=1800, help='worker startup and request deadline in seconds')
    parser.add_argument('--ranker', choices=('spotlight', 'hybrid'), default='spotlight',
                        help='default for clients without an explicit ranker, including omp')
    args = parser.parse_args()
    if not sys.platform.startswith('linux') or sys.byteorder != 'little':
        parser.error('the Spotlight worker requires little-endian Linux and CUDA')
    if not 1 <= args.port <= 65535 or not 16 <= args.max_context <= spotlight.MAX_TOKENS or args.timeout <= 0:
        parser.error('invalid port, context or timeout')
    os.umask(0o077)
    pack = args.pack.resolve(strict=True)
    engine = args.engine.resolve(strict=True)
    profile = args.expert_profile or pack / 'expert-profile.bin'
    if not args.expert_profile and not profile.is_file():
        profile = None
    if profile:
        profile = profile.resolve(strict=True)
    cmd = [str(engine), '--spotlight-worker', '--pack', str(pack), '--tp', '1', '--threads', 'on',
           '--repeatable', '--expert-profile', str(profile) if profile else 'none', '--max-context', str(args.max_context),
           '--dspark', 'none', '--suffix-draft', '0', '--vision', 'off', '--prefill-chunk', '4096', '--reserve-mib', '1500']
    if args.gpus:
        cmd.extend(['--gpus', args.gpus])
    env = {k: v for k, v in os.environ.items() if k.startswith(('CUDA_', 'DS4_', 'MAYA_DS4_', 'CUBLAS_'))}
    env.update(DS4_LANE_CAL='none', MAYA_DS4_LT_STORE='', MAYA_DS4_RESTORE_POINTS='6',
               MAYA_DS4_GRAPHS='0', DS4_PROMPT_PICK='length:256', DS4_CHUNK_MIN='1')
    env['PATH'] = os.defpath
    if 'LD_LIBRARY_PATH' in os.environ:
        env['LD_LIBRARY_PATH'] = os.environ['LD_LIBRARY_PATH']
    tokenizer = Tokenizer.from_dir(pack / 'tokenizer')
    head = spotlight.head(args.adapter)  # reject bad artifacts before acquiring the GPUs
    stop = threading.Event()
    with contextlib.ExitStack() as stack:
        cache = None
        if args.cache_dir:
            model = spotlight_cache.identity(engine, pack, profile, cmd, env)
            cache = stack.enter_context(contextlib.closing(spotlight_cache.Snapshots(args.cache_dir, args.cache_slots, model)))
        worker = stack.enter_context(contextlib.closing(Worker(cmd, env, args.timeout)))
        scorer = Scorer(worker, tokenizer, head, args.max_context, cache, args.ranker)
        server = stack.enter_context(spotlight_http.make_server(args.port, scorer, worker.ready))
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        server.timeout = 0.5
        print(f'Spotlight ready: http://127.0.0.1:{args.port}/v1/spotlight', file=sys.stderr, flush=True)
        while not stop.is_set() and worker.ready():
            server.handle_request()
        if not stop.is_set():
            raise RuntimeError('Spotlight worker exited')


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(f'Spotlight: {exc}')
