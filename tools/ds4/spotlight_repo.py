#!/usr/bin/env python3
"""Rank lines of an explicit repository file set through a local Spotlight worker."""
import argparse
import hashlib
import heapq
import http.client
import json
from pathlib import Path
import sys

if __package__:
    from .spotlight import source_text
else:
    from spotlight import source_text


LIMIT = 32 << 20


def items_for(root, paths):
    """Read the current contents on each query. Never follow a link out of the tree."""
    root = root.resolve(strict=True)
    items, locations = [], []
    budget = LIMIT
    for path in sorted(set(paths)):
        if path.is_absolute() or '..' in path.parts:
            raise ValueError(f'expected a repository-relative path without ..: {path}')
        text = source_text(root / path, budget)
        name = path.as_posix()
        budget -= len(text.encode()) + len(name.encode())
        if budget < 0:
            raise ValueError('source exceeds the 32 MiB request budget')
        items.append('File: ' + json.dumps(name, ensure_ascii=False))
        locations.append(None)
        for number, line in enumerate(text.splitlines(), 1):
            items.append(line)
            locations.append((name, number) if line.strip() else None)
            if len(items) > 262144:
                raise ValueError('too many source lines; select fewer files')
    if not any(locations):
        raise ValueError('no nonblank source lines')
    return items, locations


def query(root, paths, probes, top_k, port):
    items, locations = items_for(root, paths)
    # Stable label, never a server-side path. The native worker checks actual
    # token equality, so adding, removing, or modifying files cannot reuse a stale suffix.
    key = 'repo:' + hashlib.sha256(bytes(root.resolve())).hexdigest()[:24]
    questions = {str(i): {'probe': probe} for i, probe in enumerate(probes)}
    body = json.dumps(dict(items=items, source=key, questions=questions), ensure_ascii=False).encode()
    if len(body) > LIMIT:
        raise ValueError('request exceeds 32 MiB; select fewer files')
    client = http.client.HTTPConnection('127.0.0.1', port, timeout=1800)
    try:
        client.request('POST', '/v1/spotlight', body, {'Content-Type': 'application/json'})
        response = client.getresponse()
        if response.status != 200:
            raise ValueError(f'Spotlight HTTP {response.status}: {response.reason}')
        result = json.load(response)
    finally:
        client.close()
    answers = []
    for i, probe in enumerate(probes):
        scores = result['answers'][str(i)]['scores']
        if len(scores) != len(items):
            raise ValueError('Spotlight returned the wrong item count')
        best = heapq.nlargest(top_k, (j for j, loc in enumerate(locations) if loc), key=scores.__getitem__)
        answers.append({'query': probe, 'ranking': [dict(path=locations[j][0], line=locations[j][1],
                                                         text=items[j], score=scores[j]) for j in best]})
    return {'usage': result['usage'], 'answers': answers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--query', action='append', required=True, help='repeat up to 32 times')
    parser.add_argument('--port', type=int, default=18992)
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('files', nargs='+', type=Path, help='UTF-8 files relative to --repo')
    a = parser.parse_args()
    if not 0 < a.port <= 65535 or a.top_k < 1 or len(a.query) > 32:
        parser.error('invalid port, top-k or question count')
    try:
        print(json.dumps(query(a.repo, a.files, a.query, a.top_k, a.port), allow_nan=False), flush=True)
    except BrokenPipeError:
        sys.stdout = None
    except (OSError, http.client.HTTPException, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
