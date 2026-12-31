#!/usr/bin/env python3
"""Rank source lines or search repository passages with BM25 and optional Spotlight reranking."""
import argparse
import hashlib
import heapq
import http.client
import json
from pathlib import Path
import sys

if __package__:
    from . import spotlight_rank
    from .spotlight import source_text
else:
    import spotlight_rank
    from spotlight import source_text


LIMIT = 32 << 20
PASSAGE = 1024


def _files(root, paths):
    root = root.resolve(strict=True)
    for path in sorted(set(paths)):
        if path.is_absolute() or '..' in path.parts:
            raise ValueError(f'expected a repository-relative path without ..: {path}')
        yield root / path, path.as_posix()


def items_for(root, paths):
    """Read the current contents on each query. Never follow a link out of the tree."""
    items, locations = [], []
    budget = LIMIT
    for path, name in _files(root, paths):
        text = source_text(path, budget)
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


def _score(port, key, items, probes, ranker):
    questions = {str(i): {'probe': probe} for i, probe in enumerate(probes)}
    request = dict(items=items, source=key, questions=questions)
    if ranker is not None:  # Older resident servers reject unknown fields.
        request['ranker'] = ranker
    body = json.dumps(request, ensure_ascii=False).encode()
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
    for i in questions:
        scores = result['answers'][i]['scores']
        if len(scores) != len(items) or not all(type(s) in (float, int) and 0 <= s <= 1 for s in scores):
            raise ValueError('invalid Spotlight item scores')
    return result


def _passages(root, paths):
    # Keep only selected snippets on the wire, even when the repository is
    # larger than the model context or the HTTP request limit.
    for path, name in _files(root, paths):
        lines = []
        size = 0
        for number, line in enumerate(source_text(path, LIMIT).splitlines(), 1):
            if lines and size + len(line) > PASSAGE:
                yield name, start, 1, '\n'.join(lines)
                lines, size = [], 0
            if len(line) > PASSAGE:
                for offset in range(0, len(line), PASSAGE):
                    piece = line[offset:offset + PASSAGE]
                    if piece.strip():
                        yield name, number, offset + 1, piece
                continue
            if not lines:
                if not line.strip():
                    continue
                start = number
            lines.append(line)
            size += len(line) + 1
        if lines:
            yield name, start, 1, '\n'.join(lines)


def _search(root, paths, probes, top_k, port, key, ranker, candidates):
    passages = list(_passages(root, paths))
    if not passages:
        raise ValueError('no nonblank source lines')
    items = (name + '\n' + text for name, _, _, text in passages)
    usage = {'input_tokens': 0, 'prefix_tokens': 0, 'cached_tokens': 0}
    answers = [{'query': probe, 'ranking': []} for probe in probes]
    groups = {}
    for index, scores in enumerate(spotlight_rank.bm25(items, probes)):
        # Keep the model's input order independent of query-term ordering.
        # Small corpora can use semantic retrieval even without literal matches.
        if ranker == 'hybrid' and len(scores) <= candidates:
            selected = list(range(len(scores)))
        else:
            limit = candidates if ranker == 'hybrid' else top_k
            selected = heapq.nlargest(limit, (i for i, s in enumerate(scores) if s > 0), key=scores.__getitem__)
            selected.sort()
        if selected:
            groups.setdefault(tuple(selected), []).append((index, [scores[i] for i in selected]))

    # Identical shortlists share a single prefill, including all queries on
    # small repositories. A different shortlist cannot affect another query.
    for selected, group in groups.items():
        if ranker == 'hybrid':
            batch = [passages[i][0] + '\n' + passages[i][3] for i in selected]
            response = _score(port, key, batch, [probes[i] for i, _ in group], 'spotlight')
            for field in usage:
                usage[field] += response['usage'][field]
        for q, (index, lexical) in enumerate(group):
            semantic = response['answers'][str(q)]['scores'] if ranker == 'hybrid' else None
            combined = spotlight_rank.hybrid(lexical, semantic) if semantic is not None else lexical
            for i in heapq.nlargest(top_k, range(len(selected)), key=combined.__getitem__):
                name, line, column, text = passages[selected[i]]
                hit = dict(path=name, line=line, column=column, end_line=line + text.count('\n'),
                           text=text, score=combined[i])
                if semantic is not None:
                    hit.update(bm25=lexical[i], spotlight=semantic[i])
                answers[index]['ranking'].append(hit)
    return {'ranker': ranker, 'usage': usage, 'answers': answers}


def query(root, paths, probes, top_k, port, ranker=None, candidates=32):
    if ranker not in (None, 'spotlight', 'bm25', 'hybrid') or not 1 <= len(probes) <= 32 or not all(p.strip() for p in probes):
        raise ValueError('provide a valid ranker and 1–32 nonblank queries')
    if top_k < 1 or (ranker == 'hybrid' and not top_k <= candidates <= 512):
        raise ValueError('hybrid requires 1 <= top-k <= candidates <= 512')
    # A stable label, never a server-side path. The worker checks actual tokens.
    key = 'repo:' + hashlib.sha256(bytes(root.resolve())).hexdigest()[:24]
    if ranker in ('bm25', 'hybrid'):
        return _search(root, paths, probes, top_k, port, key, ranker, candidates)
    items, locations = items_for(root, paths)
    result = _score(port, key, items, probes, ranker)
    answers = []
    for i, probe in enumerate(probes):
        scores = result['answers'][str(i)]['scores']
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
    parser.add_argument('--ranker', choices=('spotlight', 'bm25', 'hybrid'),
                        help='raw line scores, local lexical passages, or reranked passages (default: server line ranking)')
    parser.add_argument('--candidates', type=int, help='maximum passages to rerank per query (default 32, max 512)')
    parser.add_argument('files', nargs='+', type=Path, help='UTF-8 files relative to --repo')
    a = parser.parse_args()
    if not 0 < a.port <= 65535 or a.top_k < 1 or len(a.query) > 32:
        parser.error('invalid port, top-k or question count')
    if a.candidates is not None and a.ranker != 'hybrid':
        parser.error('--candidates requires --ranker hybrid')
    try:
        result = query(a.repo, a.files, a.query, a.top_k, a.port, a.ranker,
                       32 if a.candidates is None else a.candidates)
        print(json.dumps(result, allow_nan=False), flush=True)
    except BrokenPipeError:
        sys.stdout = None
    except (OSError, http.client.HTTPException, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
