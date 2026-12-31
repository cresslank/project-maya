"""Lexical retrieval and Spotlight fusion. Scores stay in input item order."""
from collections import Counter
import math
import re


_WORD = re.compile(r'\w+')
_BOUNDARY = re.compile(r'_+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')


def _terms(text):
    for match in _WORD.finditer(text):
        word = match[0].strip('_')
        if not word:
            continue
        # Keep complete identifiers as well as components: a query for
        # readSlot can match read_slot without losing the exact spelling.
        yield word.casefold()
        if '_' in word or not (word.islower() or word.isupper()):
            parts = _BOUNDARY.split(word)
            if len(parts) > 1:
                for part in parts:
                    yield part.casefold()


def bm25(items, probes):
    """Scan once for a query batch. Retain postings only for terms in the probes."""
    queries = [list(dict.fromkeys(_terms(probe))) for probe in probes]
    postings = {term: [] for query in queries for term in query}
    lengths = []
    for i, text in enumerate(items):
        counts = Counter(_terms(text))
        lengths.append(counts.total())
        for term, frequency in counts.items():
            if term in postings:
                postings[term].append((i, frequency))
    n = len(lengths)
    average = sum(lengths) / n if n else 0
    for query in queries:
        scores = [0.0] * n
        for term in query:
            hits = postings[term]
            idf = math.log((n + 1) / (len(hits) + 0.5))
            for i, count in hits:
                norm = 1.2 * (0.25 + 0.75 * lengths[i] / average)
                scores[i] += idf * count * 2.2 / (count + norm)
        yield scores


def hybrid(lexical, semantic):
    """Keep BM25 margins; use a bounded reciprocal-rank bonus to resolve close calls."""
    if len(lexical) != len(semantic):
        raise ValueError('misaligned ranking inputs')
    peak = max(lexical, default=0)
    if not peak:
        return semantic
    # Attention is calibrated for the head rather than the current corpus.
    # Give ties the same rank; a constant score supplies no evidence.
    floor = min(semantic)
    scores = [value / peak for value in lexical]
    if floor == max(semantic):
        return scores
    previous = None
    for rank, i in enumerate(sorted(range(len(scores)), key=semantic.__getitem__, reverse=True)):
        if semantic[i] != previous:
            previous = semantic[i]
            bonus = 10 / (10 + rank) if previous > floor else 0.0
        scores[i] = (2 * scores[i] + bonus) / 3
    return scores
