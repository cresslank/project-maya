"""Experimental local code localization for maya-ds4 (numpy, regex).

    python tools/ds4/spotlight.py prepare --pack PACK --code FILE [--code FILE ...] --query TEXT --out RUN
    MAYA_DS4_SPOTLIGHT=RUN maya-ds4 --pack PACK --ids @RUN/ids.txt --n 0 \
        --tp 1 --threads on --vision off --dspark none --suffix-draft 0
    python tools/ds4/spotlight.py score --probe RUN --adapter SNAPSHOT [--top-k N] [--uniform]

The c56a64fbef7d73dc961aef2a314d0d6732cbcd1c card for
BlivionIaG/DeepSeek-V4.1-Flash-1214-Spotlight describes a linear head with Platt
calibration. Its config names mean_max_sum_log but does not define pooling axes,
order, prompt format or normalization. We sum attention over each line,
then take log1p(mean + max) across query tokens, separately for each head.
These scores are ranking heuristics, NOT calibrated hix2 probabilities.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
from pathlib import Path
import stat
import sys

import numpy as np

HEAD = "6e5657458b9ad079da1f9db7a3293e07bde20fe02f80315ea15ea137f94cb155"
CONFIG = "ac56e7d58d27f9a63b7a6dbf9ce3102bc0e56421f19f57f18ead7441e9d68a85"
MAX_TOKENS = 1048576
WINDOW = 128
ROW = np.dtype([("position", "<i4", 640), ("prob", "<f4", (64, 640))])


def pinned(path, size, digest):
    with path.open("rb") as f:
        data = f.read(size + 1)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"not the pinned 1214 Spotlight artifact: {path}")
    return data


def head(adapter):
    pinned(adapter / "adapter_config.json", 1045, CONFIG)
    data = pinned(adapter / "spotlight_head.safetensors", 21032, HEAD)
    offset = 8 + int.from_bytes(data[:8], "little")
    header = json.loads(data[8:offset])

    def tensor(name):
        desc = header[name]
        a, b = desc["data_offsets"]
        return np.frombuffer(data, "<f4", (b - a) // 4, offset + a).reshape(desc["shape"])

    # All temperatures in this exact artifact are 1. The saved affine bias is
    # -1.610479, not the config's standalone Platt bias; don't apply both.
    if not np.all(tensor("head_temps") == 1):
        raise ValueError("unsupported attention temperatures")
    return tensor("head_weights"), tensor("logit_scale").item(), tensor("logit_bias").item()


def source_text(path, limit):
    # Do not follow a checkout's symlinks or block on a named pipe.
    if path.resolve() != path or not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"expected a regular, non-symlink source file: {path}")
    flags = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with open(path, "rb", opener=lambda name, mode: os.open(name, mode | flags)) as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError(f"not a regular file within the prompt budget: {path}")
        data = f.read(limit + 1)
    if len(data) > limit or b"\0" in data:
        raise ValueError(f"expected UTF-8 text within the prompt budget: {path}")
    return data.decode("utf-8")


def prepare(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from strata_tokenizer import Tokenizer

    tok = Tokenizer.from_dir(args.pack / "tokenizer")
    max_bytes = max(len(tok.token_bytes(i)) for i in range(len(tok.tokens)))
    if not args.query.strip() or len(args.query.encode()) > 128 * max_bytes:
        raise ValueError("provide a nonempty query of at most 128 tokens")
    query = tok.encode(args.query)
    if not 1 <= len(query) <= 128:
        raise ValueError("provide a nonempty query of at most 128 tokens")
    separator = tok.encode("\n\nQuery:\n")
    ids = [tok.special_ids["bos"]]
    budget = MAX_TOKENS - len(separator) - len(query)
    paths = []
    for path in args.code:
        # Resolving "link/.." can leave a different directory than removing
        # both components. Check the original path before normalizing labels.
        if ".." in path.parts:
            if path.is_symlink() or any(parent.is_symlink() for parent in path.parents):
                raise ValueError(f"symlink in source path: {path}")
            path = path.resolve(strict=True)
        paths.append(path.absolute())
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate source path")
    root = Path(os.path.commonpath([p.parent for p in paths]))
    files, parts, lengths = [], [], []

    def append(text):
        parts.append(text)
        # Bound the tokenizer's working set and quadratic merges on a giant
        # unbroken identifier. Prefer boundaries after complete lines.
        start = 0
        while start < len(text):
            end = min(start + 4096, len(text))
            if end < len(text):
                end = text.rfind("\n", start, end) + 1 or end
            chunk = text[start:end]
            encoded = tok.encode(chunk)
            if len(ids) + len(encoded) > budget:
                raise ValueError(f"prompt exceeds {MAX_TOKENS} tokens")
            raw = chunk.encode()
            offset = 0
            for i in encoded:
                piece = tok.token_bytes(i)
                if not piece or not raw.startswith(piece, offset):
                    raise ValueError("pack tokenizer did not preserve exact source bytes")
                lengths.append(len(piece))
                offset += len(piece)
            if offset != len(raw):
                raise ValueError("pack tokenizer did not preserve exact source bytes")
            ids.extend(encoded)
            start = end

    nonempty = False
    for path in paths:
        label = path.relative_to(root).as_posix()
        if len(paths) > 1:
            append(f"\n\nFile: {json.dumps(label, ensure_ascii=False)}\n")
        text = source_text(path, (budget - len(ids)) * max_bytes)
        nonempty |= bool(text and not text.isspace())
        files.append({"path": label, "chars": len(text)})
        append(text)
    if not nonempty:
        raise ValueError("provide nonempty UTF-8 source")
    ids.extend(separator)
    start = len(ids)
    ids.extend(query)
    meta = {"source": "".join(parts), "files": files, "query": args.query, "ids": ids,
            "query_start": start, "lengths": lengths}
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    prompt = json.dumps(meta, ensure_ascii=False).encode()
    (args.out / "prompt.json").write_bytes(prompt)
    (args.out / "prompt.sha256").write_text(hashlib.sha256(prompt).hexdigest(), encoding="ascii")
    (args.out / "ids.txt").write_text(",".join(map(str, ids)) + "\n", encoding="ascii")
    (args.out / "request.txt").write_text(request(meta), encoding="ascii")
    return {"prompt_tokens": len(ids), "source_tokens": len(lengths), "query_tokens": len(query)}


def request(meta):
    return f'{len(meta["lengths"])} {meta["query_start"]} ' + " ".join(map(str, meta["ids"])) + "\n"


def attribution(meta):
    # The union of byte boundaries partitions source into token/line
    # intersections. A synthetic file heading has no line and earns no credit.
    lines, ends, numbers = [], [], []
    source = meta["source"]
    offset = size = 0
    for file in meta["files"]:
        path = file["path"]
        if len(meta["files"]) > 1:
            label = f"\n\nFile: {json.dumps(path, ensure_ascii=False)}\n"
            if not source.startswith(label, offset):
                raise ValueError("invalid source heading")
            offset += len(label)
            size += len(label.encode())
            ends.append(size)
            numbers.append(-1)
        stop = offset + file["chars"]
        for n, line in enumerate(source[offset:stop].splitlines(keepends=True), 1):
            size += len(line.encode())
            ends.append(size)
            numbers.append(len(lines))
            lines.append((path, n, line.rstrip("\r\n")))
        offset = stop
    lengths = np.asarray(meta["lengths"], dtype=np.int64)
    last = lengths.cumsum()
    if not lines or offset != len(source) or not lengths.size or np.any(lengths <= 0) or last[-1] != size:
        raise ValueError("invalid token boundaries")
    boundaries = np.union1d(ends, last)
    token = np.searchsorted(last, boundaries)
    line = np.asarray(numbers)[np.searchsorted(ends, boundaries)]
    valid = line >= 0
    fraction = np.diff(boundaries, prepend=0)[valid] / lengths[token[valid]]
    ptr = np.r_[0, np.bincount(token[valid], minlength=len(lengths)).cumsum()]
    return lines, ptr, line[valid], fraction


def read_layer(path, start, total, ratio):
    queries = total - start
    if path.stat().st_size != queries * ROW.itemsize:
        raise ValueError(f"incorrect trace size: {path}")
    rows = np.fromfile(path, ROW, count=queries)
    pos, prob = rows["position"], rows["prob"]
    if (len(rows) != queries or not np.isfinite(prob).all() or prob.min() < 0 or
            prob.sum(axis=2).max() > 1.0001 or np.any(prob.max(axis=1)[pos == -1])):
        raise ValueError(f"invalid attention probabilities: {path}")
    # The sink participates in softmax, so a row can sum to less than one.
    for end, row in enumerate(pos, start + 1):
        direct, selected = row[:WINDOW], row[WINDOW:]
        window = np.arange(max(0, end - WINDOW), end)
        count = min(len(selected), end // ratio) if ratio else 0
        keys = selected[:count]
        if (not np.array_equal(direct[:len(window)], window) or np.any(direct[len(window):] != -1)
                or np.any(selected[count:] != -1)
                or (count and (keys.min() < 0 or np.any(keys % ratio) or keys.max() > end - ratio
                               or np.unique(keys).size != count))):
            raise ValueError(f"invalid attention positions: {path}")
    return rows


def accumulate(rows, ratio, w, mapping, evidence, tokens):
    # Flatten only visited slots. Sorted (line, query) runs give all nonzero
    # line masses, including contributions from multiple keys in the same row.
    ptr, line, fraction = mapping
    pos = rows["position"].ravel()
    slot = np.flatnonzero(pos >= 0)
    compressed = slot % 640 >= WINDOW
    if not ratio:
        slot = slot[~compressed]
        token = pos[slot]
        share = np.ones(len(slot))
    elif ratio == 2:
        token = np.r_[pos[slot], pos[slot[compressed]] + 1]
        slot = np.r_[slot, slot[compressed]]
        share = np.where(slot % 640 >= WINDOW, 0.5, 1.0)
    else:
        token = pos[slot]
        share = np.ones(len(slot))
    valid = (token > 0) & (token < len(ptr))
    token, slot, share = token[valid] - 1, slot[valid], share[valid]
    keep = np.flatnonzero(w)
    prob = rows["prob"].transpose(0, 2, 1)
    if tokens is not None:
        means = prob[slot // 640, slot % 640] @ w
        np.add.at(tokens, token, means * share / len(rows))
    counts = ptr[token + 1] - ptr[token]
    which = np.repeat(np.arange(len(token)), counts)
    if not len(which):
        return
    entry = np.arange(len(which)) + (ptr[token + 1] - counts.cumsum())[which]
    key = line[entry] * len(rows) + slot[which] // 640
    order = key.argsort()
    key = key[order]
    first = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    touched = key[first] // len(rows)
    group = np.r_[0, np.flatnonzero(np.diff(touched)) + 1]
    slots = slot[which[order]]
    weights = fraction[entry[order]] * share[which[order]]
    # Bound transient matrices even for all-head control and 128 query rows.
    batch = max(1, 1_000_000 // len(slots))
    for i in range(0, len(keep), batch):
        heads = keep[i:i + batch, None]
        mass = prob[slots // 640, slots % 640, heads] * weights
        mass = np.add.reduceat(mass, first, axis=1)
        pooled = np.add.reduceat(mass, group, axis=1) / len(rows) + np.maximum.reduceat(mass, group, axis=1)
        evidence[touched[group]] += np.sum(w[heads] * np.log1p(pooled), axis=0)


def score(args):
    prompt = (args.probe / "prompt.json").read_bytes()
    if hashlib.sha256(prompt).hexdigest() != (args.probe / "prompt.sha256").read_text(encoding="ascii"):
        raise ValueError("prepared prompt metadata changed")
    meta = json.loads(prompt)
    trace = args.probe / "trace"
    code, start, total = len(meta["lengths"]), meta["query_start"], len(meta["ids"])
    if (not 0 < code < start - 1 or not 1 <= total - start <= 128 or total > MAX_TOKENS or
            (trace / "complete.txt").read_text(encoding="ascii") != request(meta)):
        raise ValueError("trace does not match prepared prompt")
    weights, scale, bias = head(args.adapter)
    if args.uniform:
        weights = np.full_like(weights, weights.mean())
    lines, ptr, line, fraction = attribution(meta)
    short = total <= WINDOW
    tokens = np.zeros(code) if short and len(meta["files"]) == 1 and args.top_k is None else None
    evidence = np.zeros(len(lines))
    for layer, w in enumerate(weights):
        ratio = 0 if layer < 2 else 2 if layer < 20 else 1
        rows = read_layer(trace / f"{layer}.sparse", start, total, ratio)
        if w.any():
            accumulate(rows, 0 if short else ratio, w, (ptr, line, fraction), evidence, tokens)
    limit = args.top_k if args.top_k is not None else len(lines) if short else 50
    best = heapq.nlargest(limit, range(len(lines)), key=evidence.__getitem__)
    scores = 1 / (1 + np.exp(-(scale * evidence[best] + bias)))
    ranking = [{"path": lines[i][0], "line": lines[i][1], "text": lines[i][2], "score": float(s)}
               for i, s in zip(best, scores)]
    result = {"experimental": True, "feature": "log1p(query_mean + query_max) of " +
              ("direct" if short else "direct and compressed") + " line attention",
              "calibrated": False, "head_sha256": HEAD, "uniform": args.uniform,
              "query": meta["query"], "total_lines": len(lines), "ranking": ranking}
    if tokens is not None:
        result["tokens"] = [{"position": i + 1, "id": meta["ids"][i + 1], "weighted_mean_attention": float(value),
                             "line_fractions": {str(line[j] + 1): float(fraction[j]) for j in range(ptr[i], ptr[i + 1])}}
                            for i, value in enumerate(tokens)]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(required=True)
    prep = modes.add_parser("prepare")
    prep.add_argument("--pack", type=Path, required=True)
    prep.add_argument("--code", type=Path, action="append", required=True, help="UTF-8 file; repeat in prompt order")
    prep.add_argument("--query", required=True)
    prep.add_argument("--out", type=Path, required=True, help="new directory for this probe")
    prep.set_defaults(run=prepare)
    rank = modes.add_parser("score")
    rank.add_argument("--probe", type=Path, required=True)
    rank.add_argument("--adapter", type=Path, required=True)
    rank.add_argument("--top-k", type=int, help="return at most N lines (default: all through 128 tokens, else 50)")
    rank.add_argument("--uniform", action="store_true", help="control: distribute the adapter's total weight equally")
    rank.set_defaults(run=score)
    args = parser.parse_args()
    if args.run is score and args.top_k is not None and args.top_k < 1:
        parser.error("--top-k must be positive")
    try:
        print(json.dumps(args.run(args), allow_nan=False), flush=True)
    except BrokenPipeError:
        sys.stdout = None
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
