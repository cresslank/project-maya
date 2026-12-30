"""Experimental local code localization for maya-ds4 (numpy, regex).

    python tools/ds4/spotlight.py prepare --pack PACK --code FILE --query TEXT --out RUN
    MAYA_DS4_SPOTLIGHT=RUN maya-ds4 --pack PACK --ids @RUN/ids.txt --n 0 \\
        --tp 1 --threads on --vision off --dspark none --suffix-draft 0
    python tools/ds4/spotlight.py score --probe RUN --adapter SNAPSHOT

The c56a64fbef7d73dc961aef2a314d0d6732cbcd1c card for
BlivionIaG/DeepSeek-V4.1-Flash-1214-Spotlight describes a linear head with Platt
calibration. Its config names mean_max_sum_log but does not define pooling axes,
order, prompt format or normalization. We sum direct attention over each line,
then take log1p(mean + max) across query tokens, separately for each head.
These scores are ranking heuristics, NOT calibrated hix2 probabilities.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HEAD = "6e5657458b9ad079da1f9db7a3293e07bde20fe02f80315ea15ea137f94cb155"
CONFIG = "ac56e7d58d27f9a63b7a6dbf9ce3102bc0e56421f19f57f18ead7441e9d68a85"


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


def prepare(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from strata_tokenizer import Tokenizer

    with args.code.open("rb") as f:
        source = f.read(65537)
    if len(source) > 65536 or len(args.query) > 65536 or not source.strip() or not args.query.strip():
        raise ValueError("provide a short, nonempty UTF-8 source and query")
    tok = Tokenizer.from_dir(args.pack / "tokenizer")
    code = tok.encode(source.decode("utf-8"))
    prefix = [tok.special_ids["bos"], *code, *tok.encode("\n\nQuery:\n")]
    ids = prefix + tok.encode(args.query)
    if len(ids) > 128:
        raise ValueError(f"{len(ids)} tokens exceed the 128-token direct attention window; shorten the input")
    pieces = [tok.token_bytes(i) for i in code]
    if b"".join(pieces) != source or not all(pieces):
        raise ValueError("pack tokenizer did not preserve exact source bytes")
    meta = {"source": source.decode("utf-8"), "query": args.query, "ids": ids,
            "query_start": len(prefix), "lengths": list(map(len, pieces))}
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.out / "prompt.json").write_text(json.dumps(meta), encoding="utf-8")
    (args.out / "ids.txt").write_text(",".join(map(str, ids)) + "\n", encoding="ascii")
    (args.out / "request.txt").write_text(request(meta), encoding="ascii")
    return {"prompt_tokens": len(ids), "source_tokens": len(code), "query_tokens": len(ids) - len(prefix)}


def request(meta):
    return " ".join(map(str, [len(meta["lengths"]), meta["query_start"], *meta["ids"]])) + "\n"


def attribution(meta):
    # Byte intersections keep split UTF-8 characters and multi-newline BPE tokens
    # aligned. Apportion a token crossing lines without counting its mass twice.
    lines = meta["source"].splitlines(keepends=True)
    ends = np.cumsum([len(line.encode("utf-8")) for line in lines])
    lengths = np.array(meta["lengths"], dtype=np.int64)
    last = lengths.cumsum()[:, None]
    if not lines or np.any(lengths <= 0) or last[-1, 0] != ends[-1]:
        raise ValueError("invalid token boundaries")
    overlap = np.minimum(ends, last) - np.maximum(np.r_[0, ends[:-1]], last - lengths[:, None])
    return lines, np.maximum(overlap, 0) / lengths[:, None]


def score(args):
    weights, scale, bias = head(args.adapter)
    meta = json.loads((args.probe / "prompt.json").read_text(encoding="utf-8"))
    trace = args.probe / "trace"
    code, start, total = len(meta["lengths"]), meta["query_start"], len(meta["ids"])
    if not 0 < code < start - 1 < total - 1 <= 127 or (trace / "complete.txt").read_text() != request(meta):
        raise ValueError("trace does not match prepared prompt")
    lines, fractions = attribution(meta)
    tokens = np.zeros(code)
    evidence = np.zeros(len(lines))
    for layer, w in enumerate(weights):
        path = trace / f"{layer}.f32"
        if path.stat().st_size != (total - start) * 64 * code * 4:
            raise ValueError(f"incorrect trace size: {path}")
        attn = np.fromfile(path, "<f4").reshape(total - start, 64, code)
        if not np.isfinite(attn).all() or attn.min() < 0 or attn.sum(axis=2).max() > 1.0001:
            raise ValueError(f"invalid attention probabilities: {path}")
        # Skip zero-weight heads only after validating the full raw trace.
        keep = w != 0
        if keep.any():
            a = attn[:, keep]
            tokens += w[keep] @ a.mean(axis=0)
            mass = a @ fractions
            evidence += w[keep] @ np.log1p(mass.mean(axis=0) + mass.max(axis=0))
    scores = 1 / (1 + np.exp(-(scale * evidence + bias)))
    ranking = [{"line": i + 1, "text": line.rstrip("\r\n"), "score": float(scores[i])}
               for i, line in enumerate(lines)]
    ranking.sort(key=lambda row: -row["score"])
    spans = [{"position": i + 1, "id": meta["ids"][i + 1], "weighted_mean_attention": float(tokens[i]),
              "line_fractions": {str(j + 1): float(row[j]) for j in np.flatnonzero(row)}}
             for i, row in enumerate(fractions)]
    return {"experimental": True, "feature": "log1p(query_mean + query_max) of direct line attention",
            "calibrated": False, "head_sha256": HEAD, "query": meta["query"], "ranking": ranking, "tokens": spans}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(required=True)
    prep = modes.add_parser("prepare")
    prep.add_argument("--pack", type=Path, required=True)
    prep.add_argument("--code", type=Path, required=True)
    prep.add_argument("--query", required=True)
    prep.add_argument("--out", type=Path, required=True, help="new directory for this probe")
    prep.set_defaults(run=prepare)
    rank = modes.add_parser("score")
    rank.add_argument("--probe", type=Path, required=True)
    rank.add_argument("--adapter", type=Path, required=True)
    rank.set_defaults(run=score)
    args = parser.parse_args()
    try:
        print(json.dumps(args.run(args), allow_nan=False))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
