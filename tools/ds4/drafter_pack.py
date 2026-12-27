"""tools/ds4/drafter_pack.py - DeepSeek-V4.1's DSpark drafter (the speculative decoder the GGUFs leave out) for a GGUF
install: its three blocks from DeepSeek's own checkpoint (the shards that hold only them, model-00044..46-of-00048),
in the formats the GGUF path runs, as one file beside them that pack_gguf.py adds to the pack.

    python tools/ds4/drafter_pack.py --dir <folder with the three shards>     -> dspark.bin + dspark.json there

Every value is kept exactly: the FP8 (E4M3) matrices with their E8M0 scale a 32 x 32 block become BF16 (an E4M3 value
times a power of two has at most four significant bits); the routed experts (FP4 E2M1 codes two to a byte, the first in
the low nibble, an E8M0 scale a 32) become ggml's MXFP4 blocks (the scale byte, then value j's code in byte j's low
nibble and value j + 16's in its high one); BF16 and F32 tensors are copied.  dspark.json lists every tensor (name,
dtype, offset, bytes, shape) under the checkpoint's names, as tensors.txt does.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import struct
import sys

import numpy as np

SHARDS = ("model-00044-of-00048.safetensors", "model-00045-of-00048.safetensors", "model-00046-of-00048.safetensors")
ALIGN = 256


def e4m3_table() -> np.ndarray:
    t = np.zeros(256, np.float32)
    for c in range(256):
        s, e, m = c >> 7, (c >> 3) & 15, c & 7
        v = np.nan if (e == 15 and m == 7) else (m / 8.0) * 2.0 ** -6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7)
        t[c] = -v if s else v
    return t


E4M3 = e4m3_table()


def shard(path: pathlib.Path):
    raw = np.memmap(path, np.uint8, mode="r")
    n = struct.unpack("<Q", bytes(raw[:8]))[0]
    head = json.loads(bytes(raw[8:8 + n]))
    head.pop("__metadata__", None)
    return raw, head, 8 + n


def data(raw, base: int, e: dict) -> np.ndarray:
    a, b = e["data_offsets"]
    return raw[base + a:base + b]


def bf16(x: np.ndarray) -> np.ndarray:
    """float32 -> BF16 bits, rounded to nearest even (exact here)."""
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def fp8_to_bf16(w: np.ndarray, s: np.ndarray, rows: int, cols: int) -> np.ndarray:
    w = w.reshape(rows, cols)
    scale = np.exp2(s.reshape((rows + 31) // 32, (cols + 31) // 32).astype(np.float32) - 127.0)
    v = E4M3[w] * np.repeat(np.repeat(scale, 32, 0), 32, 1)[:rows, :cols]
    return bf16(v)


def fp4_to_mxfp4(w: np.ndarray, s: np.ndarray, rows: int, k: int) -> np.ndarray:
    nb = k // 32
    p = w.reshape(rows, nb, 16)
    codes = np.empty((rows, nb, 32), np.uint8)
    codes[..., 0::2] = p & 15
    codes[..., 1::2] = p >> 4
    out = np.empty((rows, nb, 17), np.uint8)
    out[..., 0] = s.reshape(rows, nb)
    out[..., 1:] = codes[..., :16] | (codes[..., 16:] << 4)
    return out


QTYPES = {"Q8_0": (8, 32, 34), "Q2_K": (10, 256, 84), "Q3_K": (11, 256, 110), "Q4_K": (12, 256, 144),
          "Q5_K": (13, 256, 176), "Q6_K": (14, 256, 210), "IQ2_XXS": (16, 256, 66), "IQ3_XXS": (18, 256, 98),
          "IQ3_S": (21, 256, 110), "IQ2_S": (22, 256, 82), "IQ4_XS": (23, 256, 136), "IQ1_S": (19, 256, 50),
          "IQ1_M": (29, 256, 56)}
DENSE_KEEP = ("markov_head", "confidence_head", "norm", "hc_", "ffn.gate.", "attn_sink", "slot_embed", "swa_gate",
              "fp32_controls", "core_ids")
E2M1 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)


def is_dspine2_dir(d: pathlib.Path) -> bool:
    try:
        c = json.loads((d / "config.json").read_text())
        t = c.get("text_config", c)
        if "dspine2_config" in c or "dspine2_config" in t:
            return True
    except (OSError, ValueError):
        pass
    idx = d / "model.safetensors.index.json"
    if idx.is_file():
        try:
            wm = json.loads(idx.read_text()).get("weight_map", {})
            return any(k.endswith("selected_prefix_bridge.core_ids") for k in wm)
        except (OSError, ValueError):
            pass
    return False


def shard_list(d: pathlib.Path, dspine2: bool) -> list[str]:
    if not dspine2 and all((d / s).is_file() for s in SHARDS):
        return list(SHARDS)
    idx = d / "model.safetensors.index.json"
    if idx.is_file():
        wm = json.loads(idx.read_text()).get("weight_map", {})
        return sorted(set(wm.values()))
    return sorted(p.name for p in d.glob("*.safetensors"))


def dspine2_pack_config(d: pathlib.Path) -> dict:
    c = json.loads((d / "config.json").read_text())
    t = c.get("text_config", c)
    dsp = c.get("dspine2_config") or t.get("dspine2_config") or {}
    return {
        "drafter_arch": "dspine2",
        "dspark_block_size": int(dsp.get("block_size", 8)),
        "dspark_noise_token_id": int(dsp.get("mask_token_id", t.get("dspark_noise_token_id", 128799))),
        "dspark_n_routed_experts": int(t.get("dspark_n_routed_experts", 128)),
        "dspark_num_experts_per_tok": int(t.get("dspark_num_experts_per_tok", 3)),
        "dspark_markov_rank": 0,
        "dspark_target_layer_ids": [int(x) for x in dsp.get("target_layer_ids", [21, 37, 38, 39])],
        "dspine2_num_stages": int(dsp.get("num_stages", 3)),
        "dspine2_aux_fusion_rank": int(dsp.get("aux_fusion_rank", 1024)),
        "dspine2_ctx_slot_rank": int(dsp.get("ctx_slot_rank", 512)),
        "dspine2_sparse_topk": int(dsp.get("sparse_topk", 768)),
        "dspine2_global_kv_layer": int(dsp.get("global_kv_layer", dsp.get("global_kv_layer_id", 20))),
        "dspine2_index_layer": int(dsp.get("index_layer_id", 36)),
        "dspine2_aux_index_layer": int(dsp.get("aux_index_layer_id", 32)),
        "dspine2_qsp_num_hops": int(dsp.get("qsp_num_hops", 2)),
        "dspine2_qsp_core_k": int(dsp.get("qsp_core_k", 8192)),
        "dspine2_qsp_top_m": int(dsp.get("qsp_top_m", 16)),
        "dspine2_qsp_translator_rank": int(dsp.get("qsp_translator_rank", 512)),
        "dspine2_qsp_spine_dim": int(dsp.get("qsp_spine_dim", 512)),
        "dspine2_qsp_spine_heads": int(dsp.get("qsp_spine_heads", 8)),
        "dspine2_tail_intermediate_size": int(dsp.get("tail_intermediate_size", 5120)),
        "dspine2_pass1_topk_cand": int(dsp.get("pass1_topk_cand", 1024)),
        "dspine2_bridge_rms_norm_eps": float(dsp.get("bridge_rms_norm_eps", 1e-6)),
        "dspine2_hybrid_swa": 1 if dsp.get("hybrid_swa", "residual") == "residual" else 0,
        "dspine2_protect_slot0": 1 if dsp.get("protect_slot0", True) else 0,
        "dspine2_tail_protect_slot0": 1 if dsp.get("tail_protect_slot0", True) else 0,
    }


def norm_dspine2_name(name: str) -> str | None:
    if name.startswith("model."):
        name = name[len("model."):]
    if name.startswith(("embed.", "embed_tokens.", "head.", "lm_head.")):
        return None
    if "rotary_emb.inv_freq" in name:
        return None
    if name.endswith((".gate.bias_vl", "fp32_controls.gate_biases", "fp32_controls.steer_scales")):
        return None
    if name.startswith("mtp."):
        parts = name.split(".", 2)
        if len(parts) >= 3 and parts[2].startswith(("markov_head.", "confidence_head.")):
            return None
        return name
    if name.startswith(("aux_hidden_fusion.", "selected_prefix_bridge.")):
        return name
    return None


def dspark_config(d: pathlib.Path) -> dict:
    """The drafter's geometry (config.json's dspark_* keys: block size, noise token, Markov rank, experts) when the
    checkpoint's config.json is beside the shards - into dspark.json's "config", which pack_gguf.py takes for a GGUF that
    leaves them out (#500).  {} without one."""
    try:
        c = json.loads((d / "config.json").read_text())
    except (OSError, ValueError):
        return {}
    t = c.get("text_config", c)
    return {k: v for k, v in t.items() if k.startswith("dspark_")}


def requant(d: pathlib.Path, name: str, experts: str, dense: str, lib: str, jobs: int, out=None,
            src_json: pathlib.Path | None = None) -> int:
    """dspark.bin / dspine2.bin tensors again with the routed experts in `experts` and the dense matrices (the ones
    the engine reads as matrices) in `dense`, through ggml's quantizers (libggml-base)."""
    import ctypes
    from concurrent.futures import ThreadPoolExecutor
    g = ctypes.CDLL(lib)
    g.ggml_quantize_chunk.restype = ctypes.c_size_t
    g.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                                      ctypes.c_int64, ctypes.c_void_p]
    if src_json is None:
        src_json = d / "dspine2.json" if (d / "dspine2.json").is_file() else d / "dspark.json"
    stem = "dspine2" if src_json.stem.startswith("dspine2") else "dspark"
    src_bin = src_json.with_suffix(".bin")
    src = json.loads(src_json.read_text())
    raw = np.memmap(src_bin, np.uint8, mode="r")

    def f32(dt, b):
        if dt == "BF16":
            return (np.frombuffer(b, np.uint16).astype(np.uint32) << 16).view(np.float32)
        if dt == "MXFP4":
            blk = np.frombuffer(b, np.uint8).reshape(-1, 17)
            v = np.empty((blk.shape[0], 32), np.float32)
            v[:, :16] = E2M1[blk[:, 1:] & 15]
            v[:, 16:] = E2M1[blk[:, 1:] >> 4]
            return (v * np.ldexp(np.float32(1), blk[:, :1].astype(np.int32) - 128)).reshape(-1)
        raise ValueError(dt)

    def quant(t, x, rows, ne0):   # (one tensor on the calling thread; the pool runs tensors side by side)
        tid, per, bpb = QTYPES[t]
        q = np.empty(rows * ne0 // per * bpb, np.uint8)
        ones = np.ones(ne0, np.float32)
        g.ggml_quantize_chunk(tid, x.ctypes.data, q.ctypes.data, 0, rows, ne0, ones.ctypes.data)
        return q

    role_re = re.compile(r"(mtp\.\d+\.ffn\.experts\.)\d+\.(w[123])\.weight$")

    def prep(item):
        t, dt, so, nb, shape = item
        b = raw[so:so + nb]
        m = role_re.match(t)
        role = (m.group(1), m.group(2)) if m else None
        want = experts if role else dense
        if (not role and (dt != "BF16" or len(shape) != 2 or shape[1] % 32 or any(k in t for k in DENSE_KEEP))) \
                or want in ("keep", dt):
            return t, dt, np.asarray(b), shape, role
        if shape[1] % QTYPES[want][1]:
            raise SystemExit("%s: rows of %d are not whole %s blocks" % (t, shape[1], want))
        return t, want, quant(want, np.ascontiguousarray(f32(dt, b)), shape[0], shape[1]), shape, role

    for t in {experts, dense} - {"keep"}:
        g.ggml_quantize_init(QTYPES[t][0])
    entries, off, prev = [], 0, None
    o = pathlib.Path(out) if out else d
    o.mkdir(parents=True, exist_ok=True)
    items = list(src["tensors"])
    with (o / ("%s-%s.bin.part" % (stem, name))).open("wb") as f, ThreadPoolExecutor(jobs) as ex:
        for i0 in range(0, len(items), 2 * jobs):
            for t, odt, q, shape, role in ex.map(prep, items[i0:i0 + 2 * jobs]):
                if role is None or role != prev:   # (a role's experts back to back: expert e at the first's + e x size)
                    pad = (-off) % ALIGN
                    f.write(b"\0" * pad)
                    off += pad
                f.write(q.tobytes())
                entries.append([t, odt, off, q.nbytes, shape])
                off += q.nbytes
                prev = role
    (o / ("%s-%s.bin.part" % (stem, name))).replace(o / ("%s-%s.bin" % (stem, name)))
    meta = {"from": src_bin.name, "experts": experts, "dense": dense, "tensors": entries}
    if src.get("arch"):
        meta["arch"] = src["arch"]
    if src.get("config"):
        meta["config"] = src["config"]
    (o / ("%s-%s.json" % (stem, name))).write_text(json.dumps(meta))
    print("%s-%s.bin: %d tensors, %.2f GB (experts %s, dense %s)" % (stem, name, len(entries), off / 1e9, experts, dense))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="the folder with the drafter's shards")
    ap.add_argument("--requant", metavar="NAME",
                    help="from dspark.bin / dspine2.bin there: <stem>-NAME.bin with --experts / --dense types")
    ap.add_argument("--src", help="(--requant) explicit source .json (default: dspine2.json if present else dspark.json)")
    ap.add_argument("--experts", default="IQ4_XS", help="(--requant) the routed experts' type, or keep")
    ap.add_argument("--dense", default="Q8_0", help="(--requant) the dense matrices' type, or keep")
    ap.add_argument("--lib", default=str(pathlib.Path("~/llama.cpp/build/bin/libggml-base.so").expanduser()),
                    help="(--requant) libggml-base")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", help="(--requant) the folder to write to (default: --dir)")
    a = ap.parse_args()
    d = pathlib.Path(a.dir)
    if a.requant:
        src_p = pathlib.Path(a.src).expanduser() if a.src else None
        return requant(d, a.requant, a.experts, a.dense, a.lib, a.jobs, a.out, src_p)
    dspine2 = is_dspine2_dir(d)
    shards = shard_list(d, dspine2)
    entries, off = [], 0
    exp = re.compile(r"(mtp\.\d+\.ffn\.experts\.)(\d+)\.(w[123])\.weight$")

    def order(head):
        """The block's tensors, then each role's experts (w1, w3, w2) back to back in expert order - the engine reads
        expert e of a role at the first one's offset + e x its size, as the GGUF stacks them."""
        if dspine2:
            plain = sorted(t for t in head if not t.endswith(".scale") and not exp.match(t))
        else:
            plain = sorted(t for t in head if t.startswith("mtp.") and not t.endswith(".scale") and not exp.match(t))
        ex = [exp.match(t) for t in head if exp.match(t)]
        roles = sorted({(m.group(1), m.group(3)) for m in ex}, key=lambda pr: (pr[0], "w1w3w2".index(pr[1])))
        n = {pr: 1 + max(int(m.group(2)) for m in ex if (m.group(1), m.group(3)) == pr) for pr in roles}
        return [(t, False) for t in plain] + [("%s%d.%s.weight" % (p, i, r), i < n[(p, r)] - 1)
                                              for p, r in roles for i in range(n[(p, r)])]

    if dspine2:
        # Global multi-shard merge BEFORE ordering: mtp.1.ffn.experts.* can span shards 00001 and 00002.
        opened = {}
        global_head = {}
        raw_tensor_count = 0
        for name in shards:
            raw, head, base = shard(d / name)
            opened[name] = (raw, base)
            raw_tensor_count += len(head)
            for orig_t, e in head.items():
                nt = norm_dspine2_name(orig_t)
                if nt is None:
                    continue
                if nt in global_head:
                    raise SystemExit(f"{name}: duplicate tensor {nt}")
                global_head[nt] = (name, e)
        flat_head = {t: e for t, (_sn, e) in global_head.items()}
        with (d / "dspine2.bin.part").open("wb") as f:
            for t, packed in order(flat_head):
                sn, e = global_head[t]
                raw, base = opened[sn]
                shape = list(e["shape"])
                if e["dtype"] == "F8_E4M3":
                    sc_sn, s = global_head[t[:-len("weight")] + "scale"]
                    sc_raw, sc_base = opened[sc_sn]
                    out, dt = fp8_to_bf16(data(raw, base, e), data(sc_raw, sc_base, s), shape[0], shape[1]), "BF16"
                elif e["dtype"] == "I8":
                    sc_sn, s = global_head[t[:-len("weight")] + "scale"]
                    sc_raw, sc_base = opened[sc_sn]
                    shape = [shape[0], shape[1] * 2]
                    out, dt = fp4_to_mxfp4(data(raw, base, e), data(sc_raw, sc_base, s), shape[0], shape[1]), "MXFP4"
                elif e["dtype"] == "I64":
                    arr = np.frombuffer(data(raw, base, e).tobytes(), dtype=np.int64)
                    out, dt = arr.astype(np.int32), "I32"
                elif e["dtype"] in ("BF16", "F32"):
                    out, dt = data(raw, base, e), e["dtype"]
                else:
                    raise SystemExit(f"{sn}: {t} is {e['dtype']}, not a type the DSpine2 pack covers")
                b = out.tobytes()
                f.write(b)
                entries.append([t, dt, off, len(b), shape])
                off += len(b)
                if packed:
                    continue
                pad = (-off) % ALIGN
                f.write(b"\0" * pad)
                off += pad
        opened.clear()
        (d / "dspine2.bin.part").replace(d / "dspine2.bin")
        cfg = dspine2_pack_config(d)
        (d / "dspine2.json").write_text(json.dumps({
            "arch": "dspine2",
            "from": list(shards),
            "raw_tensors": raw_tensor_count,
            "tensors": entries,
            "config": cfg,
        }))
        print(f"dspine2.bin: {len(entries)} tensors (from {raw_tensor_count} raw across {len(shards)} shards), "
              f"{off / 1e9:.2f} GB, B={cfg['dspark_block_size']}, noise={cfg['dspark_noise_token_id']}, "
              f"experts={cfg['dspark_n_routed_experts']}x{cfg['dspark_num_experts_per_tok']}")
        return 0

    with (d / "dspark.bin.part").open("wb") as f:
        for name in shards:
            raw, head, base = shard(d / name)
            for t, packed in order(head):
                e, shape = head[t], list(head[t]["shape"])
                if e["dtype"] == "F8_E4M3":
                    s = head[t[:-len("weight")] + "scale"]
                    out, dt = fp8_to_bf16(data(raw, base, e), data(raw, base, s), shape[0], shape[1]), "BF16"
                elif e["dtype"] == "I8":
                    s = head[t[:-len("weight")] + "scale"]
                    shape = [shape[0], shape[1] * 2]
                    out, dt = fp4_to_mxfp4(data(raw, base, e), data(raw, base, s), shape[0], shape[1]), "MXFP4"
                elif e["dtype"] in ("BF16", "F32"):
                    out, dt = data(raw, base, e), e["dtype"]
                else:
                    raise SystemExit(f"{name}: {t} is {e['dtype']}, not a type the drafter's pack covers")
                b = out.tobytes()
                f.write(b)
                entries.append([t, dt, off, len(b), shape])
                off += len(b)
                if packed:   # (the next expert of the role follows at once)
                    continue
                pad = (-off) % ALIGN
                f.write(b"\0" * pad)
                off += pad
            del raw
    (d / "dspark.bin.part").replace(d / "dspark.bin")
    cfg = dspark_config(d)
    (d / "dspark.json").write_text(json.dumps({"from": list(shards), "tensors": entries, **({"config": cfg} if cfg else {})}))
    print(f"dspark.bin: {len(entries)} tensors, {off / 1e9:.2f} GB" +
          (", its geometry from config.json" if cfg else " (no config.json beside the shards: pack_gguf.py takes "
                                                          "DeepSeek-V4.1-Flash's own DSpark geometry when the GGUF has none)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
