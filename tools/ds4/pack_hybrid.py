#!/usr/bin/env python3
"""tools/ds4/pack_hybrid.py - Pack DeepSeek-V4.1-Flash-1214 Option 2 hybrid (official FP8/BF16 dense
+ lossless 2-bit palette MXFP4-P2 VRAM experts + existing 2.9 bpw EXL3 RAM experts / DSpark / Engram).

Subcommands:
  --export-official:
      Reads DeepSeek's official checkpoint (F8_E4M3 + F8_E8M0 dense, I8 MXFP4 + F8_E8M0 trunk experts)
      and exports:
        <out>/dense-official.safetensors  (official dense weights; wo_a split into o_groups slices)
        <out>/mxfp4p2-L00.bin .. L39.bin  (fixed-stride uniform MXFP4P2 expert blobs per layer)
        <out>/mxfp4p2-manifest.json       (exact blob size, escape stats, and verification summary)

  --assemble-hybrid:
      Creates <out>/maya-ds4/ overlaying dense-official.safetensors and mxfp4p2-L*.bin onto an
      existing EXL3 pack directory (reusing its EXL3 experts, DSpark MTP drafter, embed/vision,
      and official FP8 Engram tables in place with zero duplication).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import struct
import sys
import time

import numpy as np

# Fixed blob header layout matching src/ds4/ds4_gguf.cuh (MxP2BlobHdr = 64 bytes, first nib_off = 256)
HDR_FMT = "<4BIIII"
HDR_SIZE = 64
FIRST_NIB_OFF = 256

# SafeTensors dtype mapping for output dense file
ALIGN_ST = 256


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def sc2_row_bytes(k: int) -> int:
    return (((k // 32) + 3) // 4 + 3) & ~3


def load_index(model_dir: Path) -> tuple[dict[str, str], dict[str, tuple[str, str, list[int], int, int]]]:
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted(set(idx.values()))
    tensors: dict[str, tuple[str, str, list[int], int, int]] = {}
    for sf in shards:
        with (model_dir / sf).open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        base = 8 + hlen
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            s, e = v["data_offsets"]
            tensors[k] = (sf, v["dtype"], list(v["shape"]), base + s, e - s)
    return idx, tensors


def read_tensor_bytes(model_dir: Path, meta: tuple[str, str, list[int], int, int]) -> np.ndarray:
    sf, _dt, _sh, off, nb = meta
    with (model_dir / sf).open("rb") as f:
        f.seek(off)
        return np.frombuffer(f.read(nb), dtype=np.uint8).copy()


def write_safetensors(out_path: Path, items: list[tuple[str, str, list[int], np.ndarray]]) -> None:
    header: dict[str, object] = {}
    off = 0
    for name, dtype, shape, arr in items:
        nb = int(arr.nbytes)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nb]}
        off += nb
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hbytes)) % 8
    hbytes += b" " * pad
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for _name, _dtype, _shape, arr in items:
            f.write(np.ascontiguousarray(arr).view(np.uint8).tobytes())
    os.replace(tmp, out_path)


def export_dense(official_dir: Path, out_dir: Path, tensors: dict, o_groups: int,
                 skip_embed_vision: bool) -> dict:
    # Select official dense tensors (exclude routed trunk experts, routed MTP experts, Engram tables).
    # Keep mtp.* dense weights only if needed? Bailey keeps EXL3's 2.0 bpw MTP drafter (already lossless
    # via exact verification!), so skip mtp.* to avoid mixing official FP8 MTP dense with EXL3 MTP experts.
    selected: list[tuple[str, str, list[int], np.ndarray]] = []
    total_bytes = 0
    for k in sorted(tensors):
        if ".ffn.experts." in k or ".engram.embed." in k:
            continue
        if k.startswith("mtp."):
            continue
        if skip_embed_vision and (k == "embed.weight" or k.startswith("vision.") or k.startswith("aligner.") or
                                  k in ("image_start", "image_newline", "image_end")):
            continue
        sf, dt, shape, off, nb = tensors[k]
        # Slice attn.wo_a weight + scale into o_groups slices for maya-ds4
        if k.endswith(".attn.wo_a.weight"):
            base_k = k[:-len(".weight")]
            sc_k = base_k + ".scale"
            w = read_tensor_bytes(official_dir, tensors[k]).reshape(shape[0], shape[1])
            sc = read_tensor_bytes(official_dir, tensors[sc_k]).reshape(tensors[sc_k][2][0], tensors[sc_k][2][1])
            per_r = shape[0] // o_groups
            per_sr = per_r // 32
            assert shape[0] % o_groups == 0 and per_r % 32 == 0
            for gi in range(o_groups):
                ws = w[gi * per_r:(gi + 1) * per_r]
                ss = sc[gi * per_sr:(gi + 1) * per_sr]
                selected.append((f"{base_k}.slice.{gi}.weight", dt, [per_r, shape[1]], ws))
                selected.append((f"{base_k}.slice.{gi}.scale", "F8_E8M0", [per_sr, sc.shape[1]], ss))
                total_bytes += ws.nbytes + ss.nbytes
            continue
        if k.endswith(".attn.wo_a.scale"):
            continue
        raw = read_tensor_bytes(official_dir, tensors[k])
        selected.append((k, dt, shape, raw))
        total_bytes += raw.nbytes

    out_path = out_dir / "dense-official.safetensors"
    write_safetensors(out_path, selected)
    return {"file": out_path.name, "tensors": len(selected), "bytes": total_bytes}


def palette_and_escapes(sc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Given E8M0 scale matrix [n, nb] uint8:
    returns (pal[4] uint8, sc2[n, sc2_rb] uint8, esc_u32 sorted by key, n_esc).
    """
    n, nb = sc.shape
    sc2_rb = sc2_row_bytes(nb * 32)
    counts = np.bincount(sc.ravel(), minlength=256)
    nz = np.nonzero(counts)[0]
    order = nz[np.argsort(-counts[nz], kind="stable")]
    pal = np.full(4, int(order[0]), dtype=np.uint8)
    for i in range(min(4, len(order))):
        pal[i] = np.uint8(order[i])
    exact4 = len(order) <= 4
    lut = np.full(256, 3, dtype=np.uint8)
    n_pal = min(4 if exact4 else 3, len(order))
    for i in range(n_pal):
        lut[pal[i]] = np.uint8(i)
    codes = lut[sc]  # [n, nb], values in 0..3
    if exact4:
        esc = np.empty(0, dtype=np.uint32)
    else:
        rows, kbs = np.nonzero(codes == 3)
        vals = sc[rows, kbs].astype(np.uint32)
        # Note: row-major nonzero already produces ascending (row << 8) | kb order!
        esc = (rows.astype(np.uint32) << 16) | (kbs.astype(np.uint32) << 8) | vals
    # Pack 4 2-bit codes per byte into [n, sc2_rb]
    pad_nb = sc2_rb * 4
    if pad_nb > nb:
        cpad = np.zeros((n, pad_nb), dtype=np.uint8)
        cpad[:, :nb] = codes
    else:
        cpad = codes
    cpad = cpad.reshape(n, sc2_rb, 4)
    sc2 = (cpad[:, :, 0] | (cpad[:, :, 1] << 2) | (cpad[:, :, 2] << 4) | (cpad[:, :, 3] << 6)).astype(np.uint8)
    return pal, sc2, esc, int(esc.size)


def repack_interleaved_to_split_half(w_raw: np.ndarray, n: int, k: int) -> np.ndarray:
    """Repack official DeepSeek pair-interleaved FP4 [n, k/2] uint8 into ggml split-half [n, k/2] uint8.
    Matches tools/ds4/drafter_pack.py:fp4_to_mxfp4 exactly:
      byte b holds (elem 2b low | elem 2b+1 high) -> out byte j holds (elem j low | elem j+16 high).
    """
    nb = k // 32
    p = w_raw.reshape(n, nb, 16)
    codes = np.empty((n, nb, 32), dtype=np.uint8)
    codes[..., 0::2] = p & 0x0F
    codes[..., 1::2] = p >> 4
    out = (codes[..., :16] | (codes[..., 16:] << 4)).astype(np.uint8)
    return out.reshape(n, nb * 16)


def scan_layer_escapes(args: tuple[str, int, int, dict]) -> tuple[int, int, int, tuple[int, int, int]]:
    official_dir_s, li, n_exp, layer_meta = args
    official_dir = Path(official_dir_s)
    max_esc_sum = 0
    max_esc_exp = -1
    tot_esc = 0
    shapes_seen = None
    # Group open file handles per shard
    fhs: dict[str, object] = {}
    try:
        for e in range(n_exp):
            esum = 0
            for r, proj in enumerate(("w1", "w3", "w2")):
                sk = f"layers.{li}.ffn.experts.{e}.{proj}.scale"
                sf, _dt, sh, off, nb = layer_meta[sk]
                if e == 0 and r == 0:
                    shapes_seen = [tuple(layer_meta[f"layers.{li}.ffn.experts.0.{p}.scale"][2]) for p in ("w1", "w3", "w2")]
                fh = fhs.get(sf)
                if fh is None:
                    fh = (official_dir / sf).open("rb")
                    fhs[sf] = fh
                fh.seek(off)
                sc = np.frombuffer(fh.read(nb), dtype=np.uint8)
                counts = np.bincount(sc, minlength=256)
                nz = np.nonzero(counts)[0]
                if len(nz) > 4:
                    top3 = np.sort(counts[nz])[-3:].sum()
                    esum += int(sc.size - top3)
            tot_esc += esum
            if esum > max_esc_sum:
                max_esc_sum = esum
                max_esc_exp = e
    finally:
        for fh in fhs.values():
            fh.close()
    return li, max_esc_sum, max_esc_exp, (tot_esc, shapes_seen[0][0], shapes_seen[0][1])


def pack_layer(args: tuple[str, str, int, int, int, dict]) -> dict:
    official_dir_s, out_dir_s, li, n_exp, blob_size, layer_meta = args
    official_dir = Path(official_dir_s)
    out_dir = Path(out_dir_s)
    out_path = out_dir / f"mxfp4p2-L{li:02d}.bin"
    tmp_path = out_path.with_suffix(".tmp")

    # Compute fixed matrix nibble/sc2 offsets from expert 0 shapes
    shapes = []
    for proj in ("w1", "w3", "w2"):
        n_s, nb_s = layer_meta[f"layers.{li}.ffn.experts.0.{proj}.scale"][2]
        shapes.append((n_s, nb_s * 32))
    nib_offs, sc2_offs = [], []
    off = FIRST_NIB_OFF
    for n, k in shapes:
        nib_offs.append(off)
        off = align_up(off + n * (k // 2), 16)
    for n, k in shapes:
        sc2_offs.append(off)
        off = align_up(off + n * sc2_row_bytes(k), 16)
    esc_base = off

    fhs: dict[str, object] = {}
    blob = bytearray(blob_size)
    layer_esc_total = 0
    layer_max_esc = 0
    try:
        with tmp_path.open("wb") as out_f:
            for e in range(n_exp):
                # Clear only header + escape region (nibbles/sc2 overwritten fully)
                blob[:FIRST_NIB_OFF] = b"\x00" * FIRST_NIB_OFF
                if esc_base < blob_size:
                    blob[esc_base:] = b"\x00" * (blob_size - esc_base)
                epos = esc_base
                esum = 0
                hdr_bytes = bytearray()
                for r, proj in enumerate(("w1", "w3", "w2")):
                    n, k = shapes[r]
                    wk = f"layers.{li}.ffn.experts.{e}.{proj}.weight"
                    sk = f"layers.{li}.ffn.experts.{e}.{proj}.scale"
                    wsf, _wdt, _wsh, woff, wnb = layer_meta[wk]
                    ssf, _sdt, _ssh, soff, snb = layer_meta[sk]
                    wfh = fhs.get(wsf)
                    if wfh is None:
                        wfh = (official_dir / wsf).open("rb")
                        fhs[wsf] = wfh
                    sfh = fhs.get(ssf)
                    if sfh is None:
                        sfh = (official_dir / ssf).open("rb")
                        fhs[ssf] = sfh
                    wfh.seek(woff)
                    w_raw = np.frombuffer(wfh.read(wnb), dtype=np.uint8)
                    sfh.seek(soff)
                    sc_raw = np.frombuffer(sfh.read(snb), dtype=np.uint8).reshape(n, k // 32)
                    nibs = repack_interleaved_to_split_half(w_raw, n, k)
                    pal, sc2, esc, n_esc = palette_and_escapes(sc_raw)
                    nib_bytes = nibs.tobytes()
                    sc2_bytes = sc2.tobytes()
                    blob[nib_offs[r]:nib_offs[r] + len(nib_bytes)] = nib_bytes
                    blob[sc2_offs[r]:sc2_offs[r] + len(sc2_bytes)] = sc2_bytes
                    if n_esc > 0:
                        eb = esc.tobytes()
                        assert epos + len(eb) <= blob_size, f"L{li} e{e} overflow esc cap {epos + len(eb)} > {blob_size}"
                        blob[epos:epos + len(eb)] = eb
                    hdr_bytes += struct.pack(HDR_FMT, int(pal[0]), int(pal[1]), int(pal[2]), int(pal[3]),
                                             n_esc, nib_offs[r], sc2_offs[r], epos)
                    epos += n_esc * 4
                    esum += n_esc
                hdr_bytes += struct.pack("<I", 0)
                blob[:HDR_SIZE] = hdr_bytes
                out_f.write(blob)
                layer_esc_total += esum
                if esum > layer_max_esc:
                    layer_max_esc = esum
    finally:
        for fh in fhs.values():
            fh.close()
    os.replace(tmp_path, out_path)
    return {"layer": li, "file": out_path.name, "bytes": n_exp * blob_size,
            "esc_total": layer_esc_total, "esc_max": layer_max_esc}


def verify_sample(official_dir: Path, out_dir: Path, tensors: dict, n_layers: int, n_exp: int,
                  blob_size: int, n_sample: int, extra_pts: list[tuple[int, int]]) -> None:
    rng = np.random.default_rng(42)
    pts = list(extra_pts)
    while len(pts) < n_sample:
        pts.append((int(rng.integers(0, n_layers)), int(rng.integers(0, n_exp))))
    for li, e in pts:
        p2_path = out_dir / f"mxfp4p2-L{li:02d}.bin"
        with p2_path.open("rb") as f:
            f.seek(e * blob_size)
            blob = f.read(blob_size)
        for r, proj in enumerate(("w1", "w3", "w2")):
            pal0, pal1, pal2, pal3, n_esc, nib_off, sc2_off, esc_off = struct.unpack_from(HDR_FMT, blob, r * 20)
            pal = np.array([pal0, pal1, pal2, pal3], dtype=np.uint8)
            wk = f"layers.{li}.ffn.experts.{e}.{proj}.weight"
            sk = f"layers.{li}.ffn.experts.{e}.{proj}.scale"
            n, nb = tensors[sk][2]
            k = nb * 32
            sc2_rb = sc2_row_bytes(k)
            w_raw = read_tensor_bytes(official_dir, tensors[wk])
            sc_raw = read_tensor_bytes(official_dir, tensors[sk]).reshape(n, nb)
            want_nibs = repack_interleaved_to_split_half(w_raw, n, k)
            got_nibs = np.frombuffer(blob, dtype=np.uint8, count=n * (k // 2), offset=nib_off).reshape(n, k // 2)
            assert np.array_equal(want_nibs, got_nibs), f"nibble mismatch L{li} e{e} {proj}"
            # Decode scales back via exact same algorithm as GPU mxp2_scale
            sc2 = np.frombuffer(blob, dtype=np.uint8, count=n * sc2_rb, offset=sc2_off).reshape(n, sc2_rb)
            codes = np.empty((n, sc2_rb * 4), dtype=np.uint8)
            codes[:, 0::4] = sc2 & 3
            codes[:, 1::4] = (sc2 >> 2) & 3
            codes[:, 2::4] = (sc2 >> 4) & 3
            codes[:, 3::4] = (sc2 >> 6) & 3
            codes = codes[:, :nb]
            got_sc = pal[codes]
            if n_esc > 0:
                esc_arr = np.frombuffer(blob, dtype=np.uint32, count=n_esc, offset=esc_off)
                keys = esc_arr >> 8
                assert np.all(keys[:-1] < keys[1:]), f"unsorted escapes L{li} e{e} {proj}"
                for entry in esc_arr:
                    row = int(entry >> 16)
                    kb = int((entry >> 8) & 0xFF)
                    val = np.uint8(entry & 0xFF)
                    assert codes[row, kb] == 3
                    got_sc[row, kb] = val
            assert np.array_equal(sc_raw, got_sc), f"scale mismatch L{li} e{e} {proj}"
    print(f"Verified {len(pts)} experts (including max-escape expert) byte-for-byte against official checkpoint: OK")


def cmd_export_official(args: argparse.Namespace) -> int:
    t0 = time.time()
    official_dir = Path(args.official_dir).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((official_dir / "config.json").read_text())["text_config"]
    n_layers = int(cfg["num_hidden_layers"])
    n_exp = int(cfg["n_routed_experts"])
    o_groups = int(cfg["o_groups"])
    dim = int(cfg["hidden_size"])
    ff = int(cfg["moe_intermediate_size"])
    print(f"Loading index from {official_dir} (L={n_layers}, E={n_exp}, D={dim}, FF={ff}, o_groups={o_groups})...", flush=True)
    _idx, tensors = load_index(official_dir)

    print("Exporting official dense weights...", flush=True)
    dense_info = export_dense(official_dir, out_dir, tensors, o_groups, args.skip_embed_vision)
    print(f"  wrote {dense_info['file']}: {dense_info['tensors']} tensors, {dense_info['bytes']/1e9:.3f} GB", flush=True)

    # Pass 1: exact max escape sum across all 15,360 experts
    print(f"Scanning E8M0 scale escapes across all {n_layers * n_exp} experts ({args.jobs} workers)...", flush=True)
    scan_tasks = []
    for li in range(n_layers):
        lm = {k: v for k, v in tensors.items() if k.startswith(f"layers.{li}.ffn.experts.") and k.endswith(".scale")}
        scan_tasks.append((str(official_dir), li, n_exp, lm))
    global_max_esc = 0
    global_max_at = (0, 0)
    total_esc = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for li, m_esc, m_e, (tot, _n, _nb) in ex.map(scan_layer_escapes, scan_tasks):
            total_esc += tot
            if m_esc > global_max_esc:
                global_max_esc = m_esc
                global_max_at = (li, m_e)

    # Compute uniform blob size
    shapes = [(ff, dim), (ff, dim), (dim, ff)]
    off = FIRST_NIB_OFF
    for n, k in shapes:
        off = align_up(off + n * (k // 2), 16)
    for n, k in shapes:
        off = align_up(off + n * sc2_row_bytes(k), 16)
    esc_base = off
    esc_cap = align_up(global_max_esc * 4, 256)
    blob_size = align_up(esc_base + esc_cap, 256)
    print(f"Global max escapes/expert: {global_max_esc} at L{global_max_at[0]} e{global_max_at[1]} "
          f"(total escapes={total_esc:,}), esc_cap={esc_cap} B, blob_size={blob_size} B ({blob_size/1e6:.3f} MB/expert)",
          flush=True)
    if blob_size > 18_200_000:
        raise SystemExit(f"ABORT: blob_size {blob_size} exceeds 18.2 MB threshold; re-plan escape encoding!")

    # Pass 2: repack all layers in parallel
    print(f"Packing {n_layers} MXFP4P2 layer files ({n_layers * n_exp * blob_size / 1e9:.2f} GB)...", flush=True)
    pack_tasks = []
    for li in range(n_layers):
        lm = {k: v for k, v in tensors.items() if k.startswith(f"layers.{li}.ffn.experts.")}
        pack_tasks.append((str(official_dir), str(out_dir), li, n_exp, blob_size, lm))
    layer_infos = []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for info in ex.map(pack_layer, pack_tasks):
            layer_infos.append(info)
            if info["layer"] % 8 == 0 or info["layer"] == n_layers - 1:
                print(f"  L{info['layer']:02d}: {info['file']} ({info['bytes']/1e9:.2f} GB, max_esc={info['esc_max']})", flush=True)

    manifest = {
        "n_layers": n_layers,
        "n_exp": n_exp,
        "dim": dim,
        "ff": ff,
        "blob_size": blob_size,
        "esc_base": esc_base,
        "esc_cap": esc_cap,
        "global_max_esc": global_max_esc,
        "global_max_at": list(global_max_at),
        "total_esc": total_esc,
        "dense": dense_info,
        "layers": sorted(layer_infos, key=lambda x: x["layer"]),
    }
    (out_dir / "mxfp4p2-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    if args.verify_sample > 0:
        verify_sample(official_dir, out_dir, tensors, n_layers, n_exp, blob_size, args.verify_sample, [global_max_at])
    print(f"Done in {time.time() - t0:.1f}s.", flush=True)
    return 0


def read_st_header_entries(path: Path) -> list[tuple[str, str, int, int, list[int]]]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    base = 8 + hlen
    out = []
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        s, e = v["data_offsets"]
        out.append((k, v["dtype"], base + s, e - s, list(v["shape"])))
    return out


def cmd_assemble_hybrid(args: argparse.Namespace) -> int:
    exl3_dir = Path(args.exl3_dir).expanduser().resolve()
    official_dir = Path(args.official_export).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    out_pack = out_dir / "maya-ds4"
    out_pack.mkdir(parents=True, exist_ok=True)
    src_pack = exl3_dir / "maya-ds4"
    manifest = json.loads((official_dir / "mxfp4p2-manifest.json").read_text())

    # Copy metadata files unchanged from EXL3 pack, rewriting model_dir in ds4.txt
    for fname in ("engram.bin", "expert-profile.bin"):
        src_f = src_pack / fname
        if src_f.is_file():
            (out_pack / fname).write_bytes(src_f.read_bytes())
    ds4_txt_lines = []
    saw_model_dir = False
    for line in (src_pack / "ds4.txt").read_text().splitlines(keepends=True):
        if line.startswith("model_dir "):
            ds4_txt_lines.append(f"model_dir {out_dir}\n")
            saw_model_dir = True
        else:
            ds4_txt_lines.append(line)
    if not saw_model_dir:
        ds4_txt_lines.append(f"model_dir {out_dir}\n")
    (out_pack / "ds4.txt").write_text("".join(ds4_txt_lines))
    tok_src = src_pack / "tokenizer"
    tok_dst = out_pack / "tokenizer"
    if tok_dst.exists():
        import shutil
        shutil.rmtree(tok_dst)
    import shutil
    shutil.copytree(tok_src, tok_dst)

    # Read official dense entries (they override EXL3 dense weights)
    dense_st = official_dir / manifest["dense"]["file"]
    dense_entries = read_st_header_entries(dense_st)
    official_keys = {e[0] for e in dense_entries}
    official_bases = set()
    for k in official_keys:
        for suf in (".weight", ".scale"):
            if k.endswith(suf):
                official_bases.add(k[:-len(suf)])

    # Parse existing EXL3 tensors.txt
    files: list[str] = []
    file_map: dict[str, int] = {}

    def add_file(rel_or_abs: str) -> int:
        if rel_or_abs not in file_map:
            file_map[rel_or_abs] = len(files)
            files.append(rel_or_abs)
        return file_map[rel_or_abs]

    src_files: dict[int, str] = {}
    kept_tensors: list[tuple[str, str, int, int, int, list[int]]] = []
    for line in (src_pack / "tensors.txt").read_text().splitlines():
        if not line:
            continue
        parts = line.split()
        if parts[0] == "file":
            idx = int(parts[1])
            src_files[idx] = parts[2]
        elif parts[0] == "t":
            name, dtype, fidx, off, nb = parts[1], parts[2], int(parts[3]), int(parts[4]), int(parts[5])
            dims = [int(x) for x in parts[6:]]
            # Skip EXL3 dense matrices replaced by official dense_st (keep mtp.*, head.*, embed, vision, aligner, engram, experts!)
            if ".ffn.experts." not in name and not name.startswith("mtp.") and not name.startswith("head.") and ".engram.embed." not in name:
                if name in official_keys:
                    continue
                is_replaced = False
                for suf in (".trellis", ".suh", ".svh", ".mul1", ".mcg", ".scale"):
                    if name.endswith(suf) and name[:-len(suf)] in official_bases:
                        is_replaced = True
                        break
                if is_replaced:
                    continue
            orig_name = src_files[fidx]
            abs_target = Path(orig_name) if Path(orig_name).is_absolute() else (exl3_dir / orig_name)
            rel_path = os.path.relpath(abs_target, out_dir).replace(os.sep, "/")
            ni = add_file(rel_path)
            kept_tensors.append((name, dtype, ni, off, nb, dims))

    # Add official dense file + tensors
    dense_rel = os.path.relpath(dense_st, out_dir).replace(os.sep, "/")
    dense_fi = add_file(dense_rel)
    for k, dt, off, nb, shape in dense_entries:
        kept_tensors.append((k, dt, dense_fi, off, nb, shape))

    # Add MXFP4P2 layer sidecars
    n_exp = int(manifest["n_exp"])
    blob_size = int(manifest["blob_size"])
    for info in manifest["layers"]:
        li = int(info["layer"])
        lp = official_dir / info["file"]
        lrel = os.path.relpath(lp, out_dir).replace(os.sep, "/")
        lfi = add_file(lrel)
        kept_tensors.append((f"layers.{li}.ffn.experts.mxp2", "MXFP4P2", lfi, 0, n_exp * blob_size, [n_exp, blob_size]))

    with (out_pack / "tensors.txt").open("w") as f:
        for i, fp in enumerate(files):
            f.write(f"file {i} {fp}\n")
        for name, dtype, fi, off, nb, dims in kept_tensors:
            ds = " ".join(str(d) for d in dims)
            f.write(f"t {name} {dtype} {fi} {off} {nb}" + (f" {ds}" if ds else "") + "\n")

    print(f"Assembled hybrid pack at {out_pack}: {len(files)} files, {len(kept_tensors)} tensors "
          f"(overlaid {len(dense_entries)} official dense + {len(manifest['layers'])} MXFP4P2 layer files).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_mutually_exclusive_group(required=True)
    sub.add_argument("--export-official", action="store_true")
    sub.add_argument("--assemble-hybrid", action="store_true")
    ap.add_argument("--official-dir")
    ap.add_argument("--exl3-dir")
    ap.add_argument("--official-export")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--skip-embed-vision", action="store_true", default=True)
    ap.add_argument("--verify-sample", type=int, default=32)
    a = ap.parse_args()
    if a.export_official:
        if not a.official_dir:
            ap.error("--export-official requires --official-dir")
        return cmd_export_official(a)
    if not a.exl3_dir or not a.official_export:
        ap.error("--assemble-hybrid requires --exl3-dir and --official-export")
    return cmd_assemble_hybrid(a)


if __name__ == "__main__":
    sys.exit(main())
