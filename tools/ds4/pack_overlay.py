#!/usr/bin/env python3
"""Fold one supported 1214 adapter into a new Maya pack on CPU (torch, safetensors, numpy).

The original shards stay in place. Only changed dense tensors go in overlay.bin.
This merges in FP32 and rounds to the pack dtype, not the official FP8 re-quantization
or a separate runtime LoRA matmul. Penance on stock 1214 is a cross-base experiment.
"""

import argparse
import hashlib
import math
import os
from pathlib import Path
import shutil
import tempfile

import torch
from safetensors.torch import load_file


# Pin both the layout/scale contract and its weights. In particular, do not treat
# arbitrary PEFT adapters or undamped training checkpoints as these exports.
EXPORTS = {
    "surgical": {
        "config.json": "5185866d9cd2fb4fd7d407128cead5c86d09181200375e3d8b2f33b149514e5e",
        "merge_lora_factors.safetensors": "0ae7a7d04dcf9b0f299179211b378b3047206fbba9af8387283d6ced3c1623de",
        "surgical_control_plane.safetensors": "111eacc2d193c76e380f33cde3ce0174f971f35cb79ab6023fe594bdccfab6bd",
    },
    "tinyerc5": {
        "adapter_config.json": "1b1aa3aa161b81d0e8ec1bf0c8bf8ca44fda5ea175d4ea7592dc78ca8bd95300",
        "adapter_model.safetensors": "6198d55a1782f1a1bf0148a510ebad1b50bba1d880c4ecec9365a838f6b3adce",
    },
    "penance": {
        "adapter_config.json": "982f5f125399ab8ca8d3482b39ff662dfa9bf9db50a86e03eaae86994b20d17e",
        "adapter_model.safetensors": "d68574456654f94f66222ba3ff0c7afc1687113de89c0f766529c33250534161",
    },
}


def identify(adapter):
    config = "adapter_config.json" if (adapter / "adapter_config.json").exists() else "config.json"
    digest = hashlib.sha256((adapter / config).read_bytes()).hexdigest()
    for kind, files in EXPORTS.items():
        if files.get(config) == digest:
            for name, expected in files.items():
                if name != config:
                    with (adapter / name).open("rb") as f:
                        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                            raise ValueError(f"{name}: SHA256 mismatch for {kind}")
            return kind
    raise ValueError(f"{config}: not a supported Surgical, TinyERC5 or Penance export")


def updates(adapter, kind, names):
    # Values are either replacements, per-row scaled deltas or (B, A) factors.
    changes = {}
    if kind == "surgical":
        control = load_file(adapter / "surgical_control_plane.safetensors", device="cpu")
        for key, value in control.items():
            if key.endswith(".__delta_fp8__"):
                name = key.removesuffix(".__delta_fp8__")
                changes[name] = (value, control[name + ".__delta_scale__"])
            elif not key.endswith(".__delta_scale__"):
                changes[key] = value
        for layer in (1, 14):
            prefix = f"layers.{layer}.engram."
            if prefix + "gate.weight" in names:  # GGUF can store just the product
                q = changes.pop(prefix + "q_weight")
                k = changes.pop(prefix + "k_weight")
                changes[prefix + "gate.weight"] = q.float() * k.float()

    filename = "merge_lora_factors.safetensors" if kind == "surgical" else "adapter_model.safetensors"
    factors = load_file(adapter / filename, device="cpu")
    for key, a in factors.items():
        if kind == "tinyerc5":  # MLX stores [in, rank] and [rank, out]
            if not key.endswith(".lora_a"):
                continue
            name = key.removesuffix(".lora_a").replace("blocks.", "layers.").replace(".linears.", ".")
            a, b = a.T, factors[key[:-1] + "b"].T
        else:
            suffix = ".lora_A.weight" if kind == "penance" else ".lora_A"
            if not key.endswith(suffix):
                continue
            name = key.removesuffix(suffix).removeprefix("base_model.model.")
            b = factors[key.replace(".lora_A", ".lora_B")]
        if name.endswith(".wo_a"):
            for i in range(a.shape[0]):
                changes[f"{name}.slice.{i}.weight"] = (b[i], a[i])
        else:
            changes[name + ".weight"] = (b, a)
    missing = changes.keys() - names
    if missing:
        raise ValueError(f"missing pack tensor: {min(missing)}")
    return changes


def merge(name, base, change):
    if isinstance(change, torch.Tensor):
        result = change
    else:
        left, right = change
        if left.dtype == torch.float8_e4m3fn:
            result = torch.addcmul(base.float(), left.float(), right)
        else:
            # All three exports use alpha/rank = 2. Surgical's 0.5 damping
            # is already in the released factors and control plane.
            if (left.size(0), right.size(1)) != base.shape:
                raise ValueError(f"{name}: incompatible LoRA dimensions")
            result = torch.addmm(base.float(), left.float(), right.float(), alpha=2.0)
    if result.shape != base.shape:
        raise ValueError(f"{name}: expected {tuple(base.shape)}, got {tuple(result.shape)}")
    result = result.to(base.dtype).contiguous()
    lo, hi = torch.aminmax(result)
    if not math.isfinite(lo) or not math.isfinite(hi):
        raise ValueError(f"{name}: non-finite merged weight")
    return result


def build(pack, adapter, out):
    if out.exists() or out.is_relative_to(pack) or out.is_relative_to(adapter):
        raise ValueError("--out must be a new directory outside both inputs")
    config = dict(line.split(" ", 1) for line in (pack / "ds4.txt").read_text().splitlines())
    if (config.get("model_name") != "DeepSeek-V4.1-Flash-1214" or config.get("num_hidden_layers") != "40"
            or config.get("hidden_size") != "5120" or "overlay" in config):
        raise ValueError("expected an unmodified DeepSeek-V4.1-Flash-1214 pack")
    model = Path(config["model_dir"])
    paths, tensors = [], {}
    for line in (pack / "tensors.txt").read_text().splitlines():
        fields = line.split()
        if fields[0] == "file" and int(fields[1]) == len(paths) and len(fields) == 3:
            paths.append((model / fields[2]).resolve(strict=True))
        elif fields[0] == "t" and fields[1] not in tensors:
            tensors[fields[1]] = fields
        else:
            raise ValueError(f"invalid or duplicate manifest entry: {line}")
    sizes = [path.stat().st_size for path in paths]
    relative = [os.path.relpath(path, out).replace(os.sep, "/") for path in paths]
    if any(len(path.encode()) > 4095 or len(path.split()) != 1 for path in relative):
        raise ValueError("Maya shard paths must be single tokens of at most 4095 bytes")
    kind = identify(adapter)
    if kind == "penance":
        print("Warning: Penance was trained on Blackfrost DERISKED, not stock 1214.")
    changes = updates(adapter, kind, tensors.keys())
    dtypes = {"BF16": torch.bfloat16, "F32": torch.float32}
    for name, fields in tensors.items():
        index, offset, nbytes = map(int, fields[3:6])
        if not (0 <= index < len(paths) and offset >= 0 and nbytes > 0 and offset + nbytes <= sizes[index]):
            raise ValueError(f"{name}: out of bounds shard reference")
        if name in changes:
            dtype = dtypes.get(fields[2])
            if dtype is None or nbytes != math.prod(map(int, fields[6:])) * dtype.itemsize:
                raise ValueError(f"{name}: expected dense BF16/F32 matching pack dimensions")

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        mapped = {}
        with (stage / "overlay.bin").open("wb") as f:
            for name, fields in tensors.items():
                if name not in changes:
                    continue
                index, offset, nbytes = map(int, fields[3:6])
                if index not in mapped:
                    mapped[index] = torch.from_file(str(paths[index]), shared=False, size=sizes[index], dtype=torch.uint8)
                base = mapped[index][offset:offset + nbytes].view(dtypes[fields[2]]).view(*map(int, fields[6:]))
                merged = merge(name, base, changes[name])
                f.write(bytes(-f.tell() % 64))
                fields[3:5] = [str(len(paths)), str(f.tell())]
                merged.view(torch.uint8).numpy().tofile(f)
        config.update(model_dir=str(out), overlay=kind)
        (stage / "ds4.txt").write_text("".join(f"{k} {v}\n" for k, v in config.items()))
        with (stage / "tensors.txt").open("w") as f:
            for i, path in enumerate(relative + ["overlay.bin"]):
                f.write(f"file {i} {path}\n")
            for fields in tensors.values():
                f.write(" ".join(fields) + "\n")
        shutil.copytree(pack / "tokenizer", stage / "tokenizer")
        shutil.copyfile(pack / "engram.bin", stage / "engram.bin")
        if (pack / "expert-profile.bin").is_file():
            shutil.copyfile(pack / "expert-profile.bin", stage / "expert-profile.bin")
        stage.rename(out)
    print(f"{kind}: {len(changes)} tensors in {out / 'overlay.bin'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", required=True, type=Path, help="Base 1214 pack directory")
    parser.add_argument("--adapter", required=True, type=Path, help="Local adapter snapshot directory")
    parser.add_argument("--out", required=True, type=Path, help="New pack directory")
    args = parser.parse_args()
    try:
        build(args.pack.resolve(), args.adapter.resolve(), args.out.resolve())
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
