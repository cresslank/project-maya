"""Pack the 1214 Antigravity v6 core's text sidecar, without its EXL3 base edits.

python3 tools/ds4/pack_domain.py 001_core_v6_champion_moe4.safetensors domain.bin
Then set MAYA_DS4_DOMAIN to the output file for text inference.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

# catonooka/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Antigravity-v6
# d070982580cfdbb91e3f9e6960dbfec8b33322c2, sidecars/001_core_v6_champion_moe4.safetensors
CORE_SHA256 = "fda780238c31bc6639ce8f99a26e5223b011c55f1011ed30050ccf9f4626224e"


def pack(source: Path, output: Path):
    data = np.memmap(source, dtype=np.uint8, mode="r")
    if hashlib.sha256(data).hexdigest() != CORE_SHA256:
        raise ValueError("expected the pinned Antigravity v6 1214 core (SHA-256 mismatch)")
    base = 8 + int.from_bytes(data[:8], "little")
    header = json.loads(data[8:base].tobytes())

    # ds4_domain.cuh::Weights. The gate bias replaces the base text bias, not a delta.
    with output.open("xb") as f:
        f.write(b"DS4DOM01")
        for layer in range(20, 40):
            for name in ("ffn.gate.bias", "moe_router.b", "moe_router.tau", "moe_lora.scale",
                         "moe_router.W", "moe_lora.A", "moe_lora.B"):
                t = header[f"layers.{layer}.{name}"]
                lo, hi = t["data_offsets"]
                raw = data[base + lo:base + hi]
                if name == "moe_lora.B":  # coalesced reads along the output dimension
                    raw = np.ascontiguousarray(raw.view("<f2").reshape(t["shape"]).T)
                f.write(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack(args.source, args.output)
