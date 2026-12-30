"""Pack the pinned 1214 Authority Span-LoRA as layer-major, untransposed BF16 pairs."""

import argparse
import hashlib
import json
from pathlib import Path


SHA256 = "19476dfc29f21190a651732c9fe6e3894e27132a27a9ee573d04289248a0e4a7"
# Order matches ds4_authority.cuh. Each pair is A[input,16], B[16,output].
PROJECTIONS = (
    ("attn.linears.wq_a", 5120, 1280),
    ("attn.linears.wkv", 5120, 512),
    ("attn.linears.wo_b", 8192, 5120),
    ("ffn.shared_experts.w1", 5120, 2304),
    ("ffn.shared_experts.w3", 5120, 2304),
    ("ffn.shared_experts.w2", 2304, 5120),
)


def pack(snapshot: Path, output: Path) -> None:
    config = json.loads((snapshot / "adapter_config.json").read_text())
    expected = {
        "base_model_name_or_path": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "format": "hyperflare-span-lora-v1",
        "r": 16, "rank": 16, "lora_alpha": 16, "lora_scale": 1,
        "use_rslora": False, "fan_in_fan_out": False,
        "adapter_layers": list(range(40)), "adapter_sha256": SHA256,
        "target_modules": ["wq_a", "wkv", "wo_b", "shexp_w1", "shexp_w3", "shexp_w2"],
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"unsupported Authority config: {key}")
    raw = (snapshot / "adapter_model.safetensors").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("expected the pinned 1214 Authority adapter_model.safetensors")
    start = 8 + int.from_bytes(raw[:8], "little")
    tensors = json.loads(raw[8:start])
    data = memoryview(raw)[start:]
    pairs = []
    for layer in range(40):
        for module, inputs, outputs in PROJECTIONS:
            for factor, shape in (("a", [inputs, 16]), ("b", [16, outputs])):
                name = f"blocks.{layer}.{module}.lora_{factor}"
                tensor = tensors.pop(name)
                if tensor["dtype"] != "BF16" or tensor["shape"] != shape:
                    raise ValueError(f"unsupported tensor: {name}")
                begin, end = tensor["data_offsets"]
                pairs.append(data[begin:end])
    if tensors:
        raise ValueError("unexpected Authority tensors")
    with output.open("xb") as dest:
        dest.write(b"MAYA-AUTHORITY1\n")
        dest.writelines(pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack(args.snapshot, args.output)
