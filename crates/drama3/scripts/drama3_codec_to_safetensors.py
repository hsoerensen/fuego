#!/usr/bin/env python3
"""Convert the Drama 3 codec checkpoint (codec.pth) to the safetensors directory Fuego loads.

    drama3_codec_to_safetensors.py codec.pth OUT_DIR

Refuses any other codec.pth than that of the model revision below. Reads the pickle with
weights_only=True, folds every weight norm (g * v / |v|) into one float32 tensor, checks every name,
shape and type, and writes OUT_DIR/model.safetensors, always the same bytes. Needs torch and
safetensors; offline use only.
"""
import hashlib
import json
import os
import sys

import torch
from safetensors.torch import save_file

REVISION = "9718202c34c295af2c12a665b715f2669797a2c3"  # of fishaudio/drama-3
SOURCE_SHA256 = "74fc41c5a7151c6f350af8bd7e5d6e3accfcc7f3dfbfac23afd35af07052bb2f"
# Of the result, as in codec/mod.rs. Fuego loads no other file.
SHA256 = "a443a1eb578c936574aa64c4e123757256e82f49b04093494ab4c6ef19c439c6"
# Names what the file is. Part of its bytes, so of the hash.
FORMAT = {"format": "fuego-drama3-codec", "format_version": "1"}
# (suffix of the magnitude, suffix of the direction): PyTorch's two weight-norm formats.
WEIGHT_NORMS = [(".parametrizations.weight.original0", ".parametrizations.weight.original1"), (".weight_g", ".weight_v")]


def expected():
    """Shape of every tensor of the converted codec."""
    out = {}

    def conv(name, shape, bias):
        out[f"{name}.weight"], out[f"{name}.bias"] = shape, (bias,)

    def residual_units(prefix, first, c):
        for unit in range(3):
            p = f"{prefix}.{first + unit}.block"
            out[f"{p}.0.alpha"] = out[f"{p}.2.alpha"] = (1, c, 1)
            conv(f"{p}.1.conv", (c, c, 7), c)
            conv(f"{p}.3.conv", (c, c, 1), c)

    def transformer(prefix, layers, positions):
        for i in range(layers):
            p = f"{prefix}.layers.{i}"
            out[f"{p}.attention.wqkv.weight"] = (3072, 1024)
            out[f"{p}.attention.wo.weight"] = (1024, 1024)
            out[f"{p}.feed_forward.w1.weight"] = out[f"{p}.feed_forward.w3.weight"] = (3072, 1024)
            out[f"{p}.feed_forward.w2.weight"] = (1024, 3072)
            for n in ("attention_norm.weight", "ffn_norm.weight", "attention_layer_scale.gamma", "ffn_layer_scale.gamma"):
                out[f"{p}.{n}"] = (1024,)
        out[f"{prefix}.norm.weight"] = (1024,)
        out[f"{prefix}.freqs_cis"] = (positions, 32, 2)

    conv("encoder.block.0.conv", (64, 1, 7), 64)
    for i, stride in enumerate((2, 4, 8, 8)):
        p, c = f"encoder.block.{i + 1}.block", 64 << i
        residual_units(p, 0, c)
        out[f"{p}.3.alpha"] = (1, c, 1)
        conv(f"{p}.4.conv", (2 * c, c, 2 * stride), 2 * c)
    transformer("encoder.block.4.block.5", 4, 16384)
    out["encoder.block.5.alpha"] = (1, 1024, 1)
    conv("encoder.block.6.conv", (1024, 1024, 3), 1024)

    for name, size in [("semantic_quantizer.quantizers.0", 4096)] + [(f"quantizer.quantizers.{i}", 1024) for i in range(9)]:
        out[f"quantizer.{name}.codebook.weight"] = (size, 8)
        conv(f"quantizer.{name}.in_proj", (8, 1024, 1), 8)
        conv(f"quantizer.{name}.out_proj", (1024, 8, 1), 1024)
    for i in range(2):
        for direction in ("downsample", "upsample"):
            p = f"quantizer.{direction}.{i}"
            conv(f"{p}.0.conv", (1024, 1024, 2), 1024)
            conv(f"{p}.1.dwconv.conv", (1024, 1, 7), 1024)
            conv(f"{p}.1.norm", (1024,), 1024)
            conv(f"{p}.1.pwconv1", (4096, 1024), 4096)
            conv(f"{p}.1.pwconv2", (1024, 4096), 1024)
            out[f"{p}.1.gamma"] = (1024,)
    transformer("quantizer.pre_module", 8, 4096)
    transformer("quantizer.post_module", 8, 4096)

    conv("decoder.model.0.conv", (1536, 1024, 7), 1536)
    for i, stride in enumerate((8, 8, 4, 2)):
        p, c = f"decoder.model.{i + 1}.block", 1536 >> i
        out[f"{p}.0.alpha"] = (1, c, 1)
        conv(f"{p}.1.conv", (c, c // 2, 2 * stride), c // 2)
        residual_units(p, 2, c // 2)
    out["decoder.model.5.alpha"] = (1, 96, 1)
    conv("decoder.model.6.conv", (1, 96, 7), 1)
    return out


def fold(state):
    """The state dict without weight norm and without the attention mask buffers."""
    out = {}
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor):
            raise SystemExit(f"{name} is a {type(tensor).__name__}, not a tensor; this is not a Drama 3 codec checkpoint")
        if name.endswith("causal_mask"):
            continue
        for g, v in WEIGHT_NORMS:
            if name.endswith(v):
                partner = name[: -len(v)] + g
                if partner not in state:
                    raise SystemExit(f"{name} has no {partner}: the weight norm is incomplete")
                tensor = None  # folded with its partner
            elif name.endswith(g):
                base = name[: -len(g)]
                if base + v not in state:
                    raise SystemExit(f"{name} has no {base + v}: the weight norm is incomplete")
                # The function torch's own weight norm evaluates; all norms here are over dim 0.
                name, tensor = base + ".weight", torch._weight_norm(state[base + v], tensor, 0)
                break
        if tensor is None:
            continue
        if name in out:
            raise SystemExit(f"{name} appears twice")
        out[name] = tensor.contiguous().clone()
    return out


def check(tensors):
    want = expected()
    problems = [f"missing: {n}" for n in want if n not in tensors] + [f"unexpected: {n}" for n in tensors if n not in want]
    for name in want.keys() & tensors.keys():
        t, dtype = tensors[name], torch.bfloat16 if name.endswith("freqs_cis") else torch.float32
        if tuple(t.shape) != want[name] or t.dtype != dtype:
            problems.append(f"{name}: expected {dtype} {want[name]}, found {t.dtype} {tuple(t.shape)}")
    if problems:
        more = f"\n  and {len(problems) - 10} more" if len(problems) > 10 else ""
        raise SystemExit("this is not a Drama 3 codec checkpoint:\n  " + "\n  ".join(problems[:10]) + more)


def sort_metadata(path):
    """safetensors writes the metadata in random order; the file must not depend on that."""
    with open(path, "r+b") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
        header["__metadata__"] = dict(sorted(header["__metadata__"].items()))
        text = json.dumps(header, separators=(",", ":")).encode().ljust(size)
        if len(text) != size:
            raise SystemExit("this version of safetensors writes another header; the result would not be the file Fuego loads")
        f.seek(8)
        f.write(text)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    source, target = sys.argv[1:]
    digest = sha256(source)
    if digest != SOURCE_SHA256:
        raise SystemExit(f"{source}: found SHA-256 {digest}; expected {SOURCE_SHA256}, codec.pth of fishaudio/drama-3 at revision {REVISION}")
    state = torch.load(source, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(state, dict):
        raise SystemExit(f"{source} holds a {type(state).__name__}, not a state dict; this is not a Drama 3 codec checkpoint")
    tensors = fold(state)
    check(tensors)
    os.makedirs(target, exist_ok=True)
    path = os.path.join(target, "model.safetensors")
    partial = f"{path}.{os.getpid()}.tmp"
    try:
        save_file(tensors, partial, metadata={**FORMAT, "source_sha256": digest})
        sort_metadata(partial)
        result = sha256(partial)
        if result != SHA256:
            raise SystemExit(f"the result has SHA-256 {result}, not {SHA256}: torch {torch.__version__} computes other last bits; try another version")
        os.replace(partial, path)
    finally:
        if os.path.exists(partial):
            os.remove(partial)
    print(f"{path}: {len(state)} tensors in, {len(tensors)} out, {os.path.getsize(path) / 1e6:.0f} MB, sha256 {result}")


if __name__ == "__main__":
    main()
