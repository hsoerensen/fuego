"""drama3_fold_bf16.py codec.pth OUT_DIR: the convolution weights of the BF16 clip encoder, written to OUT_DIR/model.safetensors.

SGLang-Omni folds the weight norm on the GPU, which rounds differently from the CPU of drama3_codec_to_safetensors.py. This does on the
CPU what PyTorch's GPU kernel does (aten/src/ATen/native/cuda/WeightNorm.cu, v2.14.1): 256 threads sum every 256th square with fused
multiply-adds, then add up in halves; the weight is g * v * (1 / norm), rounded to BF16. Needs torch and safetensors."""
import pathlib
import sys

import torch
from safetensors.torch import save_file

THREADS = 256
FORMATS = [(".parametrizations.weight.original0", ".parametrizations.weight.original1"), (".weight_g", ".weight_v")]


def norm(rows):
    padded = torch.nn.functional.pad(rows, (0, -rows.shape[1] % THREADS)).view(rows.shape[0], -1, THREADS).double()
    total = torch.zeros(rows.shape[0], THREADS)
    for k in range(padded.shape[1]):
        total = (padded[:, k] * padded[:, k] + total.double()).float()
    while total.shape[1] > 1:
        half = total.shape[1] // 2
        total = total[:, :half] + total[:, half:]
    return total.sqrt()


def main(source, out):
    state = torch.load(source, mmap=True, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    folded = {}
    for name in state:
        for g, v in FORMATS:
            if name.endswith(g) and name.startswith(("encoder.", "quantizer.")) and "upsample" not in name:
                base = name[: -len(g)]
                direction = state[base + v].float()
                rows = direction.reshape(direction.shape[0], -1)
                weight = state[name].float().view(-1, 1) * rows * (1 / norm(rows))
                folded[base + ".weight"] = weight.to(torch.bfloat16).reshape(direction.shape).contiguous()
    pathlib.Path(out).mkdir(parents=True, exist_ok=True)
    save_file(folded, f"{out}/model.safetensors")
    print(len(folded), "weights")


if __name__ == "__main__":
    main(*sys.argv[1:])
