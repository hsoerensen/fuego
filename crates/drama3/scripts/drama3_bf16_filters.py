"""drama3_bf16_filters.py OUT_DIR: the resampling filters of the BF16 clip encoder, written to OUT_DIR/model.safetensors.

SGLang-Omni resamples clips with torchaudio on the CPU, which computes the filter in float32 with PyTorch's sine and cosine. Their last
bits depend on the processor, so the filters are kept as values. Run it on the DGX Spark with PyTorch 2.14.1 and torchaudio 2.11.0. For every
rate it checks that adding one product after another with fused multiply-adds gives torchaudio's samples in every bit, and as many."""
import math
import pathlib
import sys

import torch
from safetensors.torch import save_file
from torchaudio.functional import resample
from torchaudio.functional.functional import _get_sinc_resample_kernel

TARGET = 44_100
RATES = [8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 48_000, 96_000]  # 88.2 kHz takes another way through PyTorch


def summed(x, filters, width, old):
    padded = torch.nn.functional.pad(x, (width, width + old))
    pieces = padded.unfold(0, filters.shape[1], old)
    total = torch.zeros(pieces.shape[0], filters.shape[0])
    for i in range(filters.shape[1]):
        total = (pieces[:, None, i].double() * filters[None, :, i].double() + total.double()).float()
    # torchaudio rounds the length to float32 before it rounds up.
    return total.reshape(-1)[: int(torch.ceil(torch.as_tensor(filters.shape[0] * x.numel() / old)))]


def main(out):
    torch.manual_seed(1)
    tables = {}
    for rate in RATES:
        common = math.gcd(rate, TARGET)
        old, new = rate // common, TARGET // common
        filters, width = _get_sinc_resample_kernel(rate, TARGET, common, 6, 0.99, "sinc_interp_hann", None, torch.device("cpu"), torch.float32)
        filters = filters.reshape(new, -1).contiguous()
        assert filters.shape[1] == 2 * width + old
        for samples in (1, 777, rate // 3, rate + 13, 142_683, 269_723):
            x = torch.randn(samples) * 0.1
            theirs = resample(x[None], rate, TARGET)[0]
            assert torch.equal(summed(x, filters, width, old), theirs), f"{rate} Hz, {samples} samples: another order of summing"
        tables[str(rate)] = filters
        print(rate, tuple(filters.shape), "equal")
    pathlib.Path(out).mkdir(parents=True, exist_ok=True)
    save_file(tables, f"{out}/model.safetensors")


if __name__ == "__main__":
    main(*sys.argv[1:])
