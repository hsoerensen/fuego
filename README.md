# Fuego

**From DGX Spark to Fuego.**

Fuego is a Blackwell-native (`sm_121a`) LLM inference engine written in Rust and CUDA C++, purpose-built for single and multi-node NVIDIA DGX Spark (GB10) clusters.

## Highlights

- **Blackwell `sm_121a` CUDA kernels (`fuego-kernels`):**
  - Native NVFP4 1x16 GEMV for `T=1` decode at the GB10 memory-bandwidth ceiling
  - Native Blackwell BF16 Tensor Core MMA (`m16n8k16`) for `T=2..32` speculative verification (exact `0.000` PyTorch logit parity)
  - L2-tiled `FP8xFP8` cuBLASLt prefill (`150+ TFLOPS` per Spark)
  - Blackwell BF16 Tensor-Core Flash-GQA prefill for both sliding-window BF16 and global NVFP4 KV cache
  - Single-pass `uint4` register-cached RMSNorm, fused post-norm + residual + TP reduction, and vectorized SwiGLU
- **128k context in 624 MB KV cache (`fuego-model`):**
  - Hybrid 4096-slot SWA ring buffer (BF16) + Global NVFP4 1x16 KV cache (3.5x smaller than BF16, 5/5 Needle-in-a-Haystack up to 120k tokens)
- **Zero-NCCL dual-rail 200GbE RoCEv2 (`fuego-rdma`):**
  - Direct libibverbs UMA RDMA with dual-rail striping, Switch 1-Hop Direct collectives (`TP = 1, 2, 4`), and `0%` GPU idle sleep on worker ranks
- **Speculative decoding & agent scheduling (`fuego-spec` + `fuego`):**
  - Lossless DFlash-2 block-diffusion speculative decoding (`EXACT_MATCH_AR=true`) and UniVer sampled tree verification
  - SpecSched critical-path continuous batching, multi-turn prefix KV cache reuse, OpenAI-compatible SSE streaming (`/v1/chat/completions`, `/v1/completions`), and native tool-call parsing

## Verified Benchmarks (Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 on Idle DGX Sparks)

### Decode & Long-Context Prefill

| Metric | 1 Spark (TP1) | 2 Sparks (TP2) | 4 Sparks (TP4) |
|---|---:|---:|---:|
| **Plain AR decode (`T=1`, no spec)** | 13.3 tok/s | 25.6 tok/s | 45.8 tok/s |
| **DFlash-2 CLI coding (`EXACT_MATCH_AR=true`)** | 122.0 tok/s | 171.2 tok/s | 252.7 tok/s |
| **HumanEval coding peak (20/20 pass@1)** | 122 tok/s | 171 tok/s | 297.1 tok/s |
| **Prefill 4k tokens** | 1,526 tok/s | 1,944 tok/s | 1,981 tok/s |
| **Prefill 29k / 37k tokens** | 1,359 tok/s (37k) | 2,152 tok/s (29k) | 2,182 tok/s (29k) |
| **Prefill 87k / 120k tokens** | 960 tok/s (120k) | 1,811 tok/s (87k) | 1,959 tok/s (87k) |
| **128k KV cache (1 stream)** | 624 MB | 312 MB / node | 312 MB / node |

### Official GuideLLM 0.9.0 Standardized Benchmark (512 in / 256 out, SSE streaming, 0 errors)

| Topology | C=1 TTFT (mdn) | C=1 ITL (mdn) | C=1 Out tok/s (sust / avg) | C=4 Out tok/s (sust / avg) | C=8 Out tok/s (sust / avg) |
|---|---:|---:|---:|---:|---:|
| **1 Spark (TP1)** | 382.9 ms | 10.7 ms | 81.2 / 87.0 | 92.5 / 107.3 | 97.2 / 135.1 |
| **2 Sparks (TP2)** | 261.2 ms | 7.1 ms | 122.1 / 129.7 | 145.8 / 168.4 | 154.6 / 195.5 |
| **4 Sparks (TP4)** | 245.9 ms | 5.4 ms | 154.1 / 164.7 | 194.6 / 225.2 | 202.5 / 284.8 |

Quality verified on `Muse-Glimmer-1.5-30B-NVFP4`:
- `0.000` PyTorch logit parity (`tok=13796, logit=17.674`)
- `39/40` (`97.5%`) GSM8K and `20/20` (`100%`) HumanEval (`170.6 tok/s` sustained across all 60 problems on TP4)
- `5/5` Needle-in-a-Haystack pass from 4k up to 120,015 tokens

## Workspace Layout

- `crates/kernels`: Blackwell `sm_121a` CUDA C++ kernels and C ABI FFI (`fuego-kernels`)
- `crates/rdma`: Zero-NCCL dual-rail 200GbE RoCEv2 transport and Switch collectives (`fuego-rdma`)
- `crates/spec`: UniVer lossless tree verifier and SpecSched scheduler (`fuego-spec`)
- `crates/model`: Safetensors loader, model runners, KV cache, and drafters (`fuego-model`)
- `crates/engine`: `fuego` CLI, multi-rank TP coordinator, and OpenAI HTTP/SSE server (`fuego`)
- `scripts/`: Evaluation and concurrency benchmark scripts

## Quick Start

```bash
# Build & test on a DGX Spark (CUDA 13.0 + Rust)
cargo build --release
cargo test --release

# Run 1-Spark OpenAI server (128k context)
./target/release/fuego serve --tp 1 --max-seq 131072 --http 0.0.0.0:8080 \
  --model /path/to/muse-glimmer-1.5-nvfp4 \
  --draft /path/to/muse-glimmer-1.5-dflash2

# Run 4-Spark TP4 over a 200GbE RoCEv2 switch
export FUEGO_TP4_IPS="10.0.0.11,10.0.0.12,10.0.0.13,10.0.0.14"
# On ranks 1..3:
./target/release/fuego tp4 --rank 1 --max-seq 131072 --model ... --draft ...
# On rank 0:
./target/release/fuego serve --tp 4 --max-seq 131072 --http 0.0.0.0:8080 --model ... --draft ...
```

## Roadmap

- Generalize `fuego-model` with pluggable `ModelArch` and `Drafter` traits while preserving static CUDA Graphs and Blackwell kernel specialization
- Add **DeepSeek-V4.1-Flash-1214 (DS1214)** support: fused `sm_121a` MoE, MLA, and native MTP drafter on 4-Spark and 8-Spark switches
- Quantize and TP-shard DFlash-2 to NVFP4 (cutting draft latency from ~14 ms to ~4 ms on TP4)
- Expand Switch collectives to `TP = 8` for 8-Spark single-switch clusters
