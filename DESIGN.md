# Spark Inference Engine v0.1 Architecture Spec (`fuego`)

Target hardware: NVIDIA DGX Spark (GB10, `sm_121a`, 128 GB unified LPDDR5X at ~236 GB/s, 48 SMs, 20-core Grace ARM CPU, dual 200GbE ConnectX-7 RoCEv2).
First target model: **`meta-models/Muse-Glimmer-1.5-30B-NVFP4`** (17.43 GB, 52 dense layers, `hidden=6656`, `intermediate=19968`, `32` Q heads / `2` KV heads, `head_dim=128`, 3 sliding-2048 RoPE + 1 global NoPE repeating, ModelOpt `W4A16_NVFP4`/`NVFP4` group 16) + **`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`** (1.87 GB, 5-layer `DFlash2DraftModel`, `block_size=16`, hooked to target layers `[1, 13, 25, 37, 49]`).

## 1. Core Thesis (Grounded in Measured GB10 + CRS812 Physics)

1. **Dense verification up to `T=16..32` is nearly free on GB10** (<2.3% latency delta vs `T=1` measured on `rank2`). Unlike MoE models, Muse Glimmer 1.5 is dense (zero expert scattering), so verifying a 16-to-32-node speculative tree costs almost the same milliseconds as 1 token.
2. **Kill the serial DFlash2 draft stall with Saguaro on Spark #4.** On 4 switched Sparks (`CRS812` today, expanding cleanly to 8 Sparks in January):
   - **Ranks 0, 1, 2 (3 Verifier Sparks, TP3)**: Each holds ~5.8 GB of target weights (~25 ms memory read + ~2 ms AllReduces = **~27 ms/round**). As layers `1, 13, 25, 37, 49` finish, Rank 0 pushes the 5 hidden-state slices (~1 MB, ~40 us over 2-rail 196 Gbps RoCEv2) to Rank 3 *before* layers 50, 51, and the `202048 x 6656` LM head even finish.
   - **Rank 3 (Dedicated Saguaro Pre-Drafter Spark)**: Runs the 1.87 GB `DFlash2` model (~8 ms/pass) asynchronously while Ranks 0..2 finish verification, pre-computing `F=4..8` speculative 16-token blocks / trees for the highest-probability `(accepted_len, bonus_token)` outcomes. On a cache hit (~86% to 88% measured at `F=8..16`), Rank 3 fans the next 4 KB draft tree to Ranks 0..2 in **~3.9 us one-way** (7.74 us RTT measured on CRS812), dropping drafting stall to 0 ms.
   - **4-Spark TP4 mode** (for 300B+ models like DeepSeek-V4.1-Flash or Mistral 5 Flash on 4 Sparks, and **4+1+1+2** or **EP8** once all 8 Sparks hit one switch in January): uses the exact same transport and verifier core.
3. **Strict losslessness via UniVer Conditional Optimal Transport.** Every draft tree (16 to 32 nodes built by branching high-entropy positions in DFlash2) is verified with exact bottom-up Conditional OT coupling (`crates/spec`), guaranteeing 0.00 distribution drift vs the target model while adding +9% to +15% accepted tokens over standard sequential rejection.
4. **Zero-NCCL Switch-First One-Sided RDMA (`crates/rdma`).** Uses `libibverbs` `RDMA_WRITE` + trailing 64-bit sequence flag polling in UMA memory (no CQ interrupts, no NCCL):
   - `<= 45 KB`: **Switch 1-Hop Direct AllReduce** (measured **9.42 us** median / **12.86 us** p99 at 11 KB).
   - `45 to 120 KB`: **Switch 2-Hop Recursive Doubling** (measured **34.16 us** at 90 KB) or dual-rail 1-Hop Direct for lowest p99.
   - `>= 180 KB`: **Bandwidth-optimal Ring** (`ReduceScatter + AllGather`, 1.5x wire bytes).

## 2. Workspace Layout (`~/src/fuego` on `rank0`)

- `crates/rdma`: Safe Rust wrapper over `libibverbs` one-sided `RDMA_WRITE` ring/switch collectives + Saguaro 1-to-N fan-out + adaptive size router.
- `crates/spec`: Exact lossless **UniVer Conditional OT** tree verifier, 4D causal tree attention mask/position builder, and **Saguaro** async outcome cache (`F=1..16` geometric fan-out).
- `crates/kernels`: CUDA `sm_121a` (`nvcc 13.0`) kernels built via `build.rs`:
  - Fused `W4A16_NVFP4` (`group_size=16`, FP4 E2M1 + FP8 E4M3 group scale + FP32 tensor scale) multi-token GEMM (`T=1..32`, register-decoded for GB10's high compute-to-bandwidth ratio, with inline PTX `mma.sync` path for `sm_121a` in M2).
  - Fused RMSNorm (pre/post attention & pre/post FFN, matching Muse Glimmer's 4-norm block), SwiGLU, sliding-window RoPE / global NoPE attention, logit softcapping (`tanh(x/20)*20` + `output_multiplier`).
- `crates/model`: Safetensors header & ModelOpt `hf_quant_config.json` loader for `Muse-Glimmer-1.5-30B-NVFP4` and `DFlash2DraftModel`.
- `crates/engine`: Verifier worker, Saguaro pre-drafter worker, and OpenAI-compatible server.

## 3. Milestones

- **M1 (Today):** Workspace scaffold + `crates/spec` (exact lossless UniVer OT + Saguaro unit tests) + `crates/rdma` (adaptive `libibverbs` crate compiling on GB10) + `crates/kernels` (real `sm_121a` `W4A16_NVFP4` multi-token `T=1..32` CUDA kernel verified for accuracy + cache-proof GB/s on `rank0` using Muse Glimmer's exact `6656 x 19968` and `6656 x 6656` shapes).
- **M2 (Next):** Download `Muse-Glimmer-1.5-30B-NVFP4` (17.4 GB) + `DFlash2` assistant (1.87 GB) onto `rank0`, implement full 52-layer forward pass + sliding/global NoPE KV cache on 1 Spark, verify bit-accurate / logit-matched output against Hugging Face reference.
- **M3:** Wire `DFlash2` + `UniVer` 16-to-32-node tree verification on 1 Spark, measure single-Spark lossless tok/s and DeepSWE / HumanEval / GSM8K parity.
- **M4:** Deploy **3 Verifiers (TP3) + 1 Saguaro Pre-Drafter** across the 4 CRS812 switched Sparks (`rank0`, `rank1`, `rank2`, `rank3`) with CUDA graphs + 2-rail one-sided RDMA, targeting **200+ tok/s single-stream** lossless on Muse Glimmer 1.5 30B NVFP4.
- **M5 (January 8-Spark switch):** Scale to **8 Sparks on one switch** (`4+1+1+2` elastic pool + `EP8` hot-expert replication for 300B+ frontier MoEs like DeepSeek-V4.1-Flash and Mistral 5 Flash).
