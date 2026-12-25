# Fuego Architecture & Design

**All Sparks. Only Sparks.**

Fuego is an opinionated, Spark-native LLM inference engine and reproducible benchmark suite built exclusively for **NVIDIA DGX Spark** (GB10, `sm_121a`, 128 GB unified LPDDR5X per box, 20-core Grace ARM CPU, dual 200GbE ConnectX-7 RoCEv2).

## 1. Philosophy (The Fuego Constitution)

1. **Opinionated for DGX Sparks ("You can't tame the Fuego").** Pick your Spark count (1, 2, 4, or 8) and model, and Fuego gives you the single best tested configuration and copy-paste command out of the box. Advanced knobs exist, but the default setup is the one we actually run.
2. **Fastest real-world value, not chasing synthetic numbers.** We optimize for usable everyday quality and real problem-solving speed, not inflated short-prompt `tok/s` or artificial output caps. Defaults are usable out of the box (`max_tokens=4096`, clean channel isolation, HTTP 400 on context overflow, real `tool_calls` parsing, lossless sampling).
3. **Open, checksummed proof for every score.** Every benchmark artifact in `bench/results/` is pinned by SHA-256 checksum, exact 40-character engine revision, model weights revision, and protocol manifest. Public scores on [enfuego.dev](https://enfuego.dev) are ingested directly from these verified artifacts.

## 2. Target Hardware & Topologies

| Setup | Hardware | Topology | Primary Models |
| --- | --- | --- | --- |
| **1 Spark** | 1x DGX Spark (128 GB) | Local | Muse Glimmer 1.5 30B NVFP4 + DFlash2 |
| **2 Sparks** | 2x DGX Spark (256 GB) | Dual-rail 200GbE ConnectX-7 RoCEv2 | Muse Glimmer 1.5 30B NVFP4 + DFlash2 |
| **4 Sparks** | 4x DGX Spark (512 GB) | Switch 1-Hop Direct / Direct Ring RoCEv2 | DeepSeek-V4.1-Flash (FP8+MXFP4 + DSpark + Engram), Muse Glimmer 1.5 30B NVFP4 + DFlash2 |
| **8 Sparks** | 8x DGX Spark (1 TB) | Switch fabric (in progress) | 8-Spark scaling and high-concurrency serving |

## 3. Workspace Layout

- **`crates/kernels`**: Custom CUDA `sm_121a` kernels compiled via `nvcc` in `build.rs`:
  - `W4A16_NVFP4` and `MXFP4` / `FP8` GEMMs tuned for GB10's unified memory bandwidth and tensor cores.
  - Fused RMSNorm, SwiGLU, sliding-window RoPE and global NoPE attention, DeepSeek MLA / compressed KV attention, and logit softcapping.
- **`crates/rdma`**: Zero-NCCL, one-sided `libibverbs` `RDMA_WRITE` collectives with UMA trailing-flag polling:
  - Switch 1-Hop Direct AllReduce and AllGather for small payloads (`<= 45 KB`).
  - Dual-rail 200GbE striping and direct ring fallback for switchless clusters.
- **`crates/spec`**: Exact lossless speculative verification primitives (`UniVer` tree verification, `Saguaro` async pre-draft cache, continuous batch scheduler).
- **`crates/model`**: Safetensors weight loaders and GPU forward-pass runners:
  - `muse.rs` + `dflash2.rs`: `Muse-Glimmer-1.5-30B-NVFP4` (52 dense layers, 3 sliding-2048 + 1 global NoPE) + 5-layer `DFlash2` drafter (`block_size=16`, CUDA-graphed `T=1`, `T=16`, and batched decode).
  - `deepseek_v41.rs` + `engram.rs`: `DeepSeek-V4.1-Flash` (40 layers, FP8 dense + MXFP4 routed experts, compressed KV indexer, `Engram` table, 3-layer `DSpark` drafter).
  - Exact full-vocabulary multi-shard `top_p` nucleus sampler (`try_nucleus_from_shard_summaries` with exact shard `(max, sum_exp)` -> `Z_full` and automatic full-vocabulary fallback on flat distributions).
- **`crates/engine`**: OpenAI-compatible HTTP/SSE server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`):
  - `server.rs` (Muse) and `ds_server.rs` (DeepSeek) sharing clean stateful reasoning/content channel parsers (`MuseChannelParser`, `DsThinkParser`), identical SSE and non-streaming output, `usage.completion_tokens_details.reasoning_tokens`, `usage.prompt_tokens_details.cached_tokens`, HTTP 400 `context_length_exceeded` rejection, OpenAI `tool_calls` JSON parsing, and exact lossless Leviathan speculative rejection sampling across TP1, TP2, and TP4.
- **`scripts/` & `bench/`**:
  - `bench/test_engine_contract.py`: 13-check live HTTP/SSE contract gate (channel isolation, forced-prefix sampling past token 1, seed repeatability, HTTP 400 overflow, batched C=4 correctness, prefix cache reuse, `tool_calls`, 8K needle retrieval).
  - `scripts/eval_fuego.py` & `scripts/eval_broad.py`: Deterministic FIRE quality evaluator (240 items: 60 GPQA Diamond, 60 MMLU-Pro, 60 IFEval, 60 LiveCodeBench) with exact per-question monotonic `solve_time` and `truncated_count` tracking.
  - `bench/muse_context_sweep.py` & `bench/muse_concurrency_sweep.py`: 1K/8K/32K solo speed and multi-user concurrency sweeps.
  - `bench/results/validate.py` & `test_validate.py`: Strict registry, hash, protocol, and telemetry validator run in CI on every push.
  - `scripts/ci_spark.sh`: 3-gate Spark hardware and SparkModelBench Protocol 4 CI script.

## 4. Measurement & Ranking Model

- **Quality Score (FIRE):** Accuracy across 240 stratified tasks (60 GPQA Diamond, 60 MMLU-Pro, 60 IFEval, 60 LiveCodeBench). Thinking Off uses `max_tokens=4096, temperature=0.0, top_p=1.0`; Thinking On uses `max_tokens=16384, temperature=0.6, top_p=0.95` with deterministic per-item seeds.
- **Problem-Solving Speed (Headline Solo Speed):** Scored from real average wall-clock time per FIRE problem (`100 * 10 / (mean_solve_s + 10)`), naturally penalizing over-thinking and rewarding concise, fast models.
- **Token Speed & Team Speed:** Measured separately at 1K, 8K, and 32K input sizes (solo reply time, `tok/s`, prefix-cache reuse, and multi-user concurrency sweeps) and displayed alongside Problem-Solving Speed.
- **Best Value (Fuego's Pick):** For every model (local and cloud), Fuego tests all supported thinking levels and picks the highest combined `0.5 * Quality + 0.5 * Speed` setting as its opinionated recommendation.

## 5. Active Roadmap

1. **Complete Solve Speed + Thinking sweeps** across DeepSeek 4-Spark (Off + On) and Muse 1/2/4-Spark (Off + Low/Medium/High) on `quality_v1_2_protocol`.
2. **SparkModelBench Protocol 4 readiness** (`Enntity/sparkmodelbench`):
   - `/v1/completions` prompt logprobs (`echo=true, logprobs=1`) for zero-drift prompt NLL fidelity.
   - `usage.prompt_tokens_details.cached_tokens` reporting (cold vs warm prefill verification).
   - Batched context > 16K for Staggered C4 and expanded DeepSeek context (64K/128K) for 2-hop needles.
   - Streaming `tool_calls` and multi-slot prefix cache for concurrent agent loops.
3. **DeepSeek 4-Spark speed optimization & 8-Spark scaling**: GPU-fused nucleus sampling, faster prefill/decode kernels, and 8-Spark fabric support.
