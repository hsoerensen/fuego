# Fuego Model Testing & Publication Protocol (v1)

This document defines the exact, repeatable procedure for testing every model and hardware configuration in Fuego before publishing results to `bench/results/v1.json` (local DGX Spark setups) or `bench/results/cloud_v1.json` (cloud reference points).

Every published `"ready"` configuration must pass all gates below on a **single committed 40-character engine revision** with zero unverified estimates, zero skipped suites, and zero private metadata.

---

## 1. Test Dimensions & Hardware Matrix

### A. Local DGX Spark Profiles (`bench/results/v1.json`)
Each profile is uniquely keyed by model family, Spark count, and interconnect topology:
- `1 Spark`: `local` (single DGX Spark, no RDMA)
- `2 Sparks`: `switch` (200GbE dual-rail ConnectX-7 per Spark via 400GbE switch fabric) and `ring` (direct 200GbE dual-rail QSFP cable)
- `4 Sparks`: `switch` (200GbE dual-rail ConnectX-7 per Spark via 400GbE switch fabric, 1-hop full mesh) and `ring` (physical 4-node direct QSFP ring)
- `8 Sparks`: reserved (`planned`)

### B. Pre-Flight Environment Checks (Mandatory Before Every Run)
1. **Clean release binary**: Built from a clean git checkout of the exact committed 40-char `engine_revision` (`cargo build --release --bin fuego`, zero WIP diffs mixed in).
2. **Zero GPU contention**: Verify `0%` GPU utilization and no competing training/inference processes on every participating Spark before starting. If contention occurs mid-run, abort immediately and discard all speed timings from that run.
3. **Production service protection**: Any run that temporarily stops a shared cluster service must wrap execution in bounded `< 10 min` windows with `timeout` + `trap cleanup EXIT` and verify HTTP 200 `/health` restoration after every window.
4. **Exact launch provenance**: Record exact `--max-seq` (standard `36864` for 32K sweeps), `model` ID, `mode` (e.g. `tp1-dflash2`, `tp2-dflash2`, `tp4-dflash2`), explicit top-level `topology`, weights Hugging Face commit SHA (`weights_revision`), and `quantization`.

---

## 2. Standard Test Suite (Every Local Model Release)

Run Stages 1-3 for every solo `"ready"` release (plus Stage 4 for shared-use concurrency results) on the **same `engine_revision`** with deterministic greedy decoding (`temperature = 0.0`, `reasoning_effort = "none"` unless a thinking profile is explicitly being defined as a separate protocol):

### Stage 1: Exactness Parity & Diagnostic Sanity (`scripts/eval_fuego.py`)
- **Exact AR Parity**: `5 / 5` prompts (`--parity-prompts 5 --parity-tokens 64`) comparing speculative decode (`use_spec = true`) against plain autoregressive decode (`use_spec = false`).
  - **Release gate**: `exact_match_ar == true` (`parity_matched == 5`, `parity_total == 5`). Any mismatch keeps the profile in `"tuning"`.
- **Diagnostics**: `GSM8K (40)` and `HumanEval (20)` preserved in `eval.json` alongside FIRE Score v1.

### Stage 2: Official FIRE Score v1 (`scripts/eval_broad.py --protocol bench/results/quality_v1_protocol.json`)
- **Pinned protocol**: `protocol_sha256 = 4348240469357cc5c931d14f881af06a4b3e6640c7cce7c7f09063c836c34ff0`
- **Pinned grader**: `harness_sha256 = 43024ecd4e8be8544dd074bbf1e5465f004da3f054dd6969a9a052cac9132ded`
- **Pinned grader environment**: `/tmp/fire_venv` (`langdetect==1.0.9`, `nltk==3.9.1` with `punkt_tab`, seeded `DetectorFactory.seed = 0`).
- **Four equally weighted pillars (240 questions total, 25% each)**:
  1. **Knowledge**: `MMLU-Pro` (`60` stratified across all 14 categories)
  2. **Reasoning**: `GPQA Diamond` (`60` deterministic hash sample of 198)
  3. **Coding**: `LiveCodeBench v6` (`60`: 30 AtCoder stdin + 30 LeetCode functional; 10 easy / 10 medium / 10 hard each; all public + private tests in isolated resource-limited subprocesses)
  4. **Instruction Following**: `IFEval` (`60` strict prompt accuracy covering all 25 instruction types; empty responses rejected)
- **Rules**:
  - Never reuse responses from a different `engine_revision`.
  - Keep raw per-question responses privately outside git (`/tmp/...`) for cross-TP and cross-build root-cause diffs; never commit raw prompts or answers.
  - Merge Stage 1 diagnostic + parity counts into `bench/results/runs/<profile>/eval.json` with all 4 `task_ids_sha256` digests and `index_v1`.

### Stage 3: Single-User Speed & Long-Context Sweep (`bench/ds1214_head_to_head.py` + `bench/muse_context_sweep.py`)
1. **5-Workload SSE Decode**: `code_python`, `code_rust`, `chat_tech`, `json_struct`, `agentic_edit` (`256` output tokens each), cold prefill (`512`, `1024`, `2048`, `4096`), prefix cache speedup, and baseline concurrency sanity.
2. **1K / 8K / 32K Long-Context Sweep** (embedded as nested `context_sweep.sizes` inside `bench/results/runs/<profile>/speed.json`):
   - Target input lengths: `1024`, `8192`, `32768` (`prompt_tokens` calibrated within `+/- 32` tokens).
   - `3` fresh cold trials (`cached_prefix_tokens` strictly `0` or `68`) + `3` prefix-cached follow-up trials per length (`18` trials total).
   - Exact `256` visible output tokens per trial (`completion_tokens == 256`), recording `prompt_id`, `prompt_tokens`, `cached_prefix_tokens`, `completion_tokens`, `ttft_ms`, `decode_tps`, `total_ms`.
   - Metadata fields: `model`, `setup`, `topology`, `engine_revision`, `output_budget: 256`, `reasoning_effort: "none"`.

### Stage 4: Adaptive Multi-User Concurrency Sweep (`bench/muse_concurrency_sweep.py`, separately required for shared-use results; optional for solo-only `"ready"` releases)
- Output artifact: `bench/results/runs/<profile>/concurrency_sweep.json`, referenced from top-level `v1.json` `"concurrency_sweep"`.
- Target sizes: `1024`, `8192`, `32768` (starting with `8192`).
- **Level 1**: Anchored directly to validated Stage 3 `context_sweep` fresh trials (`{"status": "ok", "source": "context_sweep_anchor"}`), verifying matching `setup`, `model`, `topology`, and `engine_revision`.
- **Adaptive search (`1, 2, 4, 8, ...`)**:
  - Minimum doubling sweep is `1, 2, 4, 8` wherever safe (stopping earlier ONLY on confirmed `capacity_exceeded`).
  - Balanced unique fresh prompts per concurrent slot (unique `prompt_id` per pass/recheck, calibrated within `+/- 32` of target length, `cached_prefix_tokens` strictly `0` or `68`, `256` visible output tokens per user).
  - Exactly `3` full repeats (`repeat: 1..3`) per level, starting `wall_ms` cleanly at simultaneous barrier release and recording every slot's individual `ttft_ms`, `decode_tps`, `total_ms` (measured from submission including any queueing), `prompt_tokens`, `cached_prefix_tokens`, `completion_tokens`, and `ok`.
  - Score per repeat = unrounded `1000.0 * sum(completion_tokens) / wall_ms`; level score = unrounded median across the 3 repeats. Maintain a running best across all completed doublings, breaking exact ties strictly toward smaller `c` via `(rate, -c)`.
  - On any dip or tie against the running best, run a fresh 3-repeat confirmation recheck (retain initial 3 repeats in `recheck_initial_repeats`, store final 3 repeats in `repeats`, set `rechecked: true`). At `c = 2` and `c = 4`, ALWAYS continue doubling even after a confirmed dip (no arbitrary noise cutoff). At `c >= 8`, a confirmed dip or tie stops doubling (`stop_reason = "decline"`).
  - Only reproducible explicit server capacity rejections (confirmed across two independent attempts) record `{"status": "capacity_exceeded", "reason": "server_capacity", "confirmed": true}` (zero raw exception strings) and stop doubling early. Any malformed token count, cache violation, missing usage field, or network error aborts the sweep.
  - Once doubling stops, refine midpoints between the best doubling and its nearest tested doubling neighbors on each side (including a rejected/declined upper boundary), then recompute `peak_concurrency` across all `status == "ok"` levels by unrounded `(rate, -c)`.
  - Retain all tested qualifying levels including the decline; omit higher unattempted levels after a hard `capacity_exceeded` or `safety_limit` stop. Interrupted sweeps must resume to completion before publishing.
  - Include top-level `max_concurrent_slots` (for transparent queue disclosure) and per-size `stop_reason` (`"decline" | "capacity_exceeded" | "safety_limit"`), `peak_concurrency`, and `peak_confirmed` (`false` on `safety_limit`).
  - Publish only completed sweeps, never partial levels. Keep controlled serial-vs-batch diagnostics separate from scored sweeps.
- **Productive Concurrency & Speed Score v1 Derived Rule** (computed by the website directly from raw sweep artifacts; no extra artifact fields required):
  - Fixed real-world TTFT wait budgets per input size (never relative to solo TTFT, so faster single-user prefill never penalizes multi-user scores):
    - `1024` input tokens: `budget_ms = 2000.0` (`2.0s`)
    - `8192` input tokens: `budget_ms = 5000.0` (`5.0s`)
    - `32768` input tokens: `budget_ms = 15000.0` (`15.0s`)
  - Streaming speed target: `10.0 tok/s` per user.
  - For each completed level `c` (including solo `c = 1`), pool all requests across the 3 final repeats (`3 * c` requests, including queueing in `ttft_ms`). For each request, compute a smooth responsiveness weight `w` in `[0.0, 1.0]` (unrounded):
    - `w_dec = min(1.0, max(0.0, decode_tps / 10.0))`
    - `w_ttft = min(1.0, budget_ms / max(ttft_ms, 1e-6))`
    - `w = w_dec * w_ttft`
  - Let `mean_w` be the arithmetic mean of `w` over the `3 * c` pooled requests:
    - `effective_agents(c) = c * mean_w`
    - `usable_throughput(c) = median_total_tps(c) * mean_w`
  - **Peak usable throughput (`35%` weight)**: highest `usable_throughput(c)` across all completed levels (ties broken to fewer agents); that same level's pooled arithmetic mean `ttft_ms` supplies the **loaded wait (`10%` weight)** input.
  - **Productive agent capacity (`10%` weight)**: independently, let `n = max_c effective_agents(c)` across all completed levels (no hard cap at 16). Score `0.0` for `n <= 1.0`, `20.0 * log2(n)` for `1.0 < n <= 16.0`, and `100.0 - 320.0 / n` for `n > 16.0` (continuous at `n = 16`, where both equal `80.0`).
  - **Frozen Speed Score v1 reference curves (0 to 100, higher is better)**:
    - Single-agent TTFT (`15%`): `100 / (1 + ttft_s)` (half-credit at `1.0s`)
    - Loaded TTFT at peak usable level (`10%`): `100 / (1 + loaded_ttft_s)` (half-credit at `1.0s`)
    - Single-agent decode throughput (`30%`): `100 * solo_tps / (solo_tps + 50)` (half-credit at `50 tok/s`)
    - Peak usable total throughput (`35%`): `100 * usable_tps / (usable_tps + 100)` (half-credit at `100 tok/s`)
    - Productive agent capacity (`10%`): curve above.
  - Preserve all measured raw levels in the artifact (never omit them). Do not compute a score when sweeps are unmeasured; mark safety-limited sweeps as best observed rather than confirmed peak (no confirmed composite or capacity score).

---

## 3. Cloud Reference Protocol (`bench/results/cloud_v1.json`)

Cloud frontier reference models are kept strictly separate from local Spark profiles:
- **Zero paid APIs**: Subscription-CLI access only (`access_path: "subscription-cli"`).
- **Pure weights only**: `tools_enabled: false`, `web_search_enabled: false`.
- **Snapshot & date tracking**: Record UTC `measured_at` (`Z`) inside `eval.json`, `speed.json` / `observations.json`, and `cloud_v1.json` (set to the latest measurement timestamp), plus optional `model_version` if returned by the client. Reject any model whose `model_version` snapshot changes between eval and speed/observation runs.
- **Quality**: Exact same 240-question FIRE Score v1 protocol (`protocol_sha256: 43482404...`), graded via `scripts/eval_broad.py`.
- **Strict comparability (`status: "ready"` vs `status: "tuning"`)**:
  - **`status: "ready"` (plotted on chart)**: Requires pinned `eval.json` plus `bench/results/runs/cloud/<slug>/speed.json` with `output_budget: 256` and `3` predetermined fresh trials per supported size (`1024`, `8192`, `32768`, optionally `short` using the same Rust prompt; never relabel an oversized prompt as `short`). Every trial must record real measured `prompt_id`, `prompt_tokens` (within `+/- 32` of target inclusive of CLI overhead), `completion_tokens == 256` visible output tokens, `reasoning_tokens == 0` explicitly measured, `delivery: "streamed"`, `token_source: "provider"`, `ttft_ms`, `decode_tps = (completion_tokens - 1) * 1000 / (total_ms - ttft_ms)`, and `total_ms` (end-to-end including CLI and network). No scaling natural completions to 256, no cherry-picking reruns, and no guessed TTFT from buffered output.
  - **`status: "tuning"` (off chart, preserved honestly as diagnostics)**: Used for FIRE-only, natural-length, or buffered subscription-CLI models. Requires the usual identity fields, flags, UTC `measured_at`, `eval_sha256`, and pinned `eval.json`. Optionally includes `observations_sha256` pointing to `bench/results/runs/cloud/<slug>/observations.json` with the same identity, flags, UTC date, and `sizes.<size>.fresh[]` containing `prompt_id`, `prompt_tokens`, actual visible `completion_tokens`, `reasoning_tokens` (actual or `null` if unreported), `delivery` (`"streamed"` or `"buffered"`), `token_source` (`"provider"` when measured by CLI usage), and `total_ms`. For `"streamed"` replies only, include `ttft_ms` and `decode_tps = (completion_tokens - 1) * 1000 / (total_ms - ttft_ms)`; omit both for `"buffered"` replies. Retain all attempts. No `speed_sha256` is required for `"tuning"`.

---

## 4. Controlled Diagnostics & Active Tuning Rules

1. **Keep active work in `"tuning"`**: Any engine/model under active kernel or scheduler optimization stays `"tuning"` in `v1.json` (never displayed as ready on `enfuego.dev`).
2. **Never regress intelligence**: Every engine optimization must pass GSM8K, HumanEval, and `5/5` exact AR parity before keeping. Revert anything that lowers accuracy or breaks parity.
3. **Controlled A/B diagnostics only**: Never infer causality from mixed prompt sets (e.g., comparing single-prompt `c=1` against multi-prompt `c=4`). Isolate scheduler or kernel effects using identical fixed prompts, matched cache state, matched input/output lengths, and repeated trials.

---

## 5. Pre-Publish Validation & Privacy Checklist

Before every commit to `bench/results/`:
1. Sanitize `speed.json`: replace any LAN IP with `http://127.0.0.1:18080`, strip any generated text previews.
2. Verify privacy audit: zero private RFC1918 LAN IPs, zero personal hostnames, zero credentials, zero raw prompts.
3. Run `python3 bench/results/validate.py` and confirm exit code `0` (verifies all artifact SHA-256 digests, matching revisions, 18/18 context sweep trials with `completion_tokens == 256`, `index_v1`, and readiness gates).
4. Commit only validated `bench/results/` artifacts, push to `origin main`, and let `enfuego.dev` auto-validate and publish.
