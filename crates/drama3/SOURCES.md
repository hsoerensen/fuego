# Sources of `fuego-drama3`

What this crate was made from, and under which licenses. A technical list, not legal advice.

This crate is part of Fuego (Apache-2.0). It contains no model weights. The weights and the converted codec file are under the Fish Audio Community License, which is separate from the license of this code.

## Code we ported or followed closely

| Source | Revision | License | Used for |
|---|---|---|---|
| [SGLang-Omni](https://github.com/sgl-project/sglang-omni), `sglang_omni/models/fishaudio_drama3/prompt.py` | `4370faad9cc3483e3a13353c82fc62dbb4e16c82` | Apache-2.0 | `src/prompt.rs`: ported to Rust and changed |
| SGLang-Omni, `sglang_omni/models/fishaudio_s3_drama/prompt.py` and `tests/unit_test/fishaudio_s3_drama/test_prompt.py` (pull request 2763) | `5b454de4387335c01f614941a3cabeb8bdc6a488` | Apache-2.0 | `src/prompt.rs`, earlier takes: ported to Rust and changed. The test file only confirmed the layout |
| [torchaudio](https://github.com/pytorch/audio), `src/torchaudio/functional/functional.py`: resampling | 2.11.0 (`34c52a67e8941bbd8e6adaca0eb0b9eabec11d78`) | BSD-2-Clause | `src/codec/audio_in.rs`: the resampling filter, rewritten in Rust |

## Code we read to learn how the model works

Our Rust and CUDA code is written anew; the operations, constants and their order come from these.

| Source | Revision | License | Used for |
|---|---|---|---|
| SGLang-Omni, `fishaudio_drama3/`: audio_decoder, decoder_layers, sglang_model, hf_config, text_config, weights, quantization, sampling, head_sampling, sampling_selection, sampling_kernels (read later, only to compare), reference_sampling, tower_prefill, frame_kernels, decode_state, model_runner, model_inputs, request_builders, speech_request, engine_builder, config | `4370faad9cc3483e3a13353c82fc62dbb4e16c82` | Apache-2.0 | `src/engine.rs`, `src/config.rs`, `src/sampling.rs`, `csrc/drama3_kernels.cu` |
| SGLang-Omni, `fishaudio_drama3/`: vocoder, channels_last_decoder, stateful_decoder, stateful_state, stateful_waveform, codec_transformer, codec_encoder, reference_encode, stages; `fishaudio_s2_pro/stages.py`; `utils/channels_last_conv.py`; `utils/audio.py` | same | Apache-2.0 | `src/codec/`, `csrc/drama3_codec.cu`, `csrc/drama3_encoder.cu` |
| [SGLang](https://github.com/sgl-project/sglang), in `python/sglang/srt/`: `models/qwen3_5.py`, `models/qwen3_next.py`; `configs/qwen3_5.py`, `configs/qwen3_next.py`; `layers/layernorm.py`; `layers/attention/hybrid_linear_attn_backend.py`; `layers/attention/linear/gdn_backend.py`, `layers/attention/linear/kernels/gdn_triton.py`; `layers/moe/topk.py`; `layers/layer_boundary/residual/batch.py` | `168f85b3a1d85935da845cef2dd7fdd777329db1`, version 1.0.0 | Apache-2.0 | `src/config.rs`, `src/engine.rs`, `csrc/drama3_kernels.cu` |
| SGLang, in `python/sglang/kernels/`: `ops/attention/triton_gdn_fused_proj.py`, `ops/moe/fused_moe_triton_kernels.py`, `jit/csrc/gemm/per_token_group_quant.cuh`; `ops/gemm/hopper_bf16_gemv.py` and `jit/csrc/gemm/hopper_bf16_gemv.cuh` (read for speed, not used) | same | Apache-2.0 | same |
| SGLang, files adapted from [vLLM](https://github.com/vllm-project/vllm), in `python/sglang/srt/`: `models/qwen2_moe.py`, `models/qwen3_moe.py`; `layers/rotary_embedding/`; `layers/moe/fused_moe_triton/layer.py`, `layers/moe/moe_runner/triton_utils/fused_moe.py` | same | Apache-2.0, both projects | same |
| SGLang, files adapted from [flash-linear-attention](https://github.com/fla-org/flash-linear-attention), in `python/sglang/kernels/ops/attention/fla/`: `layernorm_gated.py`, `fused_recurrent.py` (in part from vLLM), `chunk.py` | same | Apache-2.0; flash-linear-attention is MIT on its main branch | same |
| SGLang, files adapted from [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d), in `python/sglang/kernels/`: `ops/mamba/causal_conv1d_triton.py` (also from vLLM), `jit/csrc/mamba/causal_conv1d.cuh` (its first lines) | same | Apache-2.0; causal-conv1d is BSD-3-Clause on its main branch | same |
| SGLang, `python/sglang/srt/layers/quantization/unquant.py` | `168f85b3a1d85935da845cef2dd7fdd777329db1`, version 1.0.0 | Apache-2.0 | Which kernel multiplies BF16 weights there; read only to compare. No code taken over |
| [fish-speech](https://github.com/fishaudio/fish-speech), `fish_speech/models/dac/{modded_dac,rvq}.py`, `fish_speech/configs/modded_dac_vq.yaml` | `4bf24d8c3359ad7f5eaacffd5c18671c7b0ba32c` (2025-06-03) | Apache-2.0 at this revision. Versions from 2026-03-10 on are not | Codec structure: `src/codec/`. All codec facts were checked against this revision |
| SGLang-Omni's copy of those files, `fishaudio_s2_pro/fish_speech/models/dac/`, and `modded_dac_vq.yaml` | `4370faad9cc3483e3a13353c82fc62dbb4e16c82` | Repository is Apache-2.0; the files have no license header. When first added (`5084f283cbf13e82b77873698e104781efb36cef`, 2026-03-10), `rvq.py` was identical to fish-speech's at `daa9b4f31c446957b1850c6b4b264b033877ff2e`, which is under the Fish Audio Research License. Whether Fish Audio agreed to Apache-2.0 for the copy is not established | Read while writing the codec. Nothing found only in this copy is used |
| [Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec), `dac/nn/{layers,quantize}.py` | package 1.0.0; compared with `c7cfc5d2647e26471dc394f95846a0830e7bec34` | MIT | Snake activation, codebook lookup |

## Facts read from the model files

`fishaudio/drama-3`, revision `9718202c34c295af2c12a665b715f2669797a2c3`: tensor names, shapes, types, and values in `config.json`, `tokenizer.json` and `codec.pth`. No weights are included.

## Notices

- **Apache-2.0** (SGLang-Omni, SGLang, fish-speech at the revision above): the text is in the `LICENSE` file of this repository. `src/prompt.rs` names what it was ported from. None of the three has a NOTICE file at these revisions.
- **BSD-2-Clause** (torchaudio): `LICENSES/torchaudio.txt`.
- **MIT** (Descript Audio Codec): `LICENSES/descript-audio-codec.txt`. We copied no code from it; the text is here to be safe.
- **flash-linear-attention and causal-conv1d**: named above because some of SGLang's files come from them. We copied no code from either.
- The Rust crates this one depends on are not part of this list.

## Not used as a source

fish-speech from `daa9b4f31c446957b1850c6b4b264b033877ff2e` (2026-03-10) on is under Fish Audio's own licenses, including all of its Drama 3 code. This crate must not contain code that follows it.
