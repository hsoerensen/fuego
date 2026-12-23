//! DeepSeek-V4.1-Flash (DS1214) Blackwell sm_121a inference runner & DSpark drafter.
//!
//! Architecture highlights (matching official `model.py` bit-for-bit):
//! - 40 MoE backbone layers (384 MXFP4 1x32 UE8M0 experts, top-6, sqrtsoftplus router, swiglu_limit=10.0)
//! - 4-lane Hyper-Connections (mHC) with exact 20-iter Sinkhorn-Knopp doubly stochastic mixing
//! - Shared Compressed MLA (head_dim=512, 64 Q heads, 1 KV head, attn_sink, sliding_window=128)
//!   with kv_source layers [2, 8, 14, 20], index_source layers [2, 8, 14, 20, 24, 28, 32, 36],
//!   and Layer-20 two-level candidate block pre-filtering (2048 blocks of 8)
//! - Engram n-gram tables at layers [1, 14] streamed via NVMe pread + hot-row cache
//! - 3-layer DSpark block-diffusion speculative drafter (block_size=5, 128 experts / top-3,
//!   rank-256 Markov head, per-position confidence head)
//! - Power-of-2 Tensor Parallelism (TP=1, 2, 4, 8): tensor-splits every expert's intermediate dim
//!   (576 on TP4, 288 on TP8) for zero All-to-All and tiny 10 KiB Switch 1-Hop Direct AllReduces.

use crate::arch::{DeepSeekV41TextConfig, Ds1214TpLayout};
use crate::engram::{build_engram_layout, EngramHashState, EngramNvmeTable};
use crate::safetensors::SafetensorsStore;
use fuego_kernels::*;
use fuego_rdma::RdmaGroup;
use std::ffi::c_void;

/// Slice a row-major 2D byte matrix `[rows, row_bytes]` along rows `[r0 .. r0 + nr]`.
fn slice_rows(data: &[u8], row_bytes: usize, r0: usize, nr: usize) -> Vec<u8> {
    let start = r0 * row_bytes;
    let end = (r0 + nr) * row_bytes;
    data[start..end].to_vec()
}

/// Slice a row-major 2D byte matrix `[rows, full_row_bytes]` along columns `[c0_bytes .. c0_bytes + nc_bytes]`.
fn slice_cols(data: &[u8], rows: usize, full_row_bytes: usize, c0_bytes: usize, nc_bytes: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * nc_bytes);
    for r in 0..rows {
        let off = r * full_row_bytes + c0_bytes;
        out.extend_from_slice(&data[off..off + nc_bytes]);
    }
    out
}

/// Upload a byte slice to a freshly allocated GPU `DeviceBuf`.
fn upload_bytes(bytes: &[u8]) -> DeviceBuf {
    let buf = DeviceBuf::alloc(bytes.len());
    buf.copy_from_slice(bytes);
    buf
}

fn upload_f32(vals: &[f32]) -> DeviceBuf {
    let raw = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
    upload_bytes(raw)
}

fn upload_i32(vals: &[i32]) -> DeviceBuf {
    let raw = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
    upload_bytes(raw)
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let round_bias = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(round_bias)) >> 16) as u16
}

/// Precompute YaRN / base RoPE `cos` and `sin` tables `[max_seq, rope_dim / 2]` matching `model.py:precompute_freqs_cis`.
pub fn build_ds_rope_tables(
    rope_dim: usize,
    max_seq: usize,
    original_seq_len: usize,
    base: f64,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> (Vec<f32>, Vec<f32>) {
    let half = rope_dim / 2;
    let mut freqs = vec![0.0f64; half];
    for i in 0..half {
        freqs[i] = 1.0 / base.powf((2 * i) as f64 / rope_dim as f64);
    }
    if original_seq_len > 0 {
        let corrected_dim = |rotations: f64| -> f64 {
            (rope_dim as f64) * ((original_seq_len as f64) / (rotations * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corrected_dim(beta_fast).floor().max(0.0);
        let high = corrected_dim(beta_slow).ceil().min((rope_dim - 1) as f64);
        let denom = (high - low).max(1e-3);
        for i in 0..half {
            let ramp = (((i as f64) - low) / denom).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            freqs[i] = (freqs[i] / factor) * (1.0 - smooth) + freqs[i] * smooth;
        }
    }
    let mut cos_tab = vec![0.0f32; max_seq * half];
    let mut sin_tab = vec![0.0f32; max_seq * half];
    for pos in 0..max_seq {
        for i in 0..half {
            let ang = (pos as f64) * freqs[i];
            cos_tab[pos * half + i] = ang.cos() as f32;
            sin_tab[pos * half + i] = ang.sin() as f32;
        }
    }
    (cos_tab, sin_tab)
}

/// 32x32 UE8M0 block-scaled FP8 weight on GPU.
pub struct DsFp8Weight {
    pub w: DeviceBuf, // [m, k] F8_E4M3
    pub s: DeviceBuf, // [ceil(m/32), k/32] F8_E8M0
    pub m: usize,
    pub k: usize,
}

impl DsFp8Weight {
    fn load_full(store: &SafetensorsStore, prefix: &str) -> Result<Self, String> {
        let wname = format!("{}.weight", prefix);
        let sname = format!("{}.scale", prefix);
        let meta = store.meta(&wname)?;
        let (m, k) = (meta.shape[0], meta.shape[1]);
        let wb = store.read_bytes(&wname)?;
        let sb = store.read_bytes(&sname)?;
        Ok(Self {
            w: upload_bytes(&wb),
            s: upload_bytes(&sb),
            m,
            k,
        })
    }

    fn load_row_shard(store: &SafetensorsStore, prefix: &str, r0: usize, nr: usize) -> Result<Self, String> {
        assert_eq!(r0 % 32, 0);
        assert_eq!(nr % 32, 0);
        let wname = format!("{}.weight", prefix);
        let sname = format!("{}.scale", prefix);
        let meta = store.meta(&wname)?;
        let k = meta.shape[1];
        let wb = store.read_bytes(&wname)?;
        let sb = store.read_bytes(&sname)?;
        let ws = slice_rows(&wb, k, r0, nr);
        let ss = slice_rows(&sb, k / 32, r0 / 32, nr / 32);
        Ok(Self {
            w: upload_bytes(&ws),
            s: upload_bytes(&ss),
            m: nr,
            k,
        })
    }

    fn load_col_shard(store: &SafetensorsStore, prefix: &str, c0: usize, nc: usize) -> Result<Self, String> {
        assert_eq!(c0 % 32, 0);
        assert_eq!(nc % 32, 0);
        let wname = format!("{}.weight", prefix);
        let sname = format!("{}.scale", prefix);
        let meta = store.meta(&wname)?;
        let (m, k) = (meta.shape[0], meta.shape[1]);
        let wb = store.read_bytes(&wname)?;
        let sb = store.read_bytes(&sname)?;
        let ws = slice_cols(&wb, m, k, c0, nc);
        let ss = slice_cols(&sb, m / 32, k / 32, c0 / 32, nc / 32);
        Ok(Self {
            w: upload_bytes(&ws),
            s: upload_bytes(&ss),
            m,
            k: nc,
        })
    }
}

pub struct DsCompressorWeights {
    pub ratio: usize,
    pub wkv: DeviceBuf,           // [512, 5120] BF16
    pub wgate: Option<DeviceBuf>, // [512, 5120] BF16 (when ratio > 1)
    pub norm: DeviceBuf,          // [512] BF16
}

pub struct DsIndexerWeights {
    pub owns_k: bool,
    pub n_local_heads: usize,
    pub wq_b: DsFp8Weight,         // [n_local_heads * 128, 1280]
    pub weights_proj: DeviceBuf,   // [n_local_heads, 5120] BF16
    pub wk: Option<DeviceBuf>,     // [128, 512] BF16
    pub k_norm: Option<DeviceBuf>, // [128] BF16
}

pub struct DsEngramLayerGpu {
    pub engram_idx: usize,
    pub wkv: DsFp8Weight,  // [25600, 6144]
    pub qk_w: DeviceBuf,   // [4, 5120] BF16 (pre-multiplied q_weight * k_weight)
    pub table: Option<EngramNvmeTable>,
}

/// All GPU weights for one DS1214 Transformer / DSpark layer (sharded for `layout`).
pub struct DsLayerWeights {
    pub layer_id: usize,
    pub compress_ratio: usize,
    pub is_kv_source: bool,
    pub is_index_source: bool,
    pub n_routed_experts: usize,
    pub top_k: usize,

    // Norms & mHC
    pub attn_norm: DeviceBuf,     // [5120] BF16
    pub ffn_norm: DeviceBuf,      // [5120] BF16
    pub hc_attn_fn: DeviceBuf,    // [24, 20480] F32
    pub hc_attn_base: DeviceBuf,  // [24] F32
    pub hc_attn_scale: DeviceBuf, // [3] F32
    pub hc_ffn_fn: DeviceBuf,     // [24, 20480] F32
    pub hc_ffn_base: DeviceBuf,   // [24] F32
    pub hc_ffn_scale: DeviceBuf,  // [3] F32

    // Attention
    pub attn_sink: DeviceBuf, // [n_q_local] F32
    pub wq_a: DsFp8Weight,    // [1280, 5120]
    pub q_norm: DeviceBuf,    // [1280] BF16
    pub wq_b: DsFp8Weight,    // [n_q_local * 512, 1280]
    pub wkv: DsFp8Weight,     // [512, 5120]
    pub kv_norm: DeviceBuf,   // [512] BF16
    pub wo_a: DsFp8Weight,    // [n_o_groups_local * 1024, 4096]
    pub wo_b: DsFp8Weight,    // [5120, n_o_groups_local * 1024]

    pub compressor: Option<DsCompressorWeights>,
    pub indexer: Option<DsIndexerWeights>,
    pub engram: Option<DsEngramLayerGpu>,

    // MoE Router + Contiguous Packed MXFP4 Routed Experts + FP8 Shared Expert
    pub gate_w: DeviceBuf,    // [E, 5120] BF16
    pub gate_bias: DeviceBuf, // [E] F32
    pub w1_all: DeviceBuf,    // [E, inter_local, 2560] u8 (MXFP4)
    pub s1_all: DeviceBuf,    // [E, inter_local, 160] u8 (UE8M0)
    pub w3_all: DeviceBuf,    // [E, inter_local, 2560] u8 (MXFP4)
    pub s3_all: DeviceBuf,    // [E, inter_local, 160] u8 (UE8M0)
    pub w2_all: DeviceBuf,    // [E, 5120, inter_local/2] u8 (MXFP4)
    pub s2_all: DeviceBuf,    // [E, 5120, inter_local/32] u8 (UE8M0)
    pub sh_w1: DsFp8Weight,   // [inter_local, 5120]
    pub sh_w3: DsFp8Weight,   // [inter_local, 5120]
    pub sh_w2: DsFp8Weight,   // [5120, inter_local]
}

impl DsLayerWeights {
    pub fn load(
        store: &SafetensorsStore,
        cfg: &DeepSeekV41TextConfig,
        layout: &Ds1214TpLayout,
        prefix: &str, // e.g. "layers.0" or "mtp.0"
        layer_id: usize,
        load_engram_nvme: bool,
    ) -> Result<Self, String> {
        let is_backbone = layer_id < cfg.num_hidden_layers;
        let compress_ratio = cfg.compress_ratios.get(layer_id).copied().unwrap_or(0);
        let is_kv_source = is_backbone && cfg.kv_source_layer_ids.contains(&layer_id);
        let is_index_source = is_backbone && cfg.index_source_layer_ids.contains(&layer_id);
        let (n_routed_experts, top_k) = if is_backbone {
            (cfg.n_routed_experts, cfg.num_experts_per_tok)
        } else {
            (cfg.dspark_n_routed_experts, cfg.dspark_num_experts_per_tok)
        };

        let attn_norm = upload_bytes(&store.read_bytes(&format!("{}.attn_norm.weight", prefix))?);
        let ffn_norm = upload_bytes(&store.read_bytes(&format!("{}.ffn_norm.weight", prefix))?);
        let hc_attn_fn = upload_bytes(&store.read_bytes(&format!("{}.hc_attn_fn", prefix))?);
        let hc_attn_base = upload_bytes(&store.read_bytes(&format!("{}.hc_attn_base", prefix))?);
        let hc_attn_scale = upload_bytes(&store.read_bytes(&format!("{}.hc_attn_scale", prefix))?);
        let hc_ffn_fn = upload_bytes(&store.read_bytes(&format!("{}.hc_ffn_fn", prefix))?);
        let hc_ffn_base = upload_bytes(&store.read_bytes(&format!("{}.hc_ffn_base", prefix))?);
        let hc_ffn_scale = upload_bytes(&store.read_bytes(&format!("{}.hc_ffn_scale", prefix))?);

        let pre_sharded = store.has(&format!("{}.ffn.experts_packed.w1.weight", prefix));
        let sink_all = store.read_bytes(&format!("{}.attn.attn_sink", prefix))?;
        let attn_sink = if pre_sharded {
            upload_bytes(&sink_all)
        } else {
            upload_bytes(&sink_all[layout.q_head_start * 4..(layout.q_head_start + layout.n_q_local) * 4])
        };

        let wq_a = DsFp8Weight::load_full(store, &format!("{}.attn.wq_a", prefix))?;
        let q_norm = upload_bytes(&store.read_bytes(&format!("{}.attn.q_norm.weight", prefix))?);
        let wq_b = if pre_sharded {
            DsFp8Weight::load_full(store, &format!("{}.attn.wq_b", prefix))?
        } else {
            DsFp8Weight::load_row_shard(
                store,
                &format!("{}.attn.wq_b", prefix),
                layout.q_head_start * cfg.head_dim,
                layout.n_q_local * cfg.head_dim,
            )?
        };
        let wkv = DsFp8Weight::load_full(store, &format!("{}.attn.wkv", prefix))?;
        let kv_norm = upload_bytes(&store.read_bytes(&format!("{}.attn.kv_norm.weight", prefix))?);
        let wo_a = if pre_sharded {
            DsFp8Weight::load_full(store, &format!("{}.attn.wo_a", prefix))?
        } else {
            DsFp8Weight::load_row_shard(
                store,
                &format!("{}.attn.wo_a", prefix),
                layout.o_group_start * cfg.o_lora_rank,
                layout.n_o_groups_local * cfg.o_lora_rank,
            )?
        };
        let wo_b = if pre_sharded {
            DsFp8Weight::load_full(store, &format!("{}.attn.wo_b", prefix))?
        } else {
            DsFp8Weight::load_col_shard(
                store,
                &format!("{}.attn.wo_b", prefix),
                layout.o_group_start * cfg.o_lora_rank,
                layout.n_o_groups_local * cfg.o_lora_rank,
            )?
        };

        let compressor = if is_kv_source {
            let cwkv = upload_bytes(&store.read_bytes(&format!("{}.attn.compressor.wkv.weight", prefix))?);
            let cwgate = if compress_ratio > 1 {
                Some(upload_bytes(
                    &store.read_bytes(&format!("{}.attn.compressor.wgate.weight", prefix))?,
                ))
            } else {
                None
            };
            let cnorm = upload_bytes(&store.read_bytes(&format!("{}.attn.compressor.norm.weight", prefix))?);
            Some(DsCompressorWeights {
                ratio: compress_ratio,
                wkv: cwkv,
                wgate: cwgate,
                norm: cnorm,
            })
        } else {
            None
        };

        let indexer = if is_index_source {
            let n_idx_local = cfg.index_n_heads / layout.tp_size;
            let idx_head_start = layout.tp_rank * n_idx_local;
            let iwq_b = if pre_sharded {
                DsFp8Weight::load_full(store, &format!("{}.attn.indexer.wq_b", prefix))?
            } else {
                DsFp8Weight::load_row_shard(
                    store,
                    &format!("{}.attn.indexer.wq_b", prefix),
                    idx_head_start * cfg.index_head_dim,
                    n_idx_local * cfg.index_head_dim,
                )?
            };
            let wp_all = store.read_bytes(&format!("{}.attn.indexer.weights_proj.weight", prefix))?;
            let wp_shard = if pre_sharded {
                wp_all
            } else {
                slice_rows(&wp_all, cfg.hidden_size * 2, idx_head_start, n_idx_local)
            };
            let (wk, k_norm) = if is_kv_source {
                (
                    Some(upload_bytes(&store.read_bytes(&format!("{}.attn.indexer.wk.weight", prefix))?)),
                    Some(upload_bytes(
                        &store.read_bytes(&format!("{}.attn.indexer.k_norm.weight", prefix))?,
                    )),
                )
            } else {
                (None, None)
            };
            Some(DsIndexerWeights {
                owns_k: is_kv_source,
                n_local_heads: n_idx_local,
                wq_b: iwq_b,
                weights_proj: upload_bytes(&wp_shard),
                wk,
                k_norm,
            })
        } else {
            None
        };

        let engram = if is_backbone && cfg.engram_layer_ids.contains(&layer_id) {
            let engram_idx = cfg.engram_layer_ids.iter().position(|&id| id == layer_id).unwrap();
            let wkv_name = format!("{}.engram.wkv.weight", prefix);
            if store.has(&wkv_name) {
                let ewkv = DsFp8Weight::load_full(store, &format!("{}.engram.wkv", prefix))?;
                let qw_bytes = store.read_bytes(&format!("{}.engram.q_weight", prefix))?;
                let kw_bytes = store.read_bytes(&format!("{}.engram.k_weight", prefix))?;
                let mut qk_bytes = vec![0u8; qw_bytes.len()];
                for i in 0..(qw_bytes.len() / 2) {
                    let q = bf16_to_f32(u16::from_le_bytes([qw_bytes[2 * i], qw_bytes[2 * i + 1]]));
                    let k = bf16_to_f32(u16::from_le_bytes([kw_bytes[2 * i], kw_bytes[2 * i + 1]]));
                    let prod = f32_to_bf16(q * k).to_le_bytes();
                    qk_bytes[2 * i] = prod[0];
                    qk_bytes[2 * i + 1] = prod[1];
                }
                let table = if load_engram_nvme {
                    let emb_w = format!("{}.engram.embed.weight", prefix);
                    let emb_s = format!("{}.engram.embed.scale", prefix);
                    Some(EngramNvmeTable::open(store, &emb_w, &emb_s, cfg.engram_head_dim, 65536)?)
                } else {
                    None
                };
                Some(DsEngramLayerGpu {
                    engram_idx,
                    wkv: ewkv,
                    qk_w: upload_bytes(&qk_bytes),
                    table,
                })
            } else {
                None
            }
        } else {
            None
        };

        // MoE router + experts packed contiguously (fast path for pre-sharded TP packs!)
        let gate_w = upload_bytes(&store.read_bytes(&format!("{}.ffn.gate.weight", prefix))?);
        let gate_bias = upload_bytes(&store.read_bytes(&format!("{}.ffn.gate.bias", prefix))?);

        let (w1_all, s1_all, w3_all, s3_all, w2_all, s2_all, sh_w1, sh_w3, sh_w2) = if pre_sharded {
            let pp = format!("{}.ffn.experts_packed", prefix);
            (
                upload_bytes(&store.read_bytes(&format!("{}.w1.weight", pp))?),
                upload_bytes(&store.read_bytes(&format!("{}.w1.scale", pp))?),
                upload_bytes(&store.read_bytes(&format!("{}.w3.weight", pp))?),
                upload_bytes(&store.read_bytes(&format!("{}.w3.scale", pp))?),
                upload_bytes(&store.read_bytes(&format!("{}.w2.weight", pp))?),
                upload_bytes(&store.read_bytes(&format!("{}.w2.scale", pp))?),
                DsFp8Weight::load_full(store, &format!("{}.ffn.shared_experts.w1", prefix))?,
                DsFp8Weight::load_full(store, &format!("{}.ffn.shared_experts.w3", prefix))?,
                DsFp8Weight::load_full(store, &format!("{}.ffn.shared_experts.w2", prefix))?,
            )
        } else {
            let h = cfg.hidden_size;
            let il = layout.inter_local;
            let i0 = layout.inter_start;
            let mut w1_host = vec![0u8; n_routed_experts * il * (h / 2)];
            let mut s1_host = vec![0u8; n_routed_experts * il * (h / 32)];
            let mut w3_host = vec![0u8; n_routed_experts * il * (h / 2)];
            let mut s3_host = vec![0u8; n_routed_experts * il * (h / 32)];
            let mut w2_host = Vec::with_capacity(n_routed_experts * h * (il / 2));
            let mut s2_host = Vec::with_capacity(n_routed_experts * h * (il / 32));

            let full_inter = cfg.moe_intermediate_size;
            for e in 0..n_routed_experts {
                let ep = format!("{}.ffn.experts.{}", prefix, e);
                let w1_stride = il * (h / 2);
                let s1_stride = il * (h / 32);
                store.read_rows_into(
                    &format!("{}.w1.weight", ep),
                    h / 2,
                    i0,
                    il,
                    &mut w1_host[e * w1_stride..(e + 1) * w1_stride],
                )?;
                store.read_rows_into(
                    &format!("{}.w1.scale", ep),
                    h / 32,
                    i0,
                    il,
                    &mut s1_host[e * s1_stride..(e + 1) * s1_stride],
                )?;
                store.read_rows_into(
                    &format!("{}.w3.weight", ep),
                    h / 2,
                    i0,
                    il,
                    &mut w3_host[e * w1_stride..(e + 1) * w1_stride],
                )?;
                store.read_rows_into(
                    &format!("{}.w3.scale", ep),
                    h / 32,
                    i0,
                    il,
                    &mut s3_host[e * s1_stride..(e + 1) * s1_stride],
                )?;

                let b_w2 = store.read_bytes(&format!("{}.w2.weight", ep))?;
                let b_s2 = store.read_bytes(&format!("{}.w2.scale", ep))?;
                if layout.tp_size == 1 {
                    w2_host.extend_from_slice(&b_w2);
                    s2_host.extend_from_slice(&b_s2);
                } else {
                    w2_host.extend_from_slice(&slice_cols(&b_w2, h, full_inter / 2, i0 / 2, il / 2));
                    s2_host.extend_from_slice(&slice_cols(&b_s2, h, full_inter / 32, i0 / 32, il / 32));
                }
            }

            (
                upload_bytes(&w1_host),
                upload_bytes(&s1_host),
                upload_bytes(&w3_host),
                upload_bytes(&s3_host),
                upload_bytes(&w2_host),
                upload_bytes(&s2_host),
                DsFp8Weight::load_row_shard(store, &format!("{}.ffn.shared_experts.w1", prefix), i0, il)?,
                DsFp8Weight::load_row_shard(store, &format!("{}.ffn.shared_experts.w3", prefix), i0, il)?,
                DsFp8Weight::load_col_shard(store, &format!("{}.ffn.shared_experts.w2", prefix), i0, il)?,
            )
        };

        Ok(Self {
            layer_id,
            compress_ratio,
            is_kv_source,
            is_index_source,
            n_routed_experts,
            top_k,
            attn_norm,
            ffn_norm,
            hc_attn_fn,
            hc_attn_base,
            hc_attn_scale,
            hc_ffn_fn,
            hc_ffn_base,
            hc_ffn_scale,
            attn_sink,
            wq_a,
            q_norm,
            wq_b,
            wkv,
            kv_norm,
            wo_a,
            wo_b,
            compressor,
            indexer,
            engram,
            gate_w,
            gate_bias,
            w1_all,
            s1_all,
            w3_all,
            s3_all,
            w2_all,
            s2_all,
            sh_w1,
            sh_w3,
            sh_w2,
        })
    }
}

/// Per-layer KV cache (sliding window ring + optional shared compressed KV & indexer K).
pub struct DsLayerKvState {
    pub window_kv: DeviceBuf,             // [window_size, 512] BF16 (FP8-quantized in-place)
    pub compress_kv: Option<DeviceBuf>,   // [max_seq / ratio, 512] BF16 (NVFP4-quantized in-place)
    pub index_k: Option<DeviceBuf>,       // [max_seq / ratio, 128] BF16 (MXFP4-quantized in-place)
    pub comp_kv_state: Option<DeviceBuf>, // [2, 512] F32 (partial ratio-2 state)
    pub comp_sc_state: Option<DeviceBuf>, // [2, 512] F32
    pub last_comp_kv: Option<DeviceBuf>,  // [max_t, 512] F32 (saved from last verify for exact rollback!)
    pub last_comp_sc: Option<DeviceBuf>,  // [max_t, 512] F32
}

/// Shared runtime state passed down between layers within a single forward pass.
pub struct DsSharedAttnState {
    pub compress_kv_ptr: *const c_void,
    pub index_k_ptr: *const c_void,
    pub last_topk_idxs: Vec<i32>, // [T * topk]
    pub last_topk_len: usize,
    pub l20_candidates: Vec<bool>, // [T * cmp_len]
    pub l20_cmp_len: usize,
}

/// Reusable GPU scratch buffers for a DS1214 forward pass (up to `max_t` tokens per call).
pub struct DsScratch {
    pub max_t: usize,
    pub h_stream: DeviceBuf,       // [max_t, 4, 5120] BF16
    pub h_stream_alt: DeviceBuf,   // [max_t, 4, 5120] BF16
    pub x_norm: DeviceBuf,         // [max_t, 5120] BF16
    pub sub_out: DeviceBuf,        // [max_t, 5120] BF16
    pub shared_out: DeviceBuf,     // [max_t, 5120] BF16
    pub pre_mix: DeviceBuf,        // [max_t, 4] F32
    pub pre_mix_next: DeviceBuf,   // [max_t, 4] F32
    pub post_mix: DeviceBuf,       // [max_t, 4] F32
    pub comb_mix: DeviceBuf,       // [max_t, 16] F32
    pub qr: DeviceBuf,             // [max_t, 1280] BF16
    pub q: DeviceBuf,              // [max_t, n_q_local, 512] BF16
    pub kv_cur: DeviceBuf,         // [max_t, 512] BF16
    pub kv_concat: DeviceBuf,      // [(max_seq + max_t), 512] BF16
    pub attn_out: DeviceBuf,       // [max_t, n_q_local, 512] BF16
    pub wo_a_out: DeviceBuf,       // [max_t, n_o_groups_local * 1024] BF16
    pub topk_idxs_dev: DeviceBuf,  // [max_t, window + index_topk] i32
    pub pos_ids_dev: DeviceBuf,    // [max_t] i32
    pub gate_scores: DeviceBuf,    // [max_t, 384] F32
    pub moe_ids: DeviceBuf,        // [max_t, 6] i32
    pub moe_weights: DeviceBuf,    // [max_t, 6] F32
    pub moe_mid: DeviceBuf,        // [max_t, 6, inter_local] BF16
    pub sh_gate: DeviceBuf,        // [max_t, inter_local] BF16
    pub sh_up: DeviceBuf,          // [max_t, inter_local] BF16
    pub comp_kv_f32: DeviceBuf,    // [max_t, 512] F32
    pub comp_sc_f32: DeviceBuf,    // [max_t, 512] F32
    pub comp_latent: DeviceBuf,    // [max_t, 512] BF16
    pub idx_q: DeviceBuf,          // [max_t, n_idx_local, 128] BF16
    pub idx_k_tmp: DeviceBuf,      // [max_t, 128] BF16
    pub idx_w: DeviceBuf,          // [max_t, n_idx_local] F32
    pub idx_scores: DeviceBuf,     // [max_t, max_seq] F32
    pub logits_local: DeviceBuf,   // [vocab_local] F32
    pub argmax_id: DeviceBuf,      // [1] i32
    pub argmax_val: DeviceBuf,     // [1] F32
    pub engram_w_tmp: DeviceBuf,   // [max_t * 24, 256] u8
    pub engram_s_tmp: DeviceBuf,   // [max_t * 24, 8] u8
    pub engram_emb: DeviceBuf,     // [max_t, 6144] BF16
    pub engram_kv: DeviceBuf,      // [max_t, 25600] BF16
    pub main_hiddens: DeviceBuf,   // [max_t, 3 * 5120] BF16 (captured at DSpark target layers [37,38,39])
    pub main_h_tmp: DeviceBuf,     // [max_t, 5120] BF16
    pub rdma_scratch: Vec<u16>,    // reusable host buffer for zero-alloc RDMA AllReduce
}

impl DsScratch {
    pub fn new(cfg: &DeepSeekV41TextConfig, layout: &Ds1214TpLayout, max_t: usize, max_seq: usize) -> Self {
        let h = cfg.hidden_size;
        let n_idx_local = cfg.index_n_heads / layout.tp_size;
        Self {
            max_t,
            h_stream: DeviceBuf::alloc_zeroed(max_t * cfg.hc_mult * h * 2),
            h_stream_alt: DeviceBuf::alloc_zeroed(max_t * cfg.hc_mult * h * 2),
            x_norm: DeviceBuf::alloc_zeroed(max_t * h * 2),
            sub_out: DeviceBuf::alloc_zeroed(max_t * h * 2),
            shared_out: DeviceBuf::alloc_zeroed(max_t * h * 2),
            pre_mix: DeviceBuf::alloc_zeroed(max_t * cfg.hc_mult * 4),
            pre_mix_next: DeviceBuf::alloc_zeroed(max_t * cfg.hc_mult * 4),
            post_mix: DeviceBuf::alloc_zeroed(max_t * cfg.hc_mult * 4),
            comb_mix: DeviceBuf::alloc_zeroed(max_t * cfg.hc_mult * cfg.hc_mult * 4),
            qr: DeviceBuf::alloc_zeroed(max_t * cfg.q_lora_rank * 2),
            q: DeviceBuf::alloc_zeroed(max_t * layout.n_q_local * cfg.head_dim * 2),
            kv_cur: DeviceBuf::alloc_zeroed(max_t * cfg.head_dim * 2),
            kv_concat: DeviceBuf::alloc_zeroed((max_seq + max_t + cfg.sliding_window) * cfg.head_dim * 2),
            attn_out: DeviceBuf::alloc_zeroed(max_t * layout.n_q_local * cfg.head_dim * 2),
            wo_a_out: DeviceBuf::alloc_zeroed(max_t * layout.n_o_groups_local * cfg.o_lora_rank * 2),
            topk_idxs_dev: DeviceBuf::alloc_zeroed(max_t * (cfg.sliding_window + cfg.index_topk) * 4),
            pos_ids_dev: DeviceBuf::alloc_zeroed(max_t * 4),
            gate_scores: DeviceBuf::alloc_zeroed(max_t * cfg.n_routed_experts * 4),
            moe_ids: DeviceBuf::alloc_zeroed(max_t * cfg.num_experts_per_tok * 4),
            moe_weights: DeviceBuf::alloc_zeroed(max_t * cfg.num_experts_per_tok * 4),
            moe_mid: DeviceBuf::alloc_zeroed(max_t * cfg.num_experts_per_tok * layout.inter_local * 2),
            sh_gate: DeviceBuf::alloc_zeroed(max_t * layout.inter_local * 2),
            sh_up: DeviceBuf::alloc_zeroed(max_t * layout.inter_local * 2),
            comp_kv_f32: DeviceBuf::alloc_zeroed(max_t * cfg.head_dim * 4),
            comp_sc_f32: DeviceBuf::alloc_zeroed(max_t * cfg.head_dim * 4),
            comp_latent: DeviceBuf::alloc_zeroed(max_t * cfg.head_dim * 2),
            idx_q: DeviceBuf::alloc_zeroed(max_t * n_idx_local * cfg.index_head_dim * 2),
            idx_k_tmp: DeviceBuf::alloc_zeroed(max_t * cfg.index_head_dim * 2),
            idx_w: DeviceBuf::alloc_zeroed(max_t * n_idx_local * 4),
            idx_scores: DeviceBuf::alloc_zeroed(max_t * max_seq.max(256) * 4),
            logits_local: DeviceBuf::alloc_zeroed(8 * layout.vocab_local * 4),
            argmax_id: DeviceBuf::alloc_zeroed(4),
            argmax_val: DeviceBuf::alloc_zeroed(4),
            engram_w_tmp: DeviceBuf::alloc_zeroed(max_t * 24 * cfg.engram_head_dim),
            engram_s_tmp: DeviceBuf::alloc_zeroed(max_t * 24 * (cfg.engram_head_dim / 32)),
            engram_emb: DeviceBuf::alloc_zeroed(max_t * 24 * cfg.engram_head_dim * 2),
            engram_kv: DeviceBuf::alloc_zeroed(max_t * (cfg.hc_mult + 1) * h * 2),
            main_hiddens: DeviceBuf::alloc_zeroed(max_t * cfg.dspark_target_layer_ids.len().max(3) * h * 2),
            main_h_tmp: DeviceBuf::alloc_zeroed(max_t * h * 2),
            rdma_scratch: vec![0u16; max_t * h],
        }
    }
}

/// Complete DeepSeek-V4.1-Flash (DS1214) runner (supports partial-layer parity mode OR full 40L+DSpark TP1..TP8!).
pub struct DeepSeekV41Runner {
    pub cfg: DeepSeekV41TextConfig,
    pub layout: Ds1214TpLayout,
    pub max_seq: usize,
    pub stream: CudaStream,
    pub embed_w: Option<DeviceBuf>, // [vocab_size, 5120] BF16
    pub final_norm: Option<DeviceBuf>,
    pub head_w: Option<DeviceBuf>, // [vocab_local, 5120] BF16
    pub layers: Vec<DsLayerWeights>,
    pub kv_states: Vec<DsLayerKvState>,
    pub cos_win: DeviceBuf,
    pub sin_win: DeviceBuf,
    pub cos_cmp: DeviceBuf,
    pub sin_cmp: DeviceBuf,
    pub scratch: DsScratch,
    pub engram_hash: Option<EngramHashState>,
    pub rdma: Option<RdmaGroup>,
}

impl DeepSeekV41Runner {
    /// Load a specific list of layers (e.g. `[0]` or `[0, 2]` for single-layer parity on 1 Spark,
    /// or `(0..40).collect()` for the full backbone on 4/8 Sparks).
    pub fn load_layers(
        model_dir: &str,
        layer_ids: &[usize],
        tp_rank: usize,
        tp_size: usize,
        max_seq: usize,
        max_t: usize,
        load_embed_and_head: bool,
        load_engram_nvme: bool,
        rdma: Option<RdmaGroup>,
    ) -> Result<Self, String> {
        let cfg = DeepSeekV41TextConfig::load(model_dir)?;
        let layout = Ds1214TpLayout::new(&cfg, tp_rank, tp_size);
        let store = SafetensorsStore::open(model_dir)?;

        let mut stream: CudaStream = std::ptr::null_mut();
        assert_eq!(unsafe { spark_cuda_stream_create(&mut stream) }, 0);

        let embed_w = if load_embed_and_head && store.has("embed.weight") {
            Some(upload_bytes(&store.read_bytes("embed.weight")?))
        } else {
            None
        };
        let final_norm = if load_embed_and_head && store.has("norm.weight") {
            Some(upload_bytes(&store.read_bytes("norm.weight")?))
        } else {
            None
        };
        let head_w = if load_embed_and_head && store.has("head.weight") {
            let hb = store.read_bytes("head.weight")?;
            let meta = store.meta("head.weight")?;
            if meta.shape[0] == layout.vocab_local {
                Some(upload_bytes(&hb))
            } else {
                let hs = slice_rows(&hb, cfg.hidden_size * 2, layout.vocab_start, layout.vocab_local);
                Some(upload_bytes(&hs))
            }
        } else {
            None
        };

        let mut layers = Vec::with_capacity(layer_ids.len());
        let mut kv_states = Vec::with_capacity(layer_ids.len());
        for &lid in layer_ids {
            let lw = DsLayerWeights::load(
                &store,
                &cfg,
                &layout,
                &format!("layers.{}", lid),
                lid,
                load_engram_nvme,
            )?;
            let ratio = lw.compress_ratio;
            let kv_state = DsLayerKvState {
                window_kv: DeviceBuf::alloc_zeroed(cfg.sliding_window * cfg.head_dim * 2),
                compress_kv: if lw.is_kv_source {
                    Some(DeviceBuf::alloc_zeroed((max_seq / ratio.max(1) + 4) * cfg.head_dim * 2))
                } else {
                    None
                },
                index_k: if lw.is_kv_source {
                    Some(DeviceBuf::alloc_zeroed((max_seq / ratio.max(1) + 4) * cfg.index_head_dim * 2))
                } else {
                    None
                },
                comp_kv_state: if lw.is_kv_source && ratio > 1 {
                    Some(DeviceBuf::alloc_zeroed(ratio * cfg.head_dim * 4))
                } else {
                    None
                },
                comp_sc_state: if lw.is_kv_source && ratio > 1 {
                    Some(DeviceBuf::alloc_zeroed(ratio * cfg.head_dim * 4))
                } else {
                    None
                },
                last_comp_kv: if lw.is_kv_source && ratio > 1 {
                    Some(DeviceBuf::alloc_zeroed(max_t * cfg.head_dim * 4))
                } else {
                    None
                },
                last_comp_sc: if lw.is_kv_source && ratio > 1 {
                    Some(DeviceBuf::alloc_zeroed(max_t * cfg.head_dim * 4))
                } else {
                    None
                },
            };
            layers.push(lw);
            kv_states.push(kv_state);
        }

        let (cw, sw) = build_ds_rope_tables(cfg.qk_rope_head_dim, max_seq, 0, cfg.rope_theta, 1.0, 32.0, 1.0);
        let (cc, sc) = build_ds_rope_tables(
            cfg.qk_rope_head_dim,
            max_seq,
            cfg.rope_scaling.original_max_position_embeddings,
            cfg.compress_rope_theta,
            cfg.rope_scaling.factor,
            cfg.rope_scaling.beta_fast,
            cfg.rope_scaling.beta_slow,
        );
        let scratch = DsScratch::new(&cfg, &layout, max_t, max_seq);

        // Optional engram token map sidecar
        let engram_hash = {
            let map_path = std::path::Path::new(model_dir).join("engram_token_map.json");
            if map_path.exists() {
                let txt = std::fs::read_to_string(&map_path).map_err(|e| e.to_string())?;
                let parsed: crate::engram::EngramTokenMapFile =
                    serde_json::from_str(&txt).map_err(|e| e.to_string())?;
                Some(EngramHashState::new(
                    build_engram_layout(&cfg),
                    parsed.token_map,
                    parsed.pad_id,
                ))
            } else {
                None
            }
        };

        Ok(Self {
            cfg,
            layout,
            max_seq,
            stream,
            embed_w,
            final_norm,
            head_w,
            layers,
            kv_states,
            cos_win: upload_f32(&cw),
            sin_win: upload_f32(&sw),
            cos_cmp: upload_f32(&cc),
            sin_cmp: upload_f32(&sc),
            scratch,
            engram_hash,
            rdma,
        })
    }

    fn allreduce_bf16_inplace(&mut self, buf_ptr: *mut c_void, n_elems: usize) {
        if self.layout.tp_size <= 1 {
            return;
        }
        let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
        unsafe { spark_cuda_stream_sync(self.stream) };
        if self.scratch.rdma_scratch.len() < n_elems {
            self.scratch.rdma_scratch.resize(n_elems, 0);
        }
        let host = &mut self.scratch.rdma_scratch[..n_elems];
        unsafe {
            spark_cuda_memcpy_d2h(host.as_mut_ptr() as *mut c_void, buf_ptr, n_elems * 2);
        }
        rdma.allreduce_bf16(host, 0);
        unsafe {
            spark_cuda_memcpy_h2d(buf_ptr, host.as_ptr() as *const c_void, n_elems * 2);
        }
    }

    /// Execute one DS1214 Transformer block (`self.layers[idx]`) on `self.scratch.h_stream`
    /// (`[T, 4, 5120]` BF16) with current `pre_mix` (`[T, 4]` F32), updating `h_stream` and `pre_mix` in place!
    pub fn forward_single_layer(
        &mut self,
        idx: usize,
        t: usize,
        start_pos: usize,
        shared: &mut DsSharedAttnState,
    ) {
        let h_dim = self.cfg.hidden_size;
        let head_dim = self.cfg.head_dim;
        let rope_dim = self.cfg.qk_rope_head_dim;
        let win = self.cfg.sliding_window;
        let norm_eps = self.cfg.rms_norm_eps;
        let hc_eps = self.cfg.hc_eps;
        let hc_iters = self.cfg.hc_sinkhorn_iters as i32;
        let hc_dim = (self.cfg.hc_mult * h_dim) as i32;
        let stream = self.stream;

        let layer = &self.layers[idx];
        let kv_st = &self.kv_states[idx];
        let compress_ratio = layer.compress_ratio;
        let is_kv_source = layer.is_kv_source;
        let is_index_source = layer.is_index_source;
        let layer_id = layer.layer_id;

        // --- 1. Attention sublayer: mHC mixes -> pre+norm -> MLA -> post+combine ---
        unsafe {
            fuego_launch_ds_mhc_mix_sinkhorn(
                self.scratch.h_stream.ptr,
                layer.hc_attn_fn.ptr as *const f32,
                layer.hc_attn_scale.ptr as *const f32,
                layer.hc_attn_base.ptr as *const f32,
                self.scratch.pre_mix_next.ptr as *mut f32,
                self.scratch.post_mix.ptr as *mut f32,
                self.scratch.comb_mix.ptr as *mut f32,
                t as i32,
                hc_dim,
                hc_iters,
                norm_eps,
                hc_eps,
                stream,
            );
            fuego_launch_ds_mhc_pre_norm(
                self.scratch.h_stream.ptr,
                self.scratch.pre_mix.ptr as *const f32,
                layer.attn_norm.ptr,
                self.scratch.x_norm.ptr,
                t as i32,
                h_dim as i32,
                norm_eps,
                stream,
            );

            // Q path: wq_a -> q_norm -> wq_b -> RoPE
            fuego_launch_ds_fp8_ue8m0_gemm(
                layer.wq_a.w.ptr,
                layer.wq_a.s.ptr as *const u8,
                self.scratch.x_norm.ptr,
                self.scratch.qr.ptr,
                layer.wq_a.m as i32,
                layer.wq_a.k as i32,
                t as i32,
                stream,
            );
            fuego_launch_ds_rmsnorm(
                self.scratch.qr.ptr,
                layer.q_norm.ptr,
                self.scratch.qr.ptr,
                t as i32,
                self.cfg.q_lora_rank as i32,
                norm_eps,
                stream,
            );
            fuego_launch_ds_fp8_ue8m0_gemm(
                layer.wq_b.w.ptr,
                layer.wq_b.s.ptr as *const u8,
                self.scratch.qr.ptr,
                self.scratch.q.ptr,
                layer.wq_b.m as i32,
                layer.wq_b.k as i32,
                t as i32,
                stream,
            );
            let (cos_p, sin_p) = if compress_ratio > 0 {
                (self.cos_cmp.ptr as *const f32, self.sin_cmp.ptr as *const f32)
            } else {
                (self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32)
            };
            fuego_launch_ds_rope_complex(
                self.scratch.q.ptr,
                cos_p,
                sin_p,
                self.scratch.pos_ids_dev.ptr as *const i32,
                t as i32,
                self.layout.n_q_local as i32,
                head_dim as i32,
                rope_dim as i32,
                0,
                stream,
            );

            // Window KV path: wkv -> kv_norm -> RoPE -> act_quant(fp8 1x32 ue8m0, inplace=True)
            fuego_launch_ds_fp8_ue8m0_gemm(
                layer.wkv.w.ptr,
                layer.wkv.s.ptr as *const u8,
                self.scratch.x_norm.ptr,
                self.scratch.kv_cur.ptr,
                layer.wkv.m as i32,
                layer.wkv.k as i32,
                t as i32,
                stream,
            );
            fuego_launch_ds_rmsnorm(
                self.scratch.kv_cur.ptr,
                layer.kv_norm.ptr,
                self.scratch.kv_cur.ptr,
                t as i32,
                head_dim as i32,
                norm_eps,
                stream,
            );
            fuego_launch_ds_rope_complex(
                self.scratch.kv_cur.ptr,
                cos_p,
                sin_p,
                self.scratch.pos_ids_dev.ptr as *const i32,
                t as i32,
                1,
                head_dim as i32,
                rope_dim as i32,
                0,
                stream,
            );
            fuego_launch_ds_act_quant_fp8_inplace(self.scratch.kv_cur.ptr, (t * head_dim) as i32, stream);

            // Update sliding-window ring buffer & stage window KV into `kv_concat`
            let row_bytes = head_dim * 2;
            if start_pos == 0 {
                if t <= win {
                    spark_cuda_memcpy_d2d_async(kv_st.window_kv.ptr, self.scratch.kv_cur.ptr, t * row_bytes, stream);
                } else {
                    let cutoff = t % win;
                    let tail_start = (t - win) * row_bytes;
                    let part1 = (win - cutoff) * row_bytes;
                    let part2 = cutoff * row_bytes;
                    if part1 > 0 {
                        spark_cuda_memcpy_d2d_async(
                            (kv_st.window_kv.ptr as *mut u8).add(cutoff * row_bytes) as *mut c_void,
                            (self.scratch.kv_cur.ptr as *const u8).add(tail_start) as *const c_void,
                            part1,
                            stream,
                        );
                    }
                    if part2 > 0 {
                        spark_cuda_memcpy_d2d_async(
                            kv_st.window_kv.ptr,
                            (self.scratch.kv_cur.ptr as *const u8).add(tail_start + part1) as *const c_void,
                            part2,
                            stream,
                        );
                    }
                }
                spark_cuda_memcpy_d2d_async(self.scratch.kv_concat.ptr, self.scratch.kv_cur.ptr, t * row_bytes, stream);
            } else {
                for ti in 0..t {
                    let slot = (start_pos + ti) % win;
                    spark_cuda_memcpy_d2d_async(
                        (kv_st.window_kv.ptr as *mut u8).add(slot * row_bytes) as *mut c_void,
                        (self.scratch.kv_cur.ptr as *const u8).add(ti * row_bytes) as *const c_void,
                        row_bytes,
                        stream,
                    );
                }
                spark_cuda_memcpy_d2d_async(self.scratch.kv_concat.ptr, kv_st.window_kv.ptr, win * row_bytes, stream);
            }
        }

        // Build exact causal sliding-window topk_idxs (handles multi-token verify T>1 with start_pos>0 cleanly!)
        let win_kv_slots = if start_pos == 0 { t } else { win };
        let win_topk = if start_pos == 0 { t.min(win) } else { win };
        let mut win_idxs = vec![-1i32; t * win_topk];
        if start_pos == 0 {
            for qi in 0..t {
                let base = (qi as isize - win as isize + 1).max(0);
                for j in 0..win_topk {
                    let pos = base + j as isize;
                    win_idxs[qi * win_topk + j] = if pos <= qi as isize { pos as i32 } else { -1 };
                }
            }
        } else {
            // Each ring slot `s` currently holds the most recent token written to `s` in `0..=last_end`.
            // Query `qi` at `q_pos = start_pos + qi` may ONLY attend to slots whose token position `<= q_pos`!
            let last_end = start_pos + t - 1;
            for qi in 0..t {
                let q_pos = start_pos + qi;
                let oldest = q_pos % win + 1;
                let mut col = 0;
                for s in (oldest..win).chain(0..oldest) {
                    let slot_pos = if s <= last_end {
                        // Largest p <= last_end with p % win == s
                        let rem = last_end % win;
                        if s <= rem { last_end - (rem - s) } else { last_end - rem - (win - s) }
                    } else {
                        usize::MAX
                    };
                    win_idxs[qi * win_topk + col] = if slot_pos <= q_pos && q_pos - slot_pos < win {
                        s as i32
                    } else {
                        -1
                    };
                    col += 1;
                }
            }
        }

        // Optional Compressed KV + Sparse Indexer path (for layers 2..39!)
        let mut total_topk = win_topk;
        let mut combined_idxs = win_idxs;
        if compress_ratio > 0 {
            let end_pos = start_pos + t;
            let cmp_len = end_pos / compress_ratio;
            let mut n_new_latents = 0usize;
            let mut latent_pos_ids: Vec<i32> = Vec::new();

            if is_kv_source {
                let comp = layer.compressor.as_ref().unwrap();
                let cmp_cache = kv_st.compress_kv.as_ref().unwrap();
                shared.compress_kv_ptr = cmp_cache.ptr;

                unsafe {
                    if compress_ratio == 1 {
                        fuego_launch_ds_bf16_linear(
                            comp.wkv.ptr,
                            self.scratch.x_norm.ptr,
                            std::ptr::null_mut(),
                            self.scratch.comp_latent.ptr,
                            head_dim as i32,
                            h_dim as i32,
                            t as i32,
                            1.0,
                            stream,
                        );
                        fuego_launch_ds_rmsnorm(
                            self.scratch.comp_latent.ptr,
                            comp.norm.ptr,
                            self.scratch.comp_latent.ptr,
                            t as i32,
                            head_dim as i32,
                            norm_eps,
                            stream,
                        );
                        n_new_latents = t;
                        latent_pos_ids = (start_pos..start_pos + t).map(|p| p as i32).collect();
                    } else {
                        // ratio == 2: FP32 wkv + wgate + softmax pool
                        let wgate = comp.wgate.as_ref().unwrap();
                        fuego_launch_ds_bf16_linear(
                            comp.wkv.ptr,
                            self.scratch.x_norm.ptr,
                            self.scratch.comp_kv_f32.ptr as *mut f32,
                            std::ptr::null_mut(),
                            head_dim as i32,
                            h_dim as i32,
                            t as i32,
                            1.0,
                            stream,
                        );
                        fuego_launch_ds_bf16_linear(
                            wgate.ptr,
                            self.scratch.x_norm.ptr,
                            self.scratch.comp_sc_f32.ptr as *mut f32,
                            std::ptr::null_mut(),
                            head_dim as i32,
                            h_dim as i32,
                            t as i32,
                            1.0,
                            stream,
                        );
                        let st_kv = kv_st.comp_kv_state.as_ref().unwrap();
                        let st_sc = kv_st.comp_sc_state.as_ref().unwrap();
                        let f32_row = head_dim * 4;
                        if let (Some(lkv), Some(lsc)) = (kv_st.last_comp_kv.as_ref(), kv_st.last_comp_sc.as_ref()) {
                            spark_cuda_memcpy_d2d_async(lkv.ptr, self.scratch.comp_kv_f32.ptr, t * f32_row, stream);
                            spark_cuda_memcpy_d2d_async(lsc.ptr, self.scratch.comp_sc_f32.ptr, t * f32_row, stream);
                        }
                        if start_pos == 0 {
                            let n_pairs = t / compress_ratio;
                            let rem = t % compress_ratio;
                            if rem > 0 {
                                spark_cuda_memcpy_d2d_async(
                                    st_kv.ptr,
                                    (self.scratch.comp_kv_f32.ptr as *const u8).add((t - rem) * f32_row) as *const c_void,
                                    rem * f32_row,
                                    stream,
                                );
                                spark_cuda_memcpy_d2d_async(
                                    st_sc.ptr,
                                    (self.scratch.comp_sc_f32.ptr as *const u8).add((t - rem) * f32_row) as *const c_void,
                                    rem * f32_row,
                                    stream,
                                );
                            }
                            if n_pairs > 0 {
                                fuego_launch_ds_compressor_pool2(
                                    self.scratch.comp_kv_f32.ptr as *const f32,
                                    self.scratch.comp_sc_f32.ptr as *const f32,
                                    self.scratch.comp_latent.ptr,
                                    n_pairs as i32,
                                    head_dim as i32,
                                    stream,
                                );
                                fuego_launch_ds_rmsnorm(
                                    self.scratch.comp_latent.ptr,
                                    comp.norm.ptr,
                                    self.scratch.comp_latent.ptr,
                                    n_pairs as i32,
                                    head_dim as i32,
                                    norm_eps,
                                    stream,
                                );
                                n_new_latents = n_pairs;
                                latent_pos_ids = (0..n_pairs).map(|g| (g * compress_ratio) as i32).collect();
                            }
                        } else {
                            // Sequential tokens during decode/verify
                            for ti in 0..t {
                                let p = start_pos + ti;
                                let slot = p % compress_ratio;
                                spark_cuda_memcpy_d2d_async(
                                    (st_kv.ptr as *mut u8).add(slot * f32_row) as *mut c_void,
                                    (self.scratch.comp_kv_f32.ptr as *const u8).add(ti * f32_row) as *const c_void,
                                    f32_row,
                                    stream,
                                );
                                spark_cuda_memcpy_d2d_async(
                                    (st_sc.ptr as *mut u8).add(slot * f32_row) as *mut c_void,
                                    (self.scratch.comp_sc_f32.ptr as *const u8).add(ti * f32_row) as *const c_void,
                                    f32_row,
                                    stream,
                                );
                                if (p + 1) % compress_ratio == 0 {
                                    fuego_launch_ds_compressor_pool2(
                                        st_kv.ptr as *const f32,
                                        st_sc.ptr as *const f32,
                                        (self.scratch.comp_latent.ptr as *mut u8).add(n_new_latents * head_dim * 2) as *mut c_void,
                                        1,
                                        head_dim as i32,
                                        stream,
                                    );
                                    n_new_latents += 1;
                                    latent_pos_ids.push((p + 1 - compress_ratio) as i32);
                                }
                            }
                            if n_new_latents > 0 {
                                fuego_launch_ds_rmsnorm(
                                    self.scratch.comp_latent.ptr,
                                    comp.norm.ptr,
                                    self.scratch.comp_latent.ptr,
                                    n_new_latents as i32,
                                    head_dim as i32,
                                    norm_eps,
                                    stream,
                                );
                            }
                        }
                    }
                }
            }

            // Indexer runs BEFORE RoPE/FP4 overwrite of `comp_latent`!
            let cmp_idxs: Vec<i32>;
            let cmp_topk_len: usize;
            if is_index_source {
                if cmp_len == 0 {
                    cmp_idxs = Vec::new();
                    cmp_topk_len = 0;
                } else {
                    let idxr = layer.indexer.as_ref().unwrap();
                    let cos_p = self.cos_cmp.ptr as *const f32;
                    let sin_p = self.sin_cmp.ptr as *const f32;
                    unsafe {
                        if idxr.owns_k {
                            let ik_cache = kv_st.index_k.as_ref().unwrap();
                            shared.index_k_ptr = ik_cache.ptr;
                            if n_new_latents > 0 {
                                let lpos_buf = upload_i32(&latent_pos_ids);
                                fuego_launch_ds_bf16_linear(
                                    idxr.wk.as_ref().unwrap().ptr,
                                    self.scratch.comp_latent.ptr,
                                    std::ptr::null_mut(),
                                    self.scratch.idx_k_tmp.ptr,
                                    self.cfg.index_head_dim as i32,
                                    head_dim as i32,
                                    n_new_latents as i32,
                                    1.0,
                                    stream,
                                );
                                fuego_launch_ds_rmsnorm(
                                    self.scratch.idx_k_tmp.ptr,
                                    idxr.k_norm.as_ref().unwrap().ptr,
                                    self.scratch.idx_k_tmp.ptr,
                                    n_new_latents as i32,
                                    self.cfg.index_head_dim as i32,
                                    norm_eps,
                                    stream,
                                );
                                fuego_launch_ds_rope_complex(
                                    self.scratch.idx_k_tmp.ptr,
                                    cos_p,
                                    sin_p,
                                    lpos_buf.ptr as *const i32,
                                    n_new_latents as i32,
                                    1,
                                    self.cfg.index_head_dim as i32,
                                    rope_dim as i32,
                                    0,
                                    stream,
                                );
                                fuego_launch_ds_act_quant_fp4_inplace(
                                    self.scratch.idx_k_tmp.ptr,
                                    (n_new_latents * self.cfg.index_head_dim) as i32,
                                    32,
                                    0, // UE8M0
                                    stream,
                                );
                                let dst_off = (start_pos / compress_ratio) * self.cfg.index_head_dim * 2;
                                spark_cuda_memcpy_d2d_async(
                                    (ik_cache.ptr as *mut u8).add(dst_off) as *mut c_void,
                                    self.scratch.idx_k_tmp.ptr,
                                    n_new_latents * self.cfg.index_head_dim * 2,
                                    stream,
                                );
                                spark_cuda_stream_sync(stream);
                            }
                        }

                        // Indexer Q + weights_proj + score
                        fuego_launch_ds_fp8_ue8m0_gemm(
                            idxr.wq_b.w.ptr,
                            idxr.wq_b.s.ptr as *const u8,
                            self.scratch.qr.ptr,
                            self.scratch.idx_q.ptr,
                            idxr.wq_b.m as i32,
                            idxr.wq_b.k as i32,
                            t as i32,
                            stream,
                        );
                        fuego_launch_ds_rope_complex(
                            self.scratch.idx_q.ptr,
                            cos_p,
                            sin_p,
                            self.scratch.pos_ids_dev.ptr as *const i32,
                            t as i32,
                            idxr.n_local_heads as i32,
                            self.cfg.index_head_dim as i32,
                            rope_dim as i32,
                            0,
                            stream,
                        );
                        fuego_launch_ds_act_quant_fp4_inplace(
                            self.scratch.idx_q.ptr,
                            (t * idxr.n_local_heads * self.cfg.index_head_dim) as i32,
                            32,
                            0, // UE8M0
                            stream,
                        );
                        let w_scale = (self.cfg.index_head_dim as f32).powf(-0.5)
                            * (self.cfg.index_n_heads as f32).powf(-0.5);
                        fuego_launch_ds_bf16_linear(
                            idxr.weights_proj.ptr,
                            self.scratch.x_norm.ptr,
                            self.scratch.idx_w.ptr as *mut f32,
                            std::ptr::null_mut(),
                            idxr.n_local_heads as i32,
                            h_dim as i32,
                            t as i32,
                            w_scale,
                            stream,
                        );
                        fuego_launch_ds_indexer_score(
                            self.scratch.idx_q.ptr,
                            shared.index_k_ptr,
                            self.scratch.idx_w.ptr as *const f32,
                            self.scratch.idx_scores.ptr as *mut f32,
                            t as i32,
                            idxr.n_local_heads as i32,
                            cmp_len as i32,
                            stream,
                        );
                        spark_cuda_stream_sync(stream);
                    }

                    let mut scores = vec![0.0f32; t * cmp_len];
                    unsafe {
                        spark_cuda_memcpy_d2h(
                            scores.as_mut_ptr() as *mut c_void,
                            self.scratch.idx_scores.ptr,
                            scores.len() * 4,
                        );
                    }
                    // AllReduce indexer scores across TP ranks if TP > 1
                    if self.layout.tp_size > 1 {
                        let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
                        let mut bf: Vec<u16> = scores.iter().map(|&v| f32_to_bf16(v)).collect();
                        rdma.allreduce_bf16(&mut bf, 0);
                        for (s, b) in scores.iter_mut().zip(bf.iter()) {
                            *s = bf16_to_f32(*b);
                        }
                    }

                    // Causal mask + Layer-20 candidate block selection / filtering + exact sorted top-K!
                    let cand_src = self.cfg.candidate_source_layer_id;
                    let is_cand_src = cand_src >= 0 && layer_id == cand_src as usize;
                    let uses_cand = cand_src >= 0 && layer_id > cand_src as usize;
                    if is_cand_src {
                        shared.l20_candidates = vec![false; t * cmp_len];
                        shared.l20_cmp_len = cmp_len;
                    }

                    cmp_topk_len = self.cfg.index_topk.min(cmp_len);
                    let mut out_idxs = vec![-1i32; t * cmp_topk_len];
                    for qi in 0..t {
                        let clen = (start_pos + qi + 1) / compress_ratio;
                        let row = &mut scores[qi * cmp_len..(qi + 1) * cmp_len];
                        for j in clen..cmp_len {
                            row[j] = f32::NEG_INFINITY;
                        }
                        if is_cand_src {
                            let bsz = self.cfg.candidate_block_size;
                            let n_blks = (cmp_len + bsz - 1) / bsz;
                            let mut blk_sc = vec![f32::NEG_INFINITY; n_blks];
                            for b in 0..n_blks {
                                let s0 = b * bsz;
                                let s1 = (s0 + bsz).min(cmp_len);
                                let mut mx = f32::NEG_INFINITY;
                                for j in s0..s1 {
                                    if row[j] > mx {
                                        mx = row[j];
                                    }
                                }
                                blk_sc[b] = mx;
                            }
                            if clen > 0 {
                                let last_b = (clen - 1) / bsz;
                                if last_b < n_blks {
                                    blk_sc[last_b] = f32::INFINITY;
                                }
                            }
                            let mut order: Vec<usize> = (0..n_blks).collect();
                            order.sort_by(|&a, &b| blk_sc[b].total_cmp(&blk_sc[a]));
                            let keep_n = self.cfg.candidate_topk_blocks.min(n_blks);
                            for &b in &order[..keep_n] {
                                if blk_sc[b] > f32::NEG_INFINITY {
                                    for j in (b * bsz)..((b + 1) * bsz).min(cmp_len) {
                                        shared.l20_candidates[qi * cmp_len + j] = true;
                                    }
                                }
                            }
                        } else if uses_cand && shared.l20_cmp_len == cmp_len {
                            for j in 0..cmp_len {
                                if !shared.l20_candidates[qi * cmp_len + j] {
                                    row[j] = f32::NEG_INFINITY;
                                }
                            }
                        }
                        let mut ord: Vec<usize> = (0..cmp_len).collect();
                        ord.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                        let mut top: Vec<usize> = ord[..cmp_topk_len].to_vec();
                        top.sort_unstable();
                        for (k, &j) in top.iter().enumerate() {
                            out_idxs[qi * cmp_topk_len + k] = if j < clen {
                                (j + win_kv_slots) as i32
                            } else {
                                -1
                            };
                        }
                    }
                    cmp_idxs = out_idxs;
                }
                shared.last_topk_idxs = cmp_idxs.clone();
                shared.last_topk_len = cmp_topk_len;
            } else {
                cmp_idxs = shared.last_topk_idxs.clone();
                cmp_topk_len = shared.last_topk_len;
            }

            // Now apply RoPE + NVFP4 (1x16 E4M3) quant to newly compressed latents & write to `compress_kv`!
            if is_kv_source && n_new_latents > 0 {
                let cmp_cache = kv_st.compress_kv.as_ref().unwrap();
                let lpos_buf = upload_i32(&latent_pos_ids);
                unsafe {
                    fuego_launch_ds_rope_complex(
                        self.scratch.comp_latent.ptr,
                        self.cos_cmp.ptr as *const f32,
                        self.sin_cmp.ptr as *const f32,
                        lpos_buf.ptr as *const i32,
                        n_new_latents as i32,
                        1,
                        head_dim as i32,
                        rope_dim as i32,
                        0,
                        stream,
                    );
                    fuego_launch_ds_act_quant_fp4_inplace(
                        self.scratch.comp_latent.ptr,
                        (n_new_latents * head_dim) as i32,
                        16,
                        1, // E4M3
                        stream,
                    );
                    let dst_off = (start_pos / compress_ratio) * head_dim * 2;
                    spark_cuda_memcpy_d2d_async(
                        (cmp_cache.ptr as *mut u8).add(dst_off) as *mut c_void,
                        self.scratch.comp_latent.ptr,
                        n_new_latents * head_dim * 2,
                        stream,
                    );
                    spark_cuda_stream_sync(stream);
                }
            }

            if cmp_len > 0 && cmp_topk_len > 0 {
                unsafe {
                    spark_cuda_memcpy_d2d_async(
                        (self.scratch.kv_concat.ptr as *mut u8).add(win_kv_slots * head_dim * 2) as *mut c_void,
                        shared.compress_kv_ptr,
                        cmp_len * head_dim * 2,
                        stream,
                    );
                }
                let old_w = total_topk;
                total_topk = old_w + cmp_topk_len;
                let mut merged = vec![-1i32; t * total_topk];
                for qi in 0..t {
                    merged[qi * total_topk..qi * total_topk + old_w]
                        .copy_from_slice(&combined_idxs[qi * old_w..(qi + 1) * old_w]);
                    merged[qi * total_topk + old_w..(qi + 1) * total_topk]
                        .copy_from_slice(&cmp_idxs[qi * cmp_topk_len..(qi + 1) * cmp_topk_len]);
                }
                combined_idxs = merged;
            }
        }

        // Upload combined_idxs asynchronously (no host-device sync stall!)
        unsafe {
            spark_cuda_memcpy_h2d_async(
                self.scratch.topk_idxs_dev.ptr,
                combined_idxs.as_ptr() as *const c_void,
                combined_idxs.len() * 4,
                stream,
            );
        }
        let softmax_scale = (head_dim as f32).powf(-0.5);
        let group_in = (self.cfg.num_attention_heads / self.cfg.o_groups) * head_dim; // 8 * 512 = 4096
        let (cos_p, sin_p) = if compress_ratio > 0 {
            (self.cos_cmp.ptr as *const f32, self.sin_cmp.ptr as *const f32)
        } else {
            (self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32)
        };
        unsafe {
            fuego_launch_ds_sparse_mla_attn(
                self.scratch.q.ptr,
                self.scratch.kv_concat.ptr,
                layer.attn_sink.ptr as *const f32,
                self.scratch.topk_idxs_dev.ptr as *const i32,
                self.scratch.attn_out.ptr,
                t as i32,
                self.layout.n_q_local as i32,
                total_topk as i32,
                softmax_scale,
                stream,
            );
            fuego_launch_ds_rope_complex(
                self.scratch.attn_out.ptr,
                cos_p,
                sin_p,
                self.scratch.pos_ids_dev.ptr as *const i32,
                t as i32,
                self.layout.n_q_local as i32,
                head_dim as i32,
                rope_dim as i32,
                1, // inverse RoPE!
                stream,
            );
            fuego_launch_ds_act_quant_fp8_inplace(
                self.scratch.attn_out.ptr,
                (t * self.layout.n_q_local * head_dim) as i32,
                stream,
            );
            fuego_launch_ds_grouped_wo_a_fp8(
                layer.wo_a.w.ptr,
                layer.wo_a.s.ptr as *const u8,
                self.scratch.attn_out.ptr,
                self.scratch.wo_a_out.ptr,
                t as i32,
                self.layout.n_o_groups_local as i32,
                self.cfg.o_lora_rank as i32,
                group_in as i32,
                stream,
            );
            fuego_launch_ds_fp8_ue8m0_gemm(
                layer.wo_b.w.ptr,
                layer.wo_b.s.ptr as *const u8,
                self.scratch.wo_a_out.ptr,
                self.scratch.sub_out.ptr,
                layer.wo_b.m as i32,
                layer.wo_b.k as i32,
                t as i32,
                stream,
            );
        }
        self.allreduce_bf16_inplace(self.scratch.sub_out.ptr, t * h_dim);

        // mHC post combine for attention -> h_stream_alt
        let layer = &self.layers[idx];
        unsafe {
            fuego_launch_ds_mhc_post_combine(
                self.scratch.sub_out.ptr,
                self.scratch.h_stream.ptr,
                self.scratch.post_mix.ptr as *const f32,
                self.scratch.comb_mix.ptr as *const f32,
                self.scratch.h_stream_alt.ptr,
                t as i32,
                h_dim as i32,
                stream,
            );

            // --- 2. MoE FFN sublayer: mHC mixes -> pre(using attn's pre_mix_next!)+norm -> Router+MXFP4+Shared -> post ---
            fuego_launch_ds_mhc_mix_sinkhorn(
                self.scratch.h_stream_alt.ptr,
                layer.hc_ffn_fn.ptr as *const f32,
                layer.hc_ffn_scale.ptr as *const f32,
                layer.hc_ffn_base.ptr as *const f32,
                self.scratch.pre_mix.ptr as *mut f32, // next layer's pre_mix!
                self.scratch.post_mix.ptr as *mut f32,
                self.scratch.comb_mix.ptr as *mut f32,
                t as i32,
                hc_dim,
                hc_iters,
                norm_eps,
                hc_eps,
                stream,
            );
            fuego_launch_ds_mhc_pre_norm(
                self.scratch.h_stream_alt.ptr,
                self.scratch.pre_mix_next.ptr as *const f32,
                layer.ffn_norm.ptr,
                self.scratch.x_norm.ptr,
                t as i32,
                h_dim as i32,
                norm_eps,
                stream,
            );

            // Router: gate_w @ x_norm -> sqrt(softplus) + bias top-K
            fuego_launch_ds_bf16_linear(
                layer.gate_w.ptr,
                self.scratch.x_norm.ptr,
                self.scratch.gate_scores.ptr as *mut f32,
                std::ptr::null_mut(),
                layer.n_routed_experts as i32,
                h_dim as i32,
                t as i32,
                1.0,
                stream,
            );
            fuego_launch_ds_moe_gate(
                self.scratch.gate_scores.ptr as *const f32,
                layer.gate_bias.ptr as *const f32,
                self.scratch.moe_ids.ptr as *mut i32,
                self.scratch.moe_weights.ptr as *mut f32,
                t as i32,
                layer.n_routed_experts as i32,
                layer.top_k as i32,
                1.0,
                self.cfg.routed_scaling_factor,
                1,
                stream,
            );

            // Fused Top-K MXFP4 routed experts!
            fuego_launch_ds_mxfp4_moe(
                layer.w1_all.ptr as *const u8,
                layer.s1_all.ptr as *const u8,
                layer.w3_all.ptr as *const u8,
                layer.s3_all.ptr as *const u8,
                layer.w2_all.ptr as *const u8,
                layer.s2_all.ptr as *const u8,
                self.scratch.x_norm.ptr,
                self.scratch.moe_ids.ptr as *const i32,
                self.scratch.moe_weights.ptr as *const f32,
                self.scratch.moe_mid.ptr,
                self.scratch.sub_out.ptr,
                t as i32,
                layer.top_k as i32,
                h_dim as i32,
                self.layout.inter_local as i32,
                self.cfg.swiglu_limit,
                stream,
            );

            // Shared expert (FP8 32x32 UE8M0) + clamped SwiGLU + add BEFORE the single AllReduce!
            fuego_launch_ds_fp8_ue8m0_gemm(
                layer.sh_w1.w.ptr,
                layer.sh_w1.s.ptr as *const u8,
                self.scratch.x_norm.ptr,
                self.scratch.sh_gate.ptr,
                layer.sh_w1.m as i32,
                layer.sh_w1.k as i32,
                t as i32,
                stream,
            );
            fuego_launch_ds_fp8_ue8m0_gemm(
                layer.sh_w3.w.ptr,
                layer.sh_w3.s.ptr as *const u8,
                self.scratch.x_norm.ptr,
                self.scratch.sh_up.ptr,
                layer.sh_w3.m as i32,
                layer.sh_w3.k as i32,
                t as i32,
                stream,
            );
            fuego_launch_ds_clamped_swiglu(
                self.scratch.sh_gate.ptr,
                self.scratch.sh_up.ptr,
                self.scratch.sh_gate.ptr,
                (t * self.layout.inter_local) as i32,
                self.cfg.swiglu_limit,
                stream,
            );
            fuego_launch_ds_fp8_ue8m0_gemm(
                layer.sh_w2.w.ptr,
                layer.sh_w2.s.ptr as *const u8,
                self.scratch.sh_gate.ptr,
                self.scratch.shared_out.ptr,
                layer.sh_w2.m as i32,
                layer.sh_w2.k as i32,
                t as i32,
                stream,
            );
            fuego_launch_ds_bf16_add_inplace(
                self.scratch.sub_out.ptr,
                self.scratch.shared_out.ptr,
                (t * h_dim) as i32,
                stream,
            );
        }
        self.allreduce_bf16_inplace(self.scratch.sub_out.ptr, t * h_dim);

        unsafe {
            fuego_launch_ds_mhc_post_combine(
                self.scratch.sub_out.ptr,
                self.scratch.h_stream_alt.ptr,
                self.scratch.post_mix.ptr as *const f32,
                self.scratch.comb_mix.ptr as *const f32,
                self.scratch.h_stream.ptr,
                t as i32,
                h_dim as i32,
                stream,
            );
        }
    }

    /// Run `self.layers` in sequence on `token_ids` starting at `start_pos`, returning the final
    /// collapsed hidden state `[T, 5120]` (or greedy next token if `head_w` is loaded).
    pub fn forward_tokens(&mut self, token_ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        let t = token_ids.len();
        let h_dim = self.cfg.hidden_size;
        let stream = self.stream;

        // 1. Embed lookup -> expand to 4 HC lanes + identity pre_mix [1, 0, 0, 0]
        let embed = self.embed_w.as_ref().ok_or("embed_w not loaded")?;
        unsafe {
            for (ti, &tok) in token_ids.iter().enumerate() {
                spark_cuda_memcpy_d2d_async(
                    (self.scratch.x_norm.ptr as *mut u8).add(ti * h_dim * 2) as *mut c_void,
                    (embed.ptr as *const u8).add((tok as usize) * h_dim * 2) as *const c_void,
                    h_dim * 2,
                    stream,
                );
            }
            fuego_launch_ds_hc_expand(self.scratch.x_norm.ptr, self.scratch.h_stream.ptr, t as i32, h_dim as i32, stream);
        }
        let mut init_pre = vec![0.0f32; t * self.cfg.hc_mult];
        for ti in 0..t {
            init_pre[ti * self.cfg.hc_mult] = 1.0;
        }
        let pos_ids: Vec<i32> = (start_pos..start_pos + t).map(|p| p as i32).collect();
        unsafe {
            spark_cuda_memcpy_h2d_async(
                self.scratch.pre_mix.ptr,
                init_pre.as_ptr() as *const c_void,
                init_pre.len() * 4,
                stream,
            );
            spark_cuda_memcpy_h2d_async(
                self.scratch.pos_ids_dev.ptr,
                pos_ids.as_ptr() as *const c_void,
                pos_ids.len() * 4,
                stream,
            );
        }

        let mut shared = DsSharedAttnState {
            compress_kv_ptr: std::ptr::null(),
            index_k_ptr: std::ptr::null(),
            last_topk_idxs: Vec::new(),
            last_topk_len: 0,
            l20_candidates: Vec::new(),
            l20_cmp_len: 0,
        };

        // Precompute Engram n-gram hashes if active
        let engram_hashes = self
            .engram_hash
            .as_mut()
            .map(|eh| eh.push_and_hash(token_ids, start_pos));

        let n_layers = self.layers.len();
        let target_ids = self.cfg.dspark_target_layer_ids.clone();
        let n_targets = target_ids.len();
        for idx in 0..n_layers {
            let lid = self.layers[idx].layer_id;
            // Apply Engram n-gram lookup & signed-sqrt gate before layer attention if present
            if let Some(ref hashes_all) = engram_hashes {
                let mut fetched: Option<(usize, Vec<u8>, Vec<u8>)> = None;
                if let Some(ref mut eng) = self.layers[idx].engram {
                    if let Some(ref mut tbl) = eng.table {
                        let row_ids = &hashes_all[eng.engram_idx];
                        let n_rows = row_ids.len();
                        let mut w_host = vec![0u8; n_rows * tbl.head_dim];
                        let mut s_host = vec![0u8; n_rows * tbl.scale_cols];
                        for (ri, &rid) in row_ids.iter().enumerate() {
                            tbl.fetch_row(
                                rid,
                                &mut w_host[ri * tbl.head_dim..(ri + 1) * tbl.head_dim],
                                &mut s_host[ri * tbl.scale_cols..(ri + 1) * tbl.scale_cols],
                            )?;
                        }
                        fetched = Some((n_rows, w_host, s_host));
                    }
                }
                if let Some((n_rows, w_host, s_host)) = fetched {
                    let eng = self.layers[idx].engram.as_ref().unwrap();
                    self.scratch.engram_w_tmp.copy_from_slice(&w_host);
                    self.scratch.engram_s_tmp.copy_from_slice(&s_host);
                    unsafe {
                        fuego_launch_ds_engram_dequant(
                            self.scratch.engram_w_tmp.ptr,
                            self.scratch.engram_s_tmp.ptr as *const u8,
                            self.scratch.engram_emb.ptr,
                            n_rows as i32,
                            self.cfg.engram_head_dim as i32,
                            stream,
                        );
                        fuego_launch_ds_fp8_ue8m0_gemm(
                            eng.wkv.w.ptr,
                            eng.wkv.s.ptr as *const u8,
                            self.scratch.engram_emb.ptr,
                            self.scratch.engram_kv.ptr,
                            eng.wkv.m as i32,
                            eng.wkv.k as i32,
                            t as i32,
                            stream,
                        );
                        fuego_launch_ds_engram_gate(
                            self.scratch.h_stream.ptr,
                            self.scratch.engram_kv.ptr,
                            eng.qk_w.ptr,
                            t as i32,
                            h_dim as i32,
                            self.cfg.rms_norm_eps,
                            stream,
                        );
                    }
                }
            }
            // Capture DSpark target-layer h.mean(dim=2) BEFORE the layer runs (exact match to model.py line 1268!)
            if let Some(ti_pos) = target_ids.iter().position(|&id| id == lid) {
                unsafe {
                    fuego_launch_ds_hc_collapse(
                        self.scratch.h_stream.ptr,
                        std::ptr::null(),
                        self.scratch.main_h_tmp.ptr,
                        t as i32,
                        h_dim as i32,
                        1, // mean over 4 HC lanes!
                        stream,
                    );
                    let row_dst_stride = n_targets * h_dim * 2;
                    for tok_i in 0..t {
                        let dst = (self.scratch.main_hiddens.ptr as *mut u8)
                            .add(tok_i * row_dst_stride + ti_pos * h_dim * 2) as *mut c_void;
                        let src = (self.scratch.main_h_tmp.ptr as *const u8).add(tok_i * h_dim * 2) as *const c_void;
                        spark_cuda_memcpy_d2d_async(dst, src, h_dim * 2, stream);
                    }
                }
            }
            self.forward_single_layer(idx, t, start_pos, &mut shared);
        }

        // Collapse 4 HC lanes using final `pre_mix`
        unsafe {
            fuego_launch_ds_hc_collapse(
                self.scratch.h_stream.ptr,
                self.scratch.pre_mix.ptr as *const f32,
                self.scratch.x_norm.ptr,
                t as i32,
                h_dim as i32,
                0,
                stream,
            );
            spark_cuda_stream_sync(stream);
        }

        let mut out_bf16 = vec![0u16; t * h_dim];
        unsafe {
            spark_cuda_memcpy_d2h(out_bf16.as_mut_ptr() as *mut c_void, self.scratch.x_norm.ptr, t * h_dim * 2);
        }
        Ok(out_bf16.into_iter().map(bf16_to_f32).collect())
    }

    /// Run `final_norm` + `head_w` on position `pos_idx` of `self.scratch.x_norm`, returning exact
    /// global TP `(token_id, logit)` (reduces across all ranks via `allreduce_argmax_f32` when TP > 1).
    pub fn greedy_head_at(&mut self, pos_idx: usize) -> Result<(u32, f32), String> {
        let fnorm = self.final_norm.as_ref().ok_or("final_norm not loaded")?;
        let head = self.head_w.as_ref().ok_or("head_w not loaded")?;
        let h_dim = self.cfg.hidden_size;
        let stream = self.stream;
        unsafe {
            let x_ptr = (self.scratch.x_norm.ptr as *const u8).add(pos_idx * h_dim * 2) as *const c_void;
            fuego_launch_ds_rmsnorm(x_ptr, fnorm.ptr, self.scratch.sub_out.ptr, 1, h_dim as i32, self.cfg.rms_norm_eps, stream);
            fuego_launch_ds_bf16_linear(
                head.ptr,
                self.scratch.sub_out.ptr,
                self.scratch.logits_local.ptr as *mut f32,
                std::ptr::null_mut(),
                self.layout.vocab_local as i32,
                h_dim as i32,
                1,
                1.0,
                stream,
            );
            fuego_launch_ds_argmax_f32(
                self.scratch.logits_local.ptr as *const f32,
                self.layout.vocab_local as i32,
                self.scratch.argmax_id.ptr as *mut i32,
                self.scratch.argmax_val.ptr as *mut f32,
                stream,
            );
            spark_cuda_stream_sync(stream);
        }
        let mut id_buf = [0u8; 4];
        let mut val_buf = [0u8; 4];
        self.scratch.argmax_id.copy_to_slice(&mut id_buf);
        self.scratch.argmax_val.copy_to_slice(&mut val_buf);
        let local_id = (self.layout.vocab_start + i32::from_le_bytes(id_buf) as usize) as u32;
        let local_val = f32::from_le_bytes(val_buf);
        if self.layout.tp_size > 1 {
            let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
            Ok(rdma.allreduce_argmax_f32(local_id, local_val, 0))
        } else {
            Ok((local_id, local_val))
        }
    }

    pub fn greedy_head_last_token(&mut self, t: usize) -> Result<(u32, f32), String> {
        self.greedy_head_at(t - 1)
    }

    /// Run full backbone on `tokens` (`T <= 8`) at `start_pos` and return exact greedy predictions
    /// for all `T` positions using a SINGLE batched `lm_head` pass (6x less head DRAM traffic!).
    pub fn verify_block_greedy(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<(u32, f32)>, String> {
        let _ = self.forward_tokens(tokens, start_pos)?;
        let t = tokens.len();
        if t > 8 {
            let mut preds = Vec::with_capacity(t);
            for i in 0..t {
                preds.push(self.greedy_head_at(i)?);
            }
            return Ok(preds);
        }
        let fnorm = self.final_norm.as_ref().ok_or("final_norm not loaded")?;
        let head = self.head_w.as_ref().ok_or("head_w not loaded")?;
        let h_dim = self.cfg.hidden_size;
        let vl = self.layout.vocab_local;
        let stream = self.stream;
        unsafe {
            fuego_launch_ds_rmsnorm(
                self.scratch.x_norm.ptr,
                fnorm.ptr,
                self.scratch.sub_out.ptr,
                t as i32,
                h_dim as i32,
                self.cfg.rms_norm_eps,
                stream,
            );
            fuego_launch_ds_bf16_linear(
                head.ptr,
                self.scratch.sub_out.ptr,
                self.scratch.logits_local.ptr as *mut f32,
                std::ptr::null_mut(),
                vl as i32,
                h_dim as i32,
                t as i32,
                1.0,
                stream,
            );
        }
        let mut preds = Vec::with_capacity(t);
        for i in 0..t {
            unsafe {
                let lptr = (self.scratch.logits_local.ptr as *const f32).add(i * vl);
                fuego_launch_ds_argmax_f32(
                    lptr,
                    vl as i32,
                    self.scratch.argmax_id.ptr as *mut i32,
                    self.scratch.argmax_val.ptr as *mut f32,
                    stream,
                );
                spark_cuda_stream_sync(stream);
            }
            let mut id_buf = [0u8; 4];
            let mut val_buf = [0u8; 4];
            self.scratch.argmax_id.copy_to_slice(&mut id_buf);
            self.scratch.argmax_val.copy_to_slice(&mut val_buf);
            let local_id = (self.layout.vocab_start + i32::from_le_bytes(id_buf) as usize) as u32;
            let local_val = f32::from_le_bytes(val_buf);
            let best = if self.layout.tp_size > 1 {
                let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
                rdma.allreduce_argmax_f32(local_id, local_val, 0)
            } else {
                (local_id, local_val)
            };
            preds.push(best);
        }
        Ok(preds)
    }

    /// Restore exact ratio-2 Compressor partial state after accepting `n_commit` of `t` verified tokens!
    pub fn commit_verify_state(&mut self, start_pos: usize, n_commit: usize) {
        let end_pos = start_pos + n_commit;
        if end_pos % 2 == 1 {
            let f32_row = self.cfg.head_dim * 4;
            let last_accepted_idx = n_commit - 1;
            for kv_st in &self.kv_states {
                if let (Some(st_kv), Some(st_sc), Some(lkv), Some(lsc)) = (
                    kv_st.comp_kv_state.as_ref(),
                    kv_st.comp_sc_state.as_ref(),
                    kv_st.last_comp_kv.as_ref(),
                    kv_st.last_comp_sc.as_ref(),
                ) {
                    unsafe {
                        spark_cuda_memcpy_d2d_async(
                            st_kv.ptr,
                            (lkv.ptr as *const u8).add(last_accepted_idx * f32_row) as *const c_void,
                            f32_row,
                            self.stream,
                        );
                        spark_cuda_memcpy_d2d_async(
                            st_sc.ptr,
                            (lsc.ptr as *const u8).add(last_accepted_idx * f32_row) as *const c_void,
                            f32_row,
                            self.stream,
                        );
                    }
                }
            }
        }
    }
}

/// 3-layer DSpark block-diffusion speculative drafter (`mtp.0..2`, `block_size=5`,
/// 128 MXFP4 experts / top-3, rank-256 Markov head, per-position confidence head).
pub struct DSparkDrafter {
    pub cfg: DeepSeekV41TextConfig,
    pub layout: Ds1214TpLayout,
    pub main_proj: DsFp8Weight,     // [5120, 15360]
    pub main_norm: DeviceBuf,       // [5120] BF16
    pub layers: Vec<DsLayerWeights>, // mtp.0..2
    pub kv_windows: Vec<DeviceBuf>, // [window_size, 512] BF16 per stage
    pub final_norm: DeviceBuf,      // mtp.2.norm [5120] BF16
    pub markov_embed: DeviceBuf,    // [129280, 256] BF16
    pub markov_head: DeviceBuf,     // [vocab_local, 256] BF16
    pub conf_proj: DeviceBuf,       // [1, 5376] BF16
    pub main_x_buf: DeviceBuf,      // [max_t, 5120] BF16
    pub markov_logits: DeviceBuf,   // [vocab_local] F32
    pub block_logits: DeviceBuf,    // [block_size, vocab_local] F32
}

impl DSparkDrafter {
    pub fn load(model_dir: &str, tp_rank: usize, tp_size: usize, max_t: usize) -> Result<Self, String> {
        let cfg = DeepSeekV41TextConfig::load(model_dir)?;
        let layout = Ds1214TpLayout::new(&cfg, tp_rank, tp_size);
        let store = SafetensorsStore::open(model_dir)?;

        let main_proj = DsFp8Weight::load_full(&store, "mtp.0.main_proj")?;
        let main_norm = upload_bytes(&store.read_bytes("mtp.0.main_norm.weight")?);
        let mut layers = Vec::with_capacity(cfg.num_nextn_predict_layers);
        let mut kv_windows = Vec::with_capacity(cfg.num_nextn_predict_layers);
        for s in 0..cfg.num_nextn_predict_layers {
            layers.push(DsLayerWeights::load(
                &store,
                &cfg,
                &layout,
                &format!("mtp.{}", s),
                cfg.num_hidden_layers + s,
                false,
            )?);
            kv_windows.push(DeviceBuf::alloc_zeroed(cfg.sliding_window * cfg.head_dim * 2));
        }
        let last = cfg.num_nextn_predict_layers - 1;
        let final_norm = upload_bytes(&store.read_bytes(&format!("mtp.{}.norm.weight", last))?);
        let markov_embed = upload_bytes(&store.read_bytes(&format!("mtp.{}.markov_head.embed.weight", last))?);
        let mh_all = store.read_bytes(&format!("mtp.{}.markov_head.head.weight", last))?;
        let mh_meta = store.meta(&format!("mtp.{}.markov_head.head.weight", last))?;
        let mh_shard = if mh_meta.shape[0] == layout.vocab_local {
            mh_all
        } else {
            slice_rows(&mh_all, cfg.dspark_markov_rank * 2, layout.vocab_start, layout.vocab_local)
        };
        let conf_proj = upload_bytes(&store.read_bytes(&format!("mtp.{}.confidence_head.proj.weight", last))?);

        Ok(Self {
            main_x_buf: DeviceBuf::alloc_zeroed(max_t * cfg.hidden_size * 2),
            markov_logits: DeviceBuf::alloc_zeroed(layout.vocab_local * 4),
            block_logits: DeviceBuf::alloc_zeroed(cfg.dspark_block_size * layout.vocab_local * 4),
            cfg,
            layout,
            main_proj,
            main_norm,
            layers,
            kv_windows,
            final_norm,
            markov_embed,
            markov_head: upload_bytes(&mh_shard),
            conf_proj,
        })
    }

    /// Seed the 3 DSpark sliding-window KV caches from prefill `main_hidden [T, 15360]`.
    pub fn seed_prefill_kv(
        &mut self,
        main_hidden_ptr: *const c_void,
        t: usize,
        cos_win: *const f32,
        sin_win: *const f32,
        scratch: &mut DsScratch,
        stream: CudaStream,
    ) {
        let h_dim = self.cfg.hidden_size;
        let head_dim = self.cfg.head_dim;
        let win = self.cfg.sliding_window;
        let pos_ids: Vec<i32> = (0..t).map(|p| p as i32).collect();
        scratch.pos_ids_dev.copy_from_slice(unsafe {
            std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, pos_ids.len() * 4)
        });
        unsafe {
            fuego_launch_ds_fp8_ue8m0_gemm(
                self.main_proj.w.ptr,
                self.main_proj.s.ptr as *const u8,
                main_hidden_ptr,
                self.main_x_buf.ptr,
                self.main_proj.m as i32,
                self.main_proj.k as i32,
                t as i32,
                stream,
            );
            fuego_launch_ds_rmsnorm(
                self.main_x_buf.ptr,
                self.main_norm.ptr,
                self.main_x_buf.ptr,
                t as i32,
                h_dim as i32,
                self.cfg.rms_norm_eps,
                stream,
            );
            let row_bytes = head_dim * 2;
            for (si, layer) in self.layers.iter().enumerate() {
                fuego_launch_ds_fp8_ue8m0_gemm(
                    layer.wkv.w.ptr,
                    layer.wkv.s.ptr as *const u8,
                    self.main_x_buf.ptr,
                    scratch.kv_cur.ptr,
                    layer.wkv.m as i32,
                    layer.wkv.k as i32,
                    t as i32,
                    stream,
                );
                fuego_launch_ds_rmsnorm(
                    scratch.kv_cur.ptr,
                    layer.kv_norm.ptr,
                    scratch.kv_cur.ptr,
                    t as i32,
                    head_dim as i32,
                    self.cfg.rms_norm_eps,
                    stream,
                );
                fuego_launch_ds_rope_complex(
                    scratch.kv_cur.ptr,
                    cos_win,
                    sin_win,
                    scratch.pos_ids_dev.ptr as *const i32,
                    t as i32,
                    1,
                    head_dim as i32,
                    self.cfg.qk_rope_head_dim as i32,
                    0,
                    stream,
                );
                fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, (t * head_dim) as i32, stream);
                if t <= win {
                    spark_cuda_memcpy_d2d_async(self.kv_windows[si].ptr, scratch.kv_cur.ptr, t * row_bytes, stream);
                } else {
                    let cutoff = t % win;
                    let tail_start = (t - win) * row_bytes;
                    let part1 = (win - cutoff) * row_bytes;
                    let part2 = cutoff * row_bytes;
                    if part1 > 0 {
                        spark_cuda_memcpy_d2d_async(
                            (self.kv_windows[si].ptr as *mut u8).add(cutoff * row_bytes) as *mut c_void,
                            (scratch.kv_cur.ptr as *const u8).add(tail_start) as *const c_void,
                            part1,
                            stream,
                        );
                    }
                    if part2 > 0 {
                        spark_cuda_memcpy_d2d_async(
                            self.kv_windows[si].ptr,
                            (scratch.kv_cur.ptr as *const u8).add(tail_start + part1) as *const c_void,
                            part2,
                            stream,
                        );
                    }
                }
            }
        }
    }

    /// Append `n_toks` accepted backbone tokens' `main_hidden [n_toks, 15360]` starting at `start_pos`
    /// into all 3 DSpark stages' sliding-window KV caches (exact match to step-by-step DSparkAttention!).
    pub fn append_accepted_kv(
        &mut self,
        main_hidden_ptr: *const c_void,
        n_toks: usize,
        start_pos: usize,
        cos_win: *const f32,
        sin_win: *const f32,
        scratch: &mut DsScratch,
        stream: CudaStream,
    ) {
        if n_toks == 0 {
            return;
        }
        let h_dim = self.cfg.hidden_size;
        let head_dim = self.cfg.head_dim;
        let win = self.cfg.sliding_window;
        let pos_ids: Vec<i32> = (start_pos..start_pos + n_toks).map(|p| p as i32).collect();
        scratch.pos_ids_dev.copy_from_slice(unsafe {
            std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, pos_ids.len() * 4)
        });
        unsafe {
            fuego_launch_ds_fp8_ue8m0_gemm(
                self.main_proj.w.ptr,
                self.main_proj.s.ptr as *const u8,
                main_hidden_ptr,
                self.main_x_buf.ptr,
                self.main_proj.m as i32,
                self.main_proj.k as i32,
                n_toks as i32,
                stream,
            );
            fuego_launch_ds_rmsnorm(
                self.main_x_buf.ptr,
                self.main_norm.ptr,
                self.main_x_buf.ptr,
                n_toks as i32,
                h_dim as i32,
                self.cfg.rms_norm_eps,
                stream,
            );
            let row_bytes = head_dim * 2;
            for (si, layer) in self.layers.iter().enumerate() {
                fuego_launch_ds_fp8_ue8m0_gemm(
                    layer.wkv.w.ptr,
                    layer.wkv.s.ptr as *const u8,
                    self.main_x_buf.ptr,
                    scratch.kv_cur.ptr,
                    layer.wkv.m as i32,
                    layer.wkv.k as i32,
                    n_toks as i32,
                    stream,
                );
                fuego_launch_ds_rmsnorm(
                    scratch.kv_cur.ptr,
                    layer.kv_norm.ptr,
                    scratch.kv_cur.ptr,
                    n_toks as i32,
                    head_dim as i32,
                    self.cfg.rms_norm_eps,
                    stream,
                );
                fuego_launch_ds_rope_complex(
                    scratch.kv_cur.ptr,
                    cos_win,
                    sin_win,
                    scratch.pos_ids_dev.ptr as *const i32,
                    n_toks as i32,
                    1,
                    head_dim as i32,
                    self.cfg.qk_rope_head_dim as i32,
                    0,
                    stream,
                );
                fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, (n_toks * head_dim) as i32, stream);
                for ti in 0..n_toks {
                    let slot = (start_pos + ti) % win;
                    spark_cuda_memcpy_d2d_async(
                        (self.kv_windows[si].ptr as *mut u8).add(slot * row_bytes) as *mut c_void,
                        (scratch.kv_cur.ptr as *const u8).add(ti * row_bytes) as *const c_void,
                        row_bytes,
                        stream,
                    );
                }
            }
        }
    }

    /// Run one DSpark block-diffusion draft step (`block_size = 5`) at `start_pos > 0`:
    /// appends `main_hidden` at `start_pos` into each stage's sliding-window KV cache, runs
    /// `[last_token_id, noise, noise, noise, noise]` through all 3 `mtp` layers, then runs
    /// `lm_head` + sequential rank-256 Markov head bias + confidence head!
    /// Returns `(draft_tokens[block_size], confidences[block_size])`.
    pub fn draft_block_greedy(
        &mut self,
        last_token_id: u32,
        main_hidden_ptr: *const c_void, // [1, 15360] BF16
        start_pos: usize,
        embed_w: &DeviceBuf,
        head_w: &DeviceBuf,
        cos_win: *const f32,
        sin_win: *const f32,
        scratch: &mut DsScratch,
        mut rdma: Option<&mut RdmaGroup>,
        stream: CudaStream,
    ) -> (Vec<u32>, Vec<f32>) {
        let bs = self.cfg.dspark_block_size;
        let h_dim = self.cfg.hidden_size;
        let head_dim = self.cfg.head_dim;
        let rope_dim = self.cfg.qk_rope_head_dim;
        let win = self.cfg.sliding_window;
        let norm_eps = self.cfg.rms_norm_eps;
        let hc_eps = self.cfg.hc_eps;
        let hc_iters = self.cfg.hc_sinkhorn_iters as i32;
        let hc_dim = (self.cfg.hc_mult * h_dim) as i32;
        let group_in = (self.cfg.num_attention_heads / self.cfg.o_groups) * head_dim;
        let softmax_scale = (head_dim as f32).powf(-0.5);

        // 1. Project main_hidden [1, 15360] -> main_x [1, 5120] and embed [last_token, noise x (bs-1)]
        let mut draft_in = vec![self.cfg.dspark_noise_token_id; bs];
        draft_in[0] = last_token_id;
        unsafe {
            fuego_launch_ds_fp8_ue8m0_gemm(
                self.main_proj.w.ptr,
                self.main_proj.s.ptr as *const u8,
                main_hidden_ptr,
                self.main_x_buf.ptr,
                self.main_proj.m as i32,
                self.main_proj.k as i32,
                1,
                stream,
            );
            fuego_launch_ds_rmsnorm(
                self.main_x_buf.ptr,
                self.main_norm.ptr,
                self.main_x_buf.ptr,
                1,
                h_dim as i32,
                norm_eps,
                stream,
            );
            for (ti, &tok) in draft_in.iter().enumerate() {
                spark_cuda_memcpy_d2d_async(
                    (scratch.x_norm.ptr as *mut u8).add(ti * h_dim * 2) as *mut c_void,
                    (embed_w.ptr as *const u8).add((tok as usize) * h_dim * 2) as *const c_void,
                    h_dim * 2,
                    stream,
                );
            }
            fuego_launch_ds_hc_expand(scratch.x_norm.ptr, scratch.h_stream.ptr, bs as i32, h_dim as i32, stream);
        }
        let mut init_pre = vec![0.0f32; bs * self.cfg.hc_mult];
        for ti in 0..bs {
            init_pre[ti * self.cfg.hc_mult] = 1.0;
        }
        scratch.pre_mix.copy_from_slice(unsafe {
            std::slice::from_raw_parts(init_pre.as_ptr() as *const u8, init_pre.len() * 4)
        });

        // Build DSpark topk_idxs matching `model.py:get_dspark_topk_idxs`:
        // [0 .. min(win, start_pos + 1)] U [win .. win + bs]
        let n_hist = win.min(start_pos + 1);
        let topk = n_hist + bs;
        let mut row_idxs = Vec::with_capacity(topk);
        for s in 0..n_hist {
            row_idxs.push(s as i32);
        }
        for s in 0..bs {
            row_idxs.push((win + s) as i32);
        }
        let mut all_idxs = Vec::with_capacity(bs * topk);
        for _ in 0..bs {
            all_idxs.extend_from_slice(&row_idxs);
        }
        scratch.topk_idxs_dev.copy_from_slice(unsafe {
            std::slice::from_raw_parts(all_idxs.as_ptr() as *const u8, all_idxs.len() * 4)
        });

        let main_pos = [start_pos as i32];
        let draft_pos: Vec<i32> = (0..bs).map(|i| (start_pos + 1 + i) as i32).collect();
        let main_pos_dev = upload_i32(&main_pos);
        let draft_pos_dev = upload_i32(&draft_pos);

        // 2. Run 3 DSpark stages (mtp.0..2)
        for si in 0..self.layers.len() {
            let layer = &self.layers[si];
            unsafe {
                // Attention mHC + Q
                fuego_launch_ds_mhc_mix_sinkhorn(
                    scratch.h_stream.ptr,
                    layer.hc_attn_fn.ptr as *const f32,
                    layer.hc_attn_scale.ptr as *const f32,
                    layer.hc_attn_base.ptr as *const f32,
                    scratch.pre_mix_next.ptr as *mut f32,
                    scratch.post_mix.ptr as *mut f32,
                    scratch.comb_mix.ptr as *mut f32,
                    bs as i32,
                    hc_dim,
                    hc_iters,
                    norm_eps,
                    hc_eps,
                    stream,
                );
                fuego_launch_ds_mhc_pre_norm(
                    scratch.h_stream.ptr,
                    scratch.pre_mix.ptr as *const f32,
                    layer.attn_norm.ptr,
                    scratch.x_norm.ptr,
                    bs as i32,
                    h_dim as i32,
                    norm_eps,
                    stream,
                );
                // Append main_x KV into stage's window_kv_cache[start_pos % win]
                fuego_launch_ds_fp8_ue8m0_gemm(
                    layer.wkv.w.ptr,
                    layer.wkv.s.ptr as *const u8,
                    self.main_x_buf.ptr,
                    scratch.kv_cur.ptr,
                    layer.wkv.m as i32,
                    layer.wkv.k as i32,
                    1,
                    stream,
                );
                fuego_launch_ds_rmsnorm(scratch.kv_cur.ptr, layer.kv_norm.ptr, scratch.kv_cur.ptr, 1, head_dim as i32, norm_eps, stream);
                fuego_launch_ds_rope_complex(scratch.kv_cur.ptr, cos_win, sin_win, main_pos_dev.ptr as *const i32, 1, 1, head_dim as i32, rope_dim as i32, 0, stream);
                fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, head_dim as i32, stream);
                spark_cuda_memcpy_d2d_async(
                    (self.kv_windows[si].ptr as *mut u8).add((start_pos % win) * head_dim * 2) as *mut c_void,
                    scratch.kv_cur.ptr,
                    head_dim * 2,
                    stream,
                );

                // Draft Q & KV
                fuego_launch_ds_fp8_ue8m0_gemm(layer.wq_a.w.ptr, layer.wq_a.s.ptr as *const u8, scratch.x_norm.ptr, scratch.qr.ptr, layer.wq_a.m as i32, layer.wq_a.k as i32, bs as i32, stream);
                fuego_launch_ds_rmsnorm(scratch.qr.ptr, layer.q_norm.ptr, scratch.qr.ptr, bs as i32, self.cfg.q_lora_rank as i32, norm_eps, stream);
                fuego_launch_ds_fp8_ue8m0_gemm(layer.wq_b.w.ptr, layer.wq_b.s.ptr as *const u8, scratch.qr.ptr, scratch.q.ptr, layer.wq_b.m as i32, layer.wq_b.k as i32, bs as i32, stream);
                fuego_launch_ds_rope_complex(scratch.q.ptr, cos_win, sin_win, draft_pos_dev.ptr as *const i32, bs as i32, self.layout.n_q_local as i32, head_dim as i32, rope_dim as i32, 0, stream);

                fuego_launch_ds_fp8_ue8m0_gemm(layer.wkv.w.ptr, layer.wkv.s.ptr as *const u8, scratch.x_norm.ptr, scratch.kv_cur.ptr, layer.wkv.m as i32, layer.wkv.k as i32, bs as i32, stream);
                fuego_launch_ds_rmsnorm(scratch.kv_cur.ptr, layer.kv_norm.ptr, scratch.kv_cur.ptr, bs as i32, head_dim as i32, norm_eps, stream);
                fuego_launch_ds_rope_complex(scratch.kv_cur.ptr, cos_win, sin_win, draft_pos_dev.ptr as *const i32, bs as i32, 1, head_dim as i32, rope_dim as i32, 0, stream);
                fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, (bs * head_dim) as i32, stream);

                // Concat [window_kv (win slots), draft_kv (bs slots)]
                spark_cuda_memcpy_d2d_async(scratch.kv_concat.ptr, self.kv_windows[si].ptr, win * head_dim * 2, stream);
                spark_cuda_memcpy_d2d_async((scratch.kv_concat.ptr as *mut u8).add(win * head_dim * 2) as *mut c_void, scratch.kv_cur.ptr, bs * head_dim * 2, stream);

                fuego_launch_ds_sparse_mla_attn(scratch.q.ptr, scratch.kv_concat.ptr, layer.attn_sink.ptr as *const f32, scratch.topk_idxs_dev.ptr as *const i32, scratch.attn_out.ptr, bs as i32, self.layout.n_q_local as i32, topk as i32, softmax_scale, stream);
                fuego_launch_ds_rope_complex(scratch.attn_out.ptr, cos_win, sin_win, draft_pos_dev.ptr as *const i32, bs as i32, self.layout.n_q_local as i32, head_dim as i32, rope_dim as i32, 1, stream);
                fuego_launch_ds_act_quant_fp8_inplace(scratch.attn_out.ptr, (bs * self.layout.n_q_local * head_dim) as i32, stream);
                fuego_launch_ds_grouped_wo_a_fp8(layer.wo_a.w.ptr, layer.wo_a.s.ptr as *const u8, scratch.attn_out.ptr, scratch.wo_a_out.ptr, bs as i32, self.layout.n_o_groups_local as i32, self.cfg.o_lora_rank as i32, group_in as i32, stream);
                fuego_launch_ds_fp8_ue8m0_gemm(layer.wo_b.w.ptr, layer.wo_b.s.ptr as *const u8, scratch.wo_a_out.ptr, scratch.sub_out.ptr, layer.wo_b.m as i32, layer.wo_b.k as i32, bs as i32, stream);
            }
            if let Some(grp) = rdma.as_deref_mut() {
                unsafe { spark_cuda_stream_sync(stream) };
                let mut host = vec![0u16; bs * h_dim];
                unsafe { spark_cuda_memcpy_d2h(host.as_mut_ptr() as *mut c_void, scratch.sub_out.ptr, host.len() * 2) };
                grp.allreduce_bf16(&mut host, 0);
                unsafe { spark_cuda_memcpy_h2d(scratch.sub_out.ptr, host.as_ptr() as *const c_void, host.len() * 2) };
            }
            unsafe {
                fuego_launch_ds_mhc_post_combine(scratch.sub_out.ptr, scratch.h_stream.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream_alt.ptr, bs as i32, h_dim as i32, stream);

                // MoE FFN (128 experts, top-3) + shared expert
                fuego_launch_ds_mhc_mix_sinkhorn(scratch.h_stream_alt.ptr, layer.hc_ffn_fn.ptr as *const f32, layer.hc_ffn_scale.ptr as *const f32, layer.hc_ffn_base.ptr as *const f32, scratch.pre_mix.ptr as *mut f32, scratch.post_mix.ptr as *mut f32, scratch.comb_mix.ptr as *mut f32, bs as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream);
                fuego_launch_ds_mhc_pre_norm(scratch.h_stream_alt.ptr, scratch.pre_mix_next.ptr as *const f32, layer.ffn_norm.ptr, scratch.x_norm.ptr, bs as i32, h_dim as i32, norm_eps, stream);
                fuego_launch_ds_bf16_linear(layer.gate_w.ptr, scratch.x_norm.ptr, scratch.gate_scores.ptr as *mut f32, std::ptr::null_mut(), layer.n_routed_experts as i32, h_dim as i32, bs as i32, 1.0, stream);
                fuego_launch_ds_moe_gate(scratch.gate_scores.ptr as *const f32, layer.gate_bias.ptr as *const f32, scratch.moe_ids.ptr as *mut i32, scratch.moe_weights.ptr as *mut f32, bs as i32, layer.n_routed_experts as i32, layer.top_k as i32, 1.0, self.cfg.routed_scaling_factor, 1, stream);
                fuego_launch_ds_mxfp4_moe(layer.w1_all.ptr as *const u8, layer.s1_all.ptr as *const u8, layer.w3_all.ptr as *const u8, layer.s3_all.ptr as *const u8, layer.w2_all.ptr as *const u8, layer.s2_all.ptr as *const u8, scratch.x_norm.ptr, scratch.moe_ids.ptr as *const i32, scratch.moe_weights.ptr as *const f32, scratch.moe_mid.ptr, scratch.sub_out.ptr, bs as i32, layer.top_k as i32, h_dim as i32, self.layout.inter_local as i32, self.cfg.swiglu_limit, stream);
                fuego_launch_ds_fp8_ue8m0_gemm(layer.sh_w1.w.ptr, layer.sh_w1.s.ptr as *const u8, scratch.x_norm.ptr, scratch.sh_gate.ptr, layer.sh_w1.m as i32, layer.sh_w1.k as i32, bs as i32, stream);
                fuego_launch_ds_fp8_ue8m0_gemm(layer.sh_w3.w.ptr, layer.sh_w3.s.ptr as *const u8, scratch.x_norm.ptr, scratch.sh_up.ptr, layer.sh_w3.m as i32, layer.sh_w3.k as i32, bs as i32, stream);
                fuego_launch_ds_clamped_swiglu(scratch.sh_gate.ptr, scratch.sh_up.ptr, scratch.sh_gate.ptr, (bs * self.layout.inter_local) as i32, self.cfg.swiglu_limit, stream);
                fuego_launch_ds_fp8_ue8m0_gemm(layer.sh_w2.w.ptr, layer.sh_w2.s.ptr as *const u8, scratch.sh_gate.ptr, scratch.shared_out.ptr, layer.sh_w2.m as i32, layer.sh_w2.k as i32, bs as i32, stream);
                fuego_launch_ds_bf16_add_inplace(scratch.sub_out.ptr, scratch.shared_out.ptr, (bs * h_dim) as i32, stream);
            }
            if let Some(grp) = rdma.as_deref_mut() {
                unsafe { spark_cuda_stream_sync(stream) };
                let mut host = vec![0u16; bs * h_dim];
                unsafe { spark_cuda_memcpy_d2h(host.as_mut_ptr() as *mut c_void, scratch.sub_out.ptr, host.len() * 2) };
                grp.allreduce_bf16(&mut host, 0);
                unsafe { spark_cuda_memcpy_h2d(scratch.sub_out.ptr, host.as_ptr() as *const c_void, host.len() * 2) };
            }
            unsafe {
                fuego_launch_ds_mhc_post_combine(scratch.sub_out.ptr, scratch.h_stream_alt.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream.ptr, bs as i32, h_dim as i32, stream);
            }
        }

        // 3. Final collapse + norm + base logits [bs, vocab_local] + sequential rank-256 Markov bias + confidence!
        unsafe {
            fuego_launch_ds_hc_collapse(scratch.h_stream.ptr, scratch.pre_mix.ptr as *const f32, scratch.x_norm.ptr, bs as i32, h_dim as i32, 0, stream);
            fuego_launch_ds_rmsnorm(scratch.x_norm.ptr, self.final_norm.ptr, scratch.sub_out.ptr, bs as i32, h_dim as i32, norm_eps, stream);
            fuego_launch_ds_bf16_linear(head_w.ptr, scratch.sub_out.ptr, self.block_logits.ptr as *mut f32, std::ptr::null_mut(), self.layout.vocab_local as i32, h_dim as i32, bs as i32, 1.0, stream);
            spark_cuda_stream_sync(stream);
        }

        let vl = self.layout.vocab_local;
        let mr = self.cfg.dspark_markov_rank;
        let mut base_logits = vec![0.0f32; bs * vl];
        unsafe { spark_cuda_memcpy_d2h(base_logits.as_mut_ptr() as *mut c_void, self.block_logits.ptr, base_logits.len() * 4) };
        let mut x_coll = vec![0u16; bs * h_dim];
        unsafe { spark_cuda_memcpy_d2h(x_coll.as_mut_ptr() as *mut c_void, scratch.x_norm.ptr, x_coll.len() * 2) };
        let mut conf_w = vec![0u16; h_dim + mr];
        unsafe { spark_cuda_memcpy_d2h(conf_w.as_mut_ptr() as *mut c_void, self.conf_proj.ptr, conf_w.len() * 2) };

        let mut out_tokens = Vec::with_capacity(bs);
        let mut out_confs = Vec::with_capacity(bs);
        let mut prev_tok = last_token_id;
        for step in 0..bs {
            let emb_ptr = unsafe { (self.markov_embed.ptr as *const u8).add((prev_tok as usize) * mr * 2) as *const c_void };
            unsafe {
                fuego_launch_ds_bf16_linear(self.markov_head.ptr, emb_ptr, self.markov_logits.ptr as *mut f32, std::ptr::null_mut(), vl as i32, mr as i32, 1, 1.0, stream);
                spark_cuda_stream_sync(stream);
            }
            let mut m_logits = vec![0.0f32; vl];
            unsafe { spark_cuda_memcpy_d2h(m_logits.as_mut_ptr() as *mut c_void, self.markov_logits.ptr, vl * 4) };
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0usize;
            for v in 0..vl {
                let s = base_logits[step * vl + v] + m_logits[v];
                if s > best_v {
                    best_v = s;
                    best_i = v;
                }
            }
            let local_tok = (self.layout.vocab_start + best_i) as u32;
            let next_tok = if let Some(grp) = rdma.as_deref_mut() {
                grp.allreduce_argmax_f32(local_tok, best_v, 0).0
            } else {
                local_tok
            };
            out_tokens.push(next_tok);

            // Confidence score = dot([x_coll[step], markov_embed[prev_tok]], conf_proj)
            let mut m_emb = vec![0u16; mr];
            unsafe { spark_cuda_memcpy_d2h(m_emb.as_mut_ptr() as *mut c_void, emb_ptr, mr * 2) };
            let mut c_dot = 0.0f32;
            for d in 0..h_dim {
                c_dot += bf16_to_f32(x_coll[step * h_dim + d]) * bf16_to_f32(conf_w[d]);
            }
            for d in 0..mr {
                c_dot += bf16_to_f32(m_emb[d]) * bf16_to_f32(conf_w[h_dim + d]);
            }
            out_confs.push(c_dot);
            prev_tok = next_tok;
        }
        (out_tokens, out_confs)
    }
}
