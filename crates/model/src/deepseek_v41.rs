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

fn upload_f32_as_bf16(raw_f32: &[u8]) -> DeviceBuf {
    let n = raw_f32.len() / 4;
    let mut bf = vec![0u8; n * 2];
    for i in 0..n {
        let f = f32::from_le_bytes([raw_f32[4 * i], raw_f32[4 * i + 1], raw_f32[4 * i + 2], raw_f32[4 * i + 3]]);
        let b = f32_to_bf16(f).to_le_bytes();
        bf[2 * i] = b[0];
        bf[2 * i + 1] = b[1];
    }
    upload_bytes(&bf)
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
    pub wkv: DsFp8Weight,      // [25600, 6144 / tp_size] (col-sharded across TP ranks!)
    pub hash_col_start: usize, // first hash column owned by this rank (0..24)
    pub hash_col_len: usize,   // number of hash columns owned by this rank (24 / tp_size)
    pub qk_w: DeviceBuf,       // [4, 5120] BF16 (pre-multiplied q_weight * k_weight)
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
        let hc_attn_fn = upload_f32_as_bf16(&store.read_bytes(&format!("{}.hc_attn_fn", prefix))?);
        let hc_attn_base = upload_bytes(&store.read_bytes(&format!("{}.hc_attn_base", prefix))?);
        let hc_attn_scale = upload_bytes(&store.read_bytes(&format!("{}.hc_attn_scale", prefix))?);
        let hc_ffn_fn = upload_f32_as_bf16(&store.read_bytes(&format!("{}.hc_ffn_fn", prefix))?);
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

        let engram = if is_backbone && load_engram_nvme && cfg.engram_layer_ids.contains(&layer_id) {
            let engram_idx = cfg.engram_layer_ids.iter().position(|&id| id == layer_id).unwrap();
            let wkv_name = format!("{}.engram.wkv.weight", prefix);
            if store.has(&wkv_name) {
                let n_total_cols = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads; // 24
                let (hash_col_start, hash_col_len, ewkv) = if layout.tp_size > 1 && n_total_cols % layout.tp_size == 0 {
                    let hlen = n_total_cols / layout.tp_size;
                    let hstart = layout.tp_rank * hlen;
                    let w = DsFp8Weight::load_col_shard(
                        store,
                        &format!("{}.engram.wkv", prefix),
                        hstart * cfg.engram_head_dim,
                        hlen * cfg.engram_head_dim,
                    )?;
                    (hstart, hlen, w)
                } else {
                    (0, n_total_cols, DsFp8Weight::load_full(store, &format!("{}.engram.wkv", prefix))?)
                };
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
                let emb_w = format!("{}.engram.embed.weight", prefix);
                let emb_s = format!("{}.engram.embed.scale", prefix);
                let table = if store.has(&emb_w) && store.has(&emb_s) {
                    let cache_rows: usize = std::env::var("FUEGO_ENGRAM_CACHE_ROWS")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(4_194_304); // ~1.07 GB/layer hot unified-RAM Engram cache!
                    Some(EngramNvmeTable::open(store, &emb_w, &emb_s, cfg.engram_head_dim, cache_rows)?)
                } else {
                    None
                };
                Some(DsEngramLayerGpu {
                    engram_idx,
                    wkv: ewkv,
                    hash_col_start,
                    hash_col_len,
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
    pub last_topk_gpu_len: usize,
    pub l20_candidates: Vec<bool>, // [T * cmp_len]
    pub l20_cmp_len: usize,
    pub tree_stage_owners: Vec<usize>, // for Tree-DSpark: tree node index that produced staging slot k
    pub tree_base_cmp_len: usize,
}

/// Tree metadata for exact Markov-Branching Tree-DSpark verification (`T <= 8`, zero cross-branch leakage).
pub struct DsTreeMeta {
    pub parents: Vec<i32>,
    pub depths: Vec<usize>,
    pub pos_ids: Vec<i32>,
    pub anc_mask: Vec<u16>,
    pub max_depth: usize,
    pub is_linear: bool,
}

impl DsTreeMeta {
    pub fn new(parents: &[i32], start_pos: usize) -> Self {
        let t = parents.len();
        let mut depths = vec![0usize; t];
        let mut pos_ids = vec![0i32; t];
        let mut anc_mask = vec![0u16; t];
        let mut max_depth = 0usize;
        let mut is_linear = true;
        for i in 0..t {
            let p = parents[i];
            if i == 0 {
                if p != -1 { is_linear = false; }
                depths[0] = 0;
                anc_mask[0] = 1u16;
            } else {
                if p != (i as i32 - 1) { is_linear = false; }
                let pu = p as usize;
                depths[i] = depths[pu] + 1;
                anc_mask[i] = anc_mask[pu] | (1u16 << i);
                if depths[i] > max_depth { max_depth = depths[i]; }
            }
            pos_ids[i] = (start_pos + depths[i]) as i32;
        }
        Self { parents: parents.to_vec(), depths, pos_ids, anc_mask, max_depth, is_linear }
    }
}

/// Reusable GPU scratch buffers for a DS1214 forward pass (up to `max_t` tokens per call).
pub struct DsScratch {
    pub max_t: usize,
    pub h_stream: DeviceBuf,       // [max_t, 4, 5120] BF16
    pub h_stream_alt: DeviceBuf,   // [max_t, 4, 5120] BF16
    pub x_norm: DeviceBuf,         // [max_t, 5120] BF16
    pub x_norm_f16: DeviceBuf,     // [max_t, 5120] FP16 (dual-written by pre_norm -> kills 160 bf16_to_f16 launches/step!)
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
    pub topk_idxs_dev: DeviceBuf,      // [max_t, window + index_topk] i32
    pub pos_ids_dev: DeviceBuf,        // [max_t] i32
    pub latent_pos_ids_dev: DeviceBuf, // [max_t] i32 (zero cudaMalloc in hot loop!)
    pub gate_scores: DeviceBuf,        // [max_t, 384] F32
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
    pub idx_scores: DeviceBuf,        // [max_t, max_seq] F32
    pub idx_scores_bf16: DeviceBuf,   // [max_t, max_seq] BF16
    pub last_cmp_topk_dev: DeviceBuf, // [max_t, index_topk] i32
    pub logits_local: DeviceBuf,   // [vocab_local] F32
    pub argmax_id: DeviceBuf,      // [1] i32
    pub argmax_val: DeviceBuf,     // [1] F32
    pub engram_w_tmp: DeviceBuf,   // [max_t * 24, 256] u8
    pub engram_s_tmp: DeviceBuf,   // [max_t * 24, 8] u8
    pub engram_emb: DeviceBuf,     // [max_t, 6144] BF16
    pub engram_kv: DeviceBuf,      // [max_t, 25600] BF16
    pub main_hiddens: DeviceBuf,   // [max_t, 3 * 5120] BF16 (captured at DSpark target layers [37,38,39])
    pub main_h_tmp: DeviceBuf,     // [max_t, 5120] BF16
    pub step_meta_dev: DeviceBuf,  // [8] i32: [start_pos, win_topk, cmp_len_r2, cmp_len_r1, dspark_pos, dspark_nhist, 0, 0]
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
            x_norm_f16: DeviceBuf::alloc_zeroed(max_t * h * 2),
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
            latent_pos_ids_dev: DeviceBuf::alloc_zeroed(max_t * 4),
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
            idx_scores_bf16: DeviceBuf::alloc_zeroed(max_t * max_seq.max(256) * 2),
            last_cmp_topk_dev: DeviceBuf::alloc_zeroed(max_t * cfg.index_topk * 4),
            logits_local: DeviceBuf::alloc_zeroed(12 * layout.vocab_local * 4),
            argmax_id: DeviceBuf::alloc_zeroed(16 * 4),
            argmax_val: DeviceBuf::alloc_zeroed(16 * 4),
            engram_w_tmp: DeviceBuf::alloc_zeroed(max_t * 24 * cfg.engram_head_dim),
            engram_s_tmp: DeviceBuf::alloc_zeroed(max_t * 24 * (cfg.engram_head_dim / 32)),
            engram_emb: DeviceBuf::alloc_zeroed(max_t * 24 * cfg.engram_head_dim * 2),
            engram_kv: DeviceBuf::alloc_zeroed(max_t * (cfg.hc_mult + 1) * h * 2),
            main_hiddens: DeviceBuf::alloc_zeroed(max_t * cfg.dspark_target_layer_ids.len().max(3) * h * 2),
            main_h_tmp: DeviceBuf::alloc_zeroed(max_t * h * 2),
            step_meta_dev: DeviceBuf::alloc_zeroed(64),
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
    pub pf_stream: CudaStream,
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
    pub engram_host_rank: Option<usize>,
    pub rdma: Option<RdmaGroup>,
    pub profile_enabled: bool,
    pub prof_calls: usize,
    pub prof_us: [f64; 12], // 0:mhc_a 1:qkv 2:comp 3:idx 4:mla 5:wo 6:rdma_a 7:mhc_f 8:moe 9:shared 10:rdma_f 11:other
    pub attn_graphs: Vec<Vec<Option<CudaGraphExec>>>,      // [t_idx 0..12][layer_idx] for ALL T=1..12!
    pub tree_attn_graphs: Vec<Vec<Option<CudaGraphExec>>>, // [t_idx 0..12][layer_idx] for Tree-DSpark T=1..12!
    pub ffn_graphs: Vec<Vec<Option<CudaGraphExec>>>,       // [t_idx 0..12][layer_idx] for ALL T=1..12!
    pub ffn_warmed: [bool; 12],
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
        mut rdma: Option<RdmaGroup>,
    ) -> Result<Self, String> {
        let cfg = DeepSeekV41TextConfig::load(model_dir)?;
        let layout = Ds1214TpLayout::new(&cfg, tp_rank, tp_size);
        let store = SafetensorsStore::open(model_dir)?;

        let mut stream: CudaStream = std::ptr::null_mut();
        assert_eq!(unsafe { spark_cuda_stream_create(&mut stream) }, 0);
        let mut pf_stream: CudaStream = std::ptr::null_mut();
        assert_eq!(unsafe { spark_cuda_stream_create(&mut pf_stream) }, 0);

        if let Some(ref grp) = rdma {
            crate::tp::register_rdma_group_uma(grp);
        }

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
                window_kv: DeviceBuf::alloc_zeroed((cfg.sliding_window + 12) * cfg.head_dim * 2),
                compress_kv: if lw.is_kv_source {
                    Some(DeviceBuf::alloc_zeroed((max_seq / ratio.max(1) + 16) * cfg.head_dim * 2))
                } else {
                    None
                },
                index_k: if lw.is_kv_source {
                    Some(DeviceBuf::alloc_zeroed((max_seq / ratio.max(1) + 16) * cfg.index_head_dim * 2))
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

        let has_local_table = layers.iter().any(|l| l.engram.as_ref().and_then(|e| e.table.as_ref()).is_some());
        let engram_host_rank = if !load_engram_nvme {
            None
        } else if tp_size > 1 {
            if let Some(ref mut grp) = rdma {
                let (hr, hv) = grp.allreduce_argmax_f32(tp_rank as u32, if has_local_table { 1.0 } else { 0.0 }, 0);
                if hv > 0.5 { Some(hr as usize) } else { None }
            } else if has_local_table {
                Some(tp_rank)
            } else {
                None
            }
        } else if has_local_table {
            Some(0)
        } else {
            None
        };

        Ok(Self {
            cfg,
            layout,
            max_seq,
            stream,
            pf_stream,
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
            engram_host_rank,
            rdma,
            profile_enabled: std::env::var("FUEGO_DS_PROFILE").map(|v| v == "1").unwrap_or(false),
            prof_calls: 0,
            prof_us: [0.0; 12],
            attn_graphs: (0..12).map(|_| vec![None; layer_ids.len()]).collect(),
            tree_attn_graphs: (0..12).map(|_| vec![None; layer_ids.len()]).collect(),
            ffn_graphs: (0..12).map(|_| vec![None; layer_ids.len()]).collect(),
            ffn_warmed: [false; 12],
        })
    }

    pub fn reset_profile(&mut self) {
        self.prof_calls = 0;
        self.prof_us = [0.0; 12];
    }

    pub fn print_profile(&self, label: &str) {
        if !self.profile_enabled || self.prof_calls == 0 {
            return;
        }
        let n = self.prof_calls as f64;
        let names = [
            "mhc_attn", "qkv_proj", "comp", "indexer", "mla_attn", "wo_proj",
            "rdma_attn", "mhc_ffn", "moe_rt", "shared", "rdma_ffn", "other",
        ];
        let tot: f64 = self.prof_us.iter().sum::<f64>() / n;
        let mut parts = Vec::new();
        for (i, &name) in names.iter().enumerate() {
            let ms = (self.prof_us[i] / n) * 1e-3;
            if ms >= 0.01 {
                parts.push(format!("{}={:.2}ms", name, ms));
            }
        }
        println!("[PROFILE {} ({} calls, sum={:.2}ms/call)] {}", label, self.prof_calls, tot * 1e-3, parts.join(" | "));
    }

    fn allreduce_bf16_inplace(&mut self, buf_ptr: *mut c_void, n_elems: usize) {
        self.allreduce_bf16_inplace_slot(buf_ptr, n_elems, 0);
    }

    fn allreduce_bf16_inplace_slot(&mut self, buf_ptr: *mut c_void, n_elems: usize, slot: usize) {
        if self.layout.tp_size <= 1 || n_elems == 0 {
            return;
        }
        let stream = self.stream;
        if self.layout.tp_size == 4 {
            let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
            if n_elems >= 64 * 5120 {
                // Zero-copy GPU-UMA Bandwidth-Optimal Ring Reduce-Scatter + AllGather (kills 420 MB CPU copy at 4k!)
                crate::tp::uma_allreduce_4_ring_bw_inplace(rdma, buf_ptr, n_elems, stream);
            } else {
                // Zero-copy GPU-UMA 1-Hop Switch / 2-Hop Ring exchange + GPU BF16 sum (kills D2H+H2D on Decode!)
                let (rx1, rx2, rx3) = crate::tp::uma_allreduce_4_exchange(rdma, buf_ptr, slot, n_elems, stream);
                unsafe {
                    fuego_launch_ds_bf16_add4_inplace(buf_ptr, rx1, rx2, rx3, n_elems as i32, stream);
                }
            }
            return;
        }
        let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
        unsafe { spark_cuda_stream_sync(stream) };
        if self.scratch.rdma_scratch.len() < n_elems {
            self.scratch.rdma_scratch.resize(n_elems, 0);
        }
        let host = &mut self.scratch.rdma_scratch[..n_elems];
        unsafe {
            spark_cuda_memcpy_d2h(host.as_mut_ptr() as *mut c_void, buf_ptr, n_elems * 2);
        }
        const MAX_CHUNK_ELEMS: usize = 2 * 1024 * 1024;
        let mut off = 0usize;
        while off < n_elems {
            let end = (off + MAX_CHUNK_ELEMS).min(n_elems);
            rdma.allreduce_bf16(&mut host[off..end], slot);
            off = end;
        }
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
        self.forward_single_layer_inner(idx, t, start_pos, shared, None);
    }

    fn forward_single_layer_inner(
        &mut self,
        idx: usize,
        t: usize,
        start_pos: usize,
        shared: &mut DsSharedAttnState,
        tree: Option<&DsTreeMeta>,
    ) {
        let is_tree = tree.map(|m| !m.is_linear).unwrap_or(false);
        let h_dim = self.cfg.hidden_size;
        let head_dim = self.cfg.head_dim;
        let rope_dim = self.cfg.qk_rope_head_dim;
        let win = self.cfg.sliding_window;
        let norm_eps = self.cfg.rms_norm_eps;
        let hc_eps = self.cfg.hc_eps;
        let hc_iters = self.cfg.hc_sinkhorn_iters as i32;
        let hc_dim = (self.cfg.hc_mult * h_dim) as i32;
        let stream = self.stream;

        let compress_ratio = self.layers[idx].compress_ratio;
        let is_kv_source = self.layers[idx].is_kv_source;
        let is_index_source = self.layers[idx].is_index_source;
        let layer_id = self.layers[idx].layer_id;
        let prof = self.profile_enabled;
        let mut t_mark = if prof {
            unsafe { spark_cuda_stream_sync(stream); }
            Some(std::time::Instant::now())
        } else {
            None
        };
        macro_rules! prof_lap {
            ($bucket:expr) => {
                if let Some(ref mut tm) = t_mark {
                    unsafe { spark_cuda_stream_sync(stream); }
                    let now = std::time::Instant::now();
                    self.prof_us[$bucket] += now.duration_since(*tm).as_secs_f64() * 1e6;
                    *tm = now;
                }
            };
        }

        // --- 1. Attention sublayer: full CUDA Graph fast path for 36/40 non-kv-source layers across ALL T=1..8! ---
        // Supports BOTH Linear (attn_graphs) AND Markov-Branching Tree-DSpark (tree_attn_graphs, zero CPU sync!)
        let end_pos_fast = start_pos + t;
        let cmp_len_fast = if compress_ratio > 0 { end_pos_fast / compress_ratio } else { 0 };
        let short_ctx_fast = compress_ratio == 0 || cmp_len_fast <= self.cfg.index_topk;
        let t_slot = if t >= 1 && t <= 12 { Some(t - 1) } else { None };
        let use_linear_attn_graph = !is_tree
            && !self.profile_enabled
            && self.layout.tp_size == 4
            && self.rdma.is_some()
            && !is_kv_source
            && short_ctx_fast
            && start_pos > 0
            && t_slot.map(|ts| self.ffn_warmed[ts]).unwrap_or(false);
        let use_tree_attn_graph = is_tree
            && !self.profile_enabled
            && self.layout.tp_size == 4
            && self.rdma.is_some()
            && !is_kv_source
            && !(is_index_source && !short_ctx_fast)
            && start_pos > 0
            && t_slot.map(|ts| self.ffn_warmed[ts]).unwrap_or(false);
        let use_attn_graph = use_linear_attn_graph || use_tree_attn_graph;

        let mut attn_staged_in_graph = false;
        if use_attn_graph {
            let ts = t_slot.unwrap();
            let existing_a = if use_tree_attn_graph {
                self.tree_attn_graphs[ts][idx]
            } else {
                self.attn_graphs[ts][idx]
            };
            if let Some(exec) = existing_a {
                unsafe {
                    assert_eq!(spark_cuda_graph_launch(exec, stream), 0);
                    spark_cuda_stream_sync(stream);
                }
            } else {
                let softmax_scale = (head_dim as f32).powf(-0.5);
                let group_in = (self.cfg.num_attention_heads / self.cfg.o_groups) * head_dim;
                let (cos_p, sin_p) = if compress_ratio > 0 {
                    (self.cos_cmp.ptr as *const f32, self.sin_cmp.ptr as *const f32)
                } else {
                    (self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32)
                };
                let max_total_topk = win + if compress_ratio > 0 { self.cfg.index_topk } else { 0 };
                let kv_cmp_ptr = if compress_ratio > 0 { shared.compress_kv_ptr } else { std::ptr::null() };
                unsafe {
                    assert_eq!(spark_cuda_graph_begin(stream), 0);
                    let layer = &self.layers[idx];
                    let kv_st = &self.kv_states[idx];
                    fuego_launch_ds_mhc_mix_sinkhorn_bf16(
                        self.scratch.h_stream.ptr, layer.hc_attn_fn.ptr,
                        layer.hc_attn_scale.ptr as *const f32, layer.hc_attn_base.ptr as *const f32,
                        self.scratch.pre_mix_next.ptr as *mut f32, self.scratch.post_mix.ptr as *mut f32,
                        self.scratch.comb_mix.ptr as *mut f32,
                        t as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream,
                    );
                    fuego_launch_ds_mhc_pre_norm_dual(
                        self.scratch.h_stream.ptr, self.scratch.pre_mix.ptr as *const f32,
                        layer.attn_norm.ptr, self.scratch.x_norm.ptr, self.scratch.x_norm_f16.ptr,
                        t as i32, h_dim as i32, norm_eps, stream,
                    );
                    fuego_launch_ds_fp8_ue8m0_fused_qkv_a_f16in(
                        layer.wq_a.w.ptr, layer.wq_a.s.ptr as *const u8,
                        layer.wkv.w.ptr, layer.wkv.s.ptr as *const u8,
                        self.scratch.x_norm_f16.ptr, self.scratch.qr.ptr, self.scratch.kv_cur.ptr,
                        layer.wq_a.m as i32, layer.wkv.m as i32, layer.wq_a.k as i32, t as i32, stream,
                    );
                    fuego_launch_ds_rmsnorm_f16out(
                        self.scratch.qr.ptr, layer.q_norm.ptr, self.scratch.qr.ptr,
                        t as i32, self.cfg.q_lora_rank as i32, norm_eps, stream,
                    );
                    fuego_launch_ds_fp8_ue8m0_gemm_f16in(
                        layer.wq_b.w.ptr, layer.wq_b.s.ptr as *const u8,
                        self.scratch.qr.ptr, self.scratch.q.ptr,
                        layer.wq_b.m as i32, layer.wq_b.k as i32, t as i32, stream,
                    );
                    fuego_launch_ds_rope_complex(
                        self.scratch.q.ptr, cos_p, sin_p, self.scratch.pos_ids_dev.ptr as *const i32,
                        t as i32, self.layout.n_q_local as i32, head_dim as i32, rope_dim as i32, 0, stream,
                    );
                    fuego_launch_ds_rmsnorm(
                        self.scratch.kv_cur.ptr, layer.kv_norm.ptr, self.scratch.kv_cur.ptr,
                        t as i32, head_dim as i32, norm_eps, stream,
                    );
                    fuego_launch_ds_rope_complex(
                        self.scratch.kv_cur.ptr, cos_p, sin_p, self.scratch.pos_ids_dev.ptr as *const i32,
                        t as i32, 1, head_dim as i32, rope_dim as i32, 0, stream,
                    );
                    fuego_launch_ds_act_quant_fp8_inplace(self.scratch.kv_cur.ptr, (t * head_dim) as i32, stream);
                    if use_tree_attn_graph {
                        fuego_launch_ds_tree_stage_window_kv(
                            self.scratch.kv_cur.ptr, kv_st.window_kv.ptr,
                            t as i32, win as i32, head_dim as i32, stream,
                        );
                        fuego_launch_ds_sparse_mla_attn_dual_fused_meta(
                            self.scratch.q.ptr, kv_st.window_kv.ptr, kv_cmp_ptr,
                            layer.attn_sink.ptr as *const f32,
                            self.scratch.topk_idxs_dev.ptr as *const i32,
                            cos_p, sin_p, self.scratch.pos_ids_dev.ptr as *const i32,
                            self.scratch.step_meta_dev.ptr as *const i32,
                            self.scratch.attn_out.ptr,
                            t as i32, self.layout.n_q_local as i32, (win + 8) as i32,
                            compress_ratio as i32, rope_dim as i32, softmax_scale, stream,
                        );
                    } else {
                        fuego_launch_ds_scatter_window_kv_meta(
                            self.scratch.kv_cur.ptr, kv_st.window_kv.ptr,
                            self.scratch.step_meta_dev.ptr as *const i32,
                            t as i32, win as i32, head_dim as i32, stream,
                        );
                        fuego_launch_ds_fill_short_topk_idxs_meta(
                            self.scratch.topk_idxs_dev.ptr as *mut i32,
                            self.scratch.step_meta_dev.ptr as *const i32,
                            t as i32, win as i32, compress_ratio as i32, max_total_topk as i32, stream,
                        );
                        fuego_launch_ds_sparse_mla_attn_dual_fused_meta(
                            self.scratch.q.ptr, kv_st.window_kv.ptr, kv_cmp_ptr,
                            layer.attn_sink.ptr as *const f32,
                            self.scratch.topk_idxs_dev.ptr as *const i32,
                            cos_p, sin_p, self.scratch.pos_ids_dev.ptr as *const i32,
                            self.scratch.step_meta_dev.ptr as *const i32,
                            self.scratch.attn_out.ptr,
                            t as i32, self.layout.n_q_local as i32, win as i32,
                            compress_ratio as i32, rope_dim as i32, softmax_scale, stream,
                        );
                    }
                    fuego_launch_ds_grouped_wo_a_fp8_f16out(
                        layer.wo_a.w.ptr, layer.wo_a.s.ptr as *const u8,
                        self.scratch.attn_out.ptr, self.scratch.wo_a_out.ptr,
                        t as i32, self.layout.n_o_groups_local as i32,
                        self.cfg.o_lora_rank as i32, group_in as i32, stream,
                    );
                    fuego_launch_ds_fp8_ue8m0_gemm_f16in(
                        layer.wo_b.w.ptr, layer.wo_b.s.ptr as *const u8,
                        self.scratch.wo_a_out.ptr, self.scratch.sub_out.ptr,
                        layer.wo_b.m as i32, layer.wo_b.k as i32, t as i32, stream,
                    );
                    crate::tp::uma_stage_2hop_async(
                        self.rdma.as_ref().unwrap(),
                        self.scratch.sub_out.ptr,
                        0,
                        (t * h_dim) as i32,
                        stream,
                    );
                    let mut exec: CudaGraphExec = std::ptr::null_mut();
                    assert_eq!(spark_cuda_graph_end_instantiate(stream, &mut exec), 0);
                    assert_eq!(spark_cuda_graph_launch(exec, stream), 0);
                    spark_cuda_stream_sync(stream);
                    if use_tree_attn_graph {
                        self.tree_attn_graphs[ts][idx] = Some(exec);
                    } else {
                        self.attn_graphs[ts][idx] = Some(exec);
                    }
                }
            }
            attn_staged_in_graph = true;
        }

        // Eager Attention path (prefill, warmup, kv_source/index_source layers, or profiling)
        if !attn_staged_in_graph {
        {
            let layer = &self.layers[idx];
            unsafe {
            fuego_launch_ds_mhc_mix_sinkhorn_bf16(
                self.scratch.h_stream.ptr,
                layer.hc_attn_fn.ptr,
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
            }
        }
        prof_lap!(0);
        {
            let layer = &self.layers[idx];
            let kv_st = &self.kv_states[idx];
            unsafe {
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
            if is_tree {
                // Tree-DSpark: stage all T tree nodes into non-destructive slots [win .. win + t]
                spark_cuda_memcpy_d2d_async(
                    (kv_st.window_kv.ptr as *mut u8).add(win * row_bytes) as *mut c_void,
                    self.scratch.kv_cur.ptr,
                    t * row_bytes,
                    stream,
                );
            } else if start_pos == 0 {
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
            } else {
                // 1-kernel GPU scatter for ANY start_pos > 0 and ANY t (kills 170,720 host cudaMemcpyAsync calls at 4k!)
                fuego_launch_ds_scatter_window_kv_linear(
                    self.scratch.kv_cur.ptr,
                    kv_st.window_kv.ptr,
                    start_pos as i32,
                    t as i32,
                    win as i32,
                    head_dim as i32,
                    stream,
                );
            }
            }
        }
        prof_lap!(1);

        // Fast GPU-only path when no long-context Indexer top-K selection is needed!
        let win_kv_slots = if is_tree { win + 8 } else if start_pos == 0 { t } else { win };
        let win_topk = if let Some(tm) = tree.filter(|m| !m.is_linear) {
            (start_pos + tm.max_depth + 1).min(win)
        } else {
            (start_pos + t).min(win)
        };
        let end_pos = start_pos + t;
        let mut cmp_len = if compress_ratio > 0 {
            if is_tree {
                if is_kv_source { start_pos / compress_ratio } else { shared.tree_base_cmp_len + shared.tree_stage_owners.len() }
            } else {
                end_pos / compress_ratio
            }
        } else {
            0
        };
        let short_ctx_gpu = !is_tree && (compress_ratio == 0 || cmp_len <= self.cfg.index_topk);

        let mut total_topk = win_topk;
        if compress_ratio > 0 {
            let mut n_new_latents = 0usize;
            let mut tree_latent_pos: Vec<i32> = Vec::new();

            if is_kv_source {
                let layer = &self.layers[idx];
                let kv_st = &self.kv_states[idx];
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
                        if let Some(tm) = tree.filter(|m| !m.is_linear) {
                            shared.tree_base_cmp_len = start_pos;
                            shared.tree_stage_owners = (0..t).collect();
                            tree_latent_pos = tm.pos_ids.clone();
                            cmp_len = start_pos + n_new_latents;
                        }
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
                        if let Some(tm) = tree.filter(|m| !m.is_linear) {
                            // Tree-DSpark non-destructive ratio-2 pooling using scratch rows [t, t+1] (st_kv untouched!)
                            let mut stage_owners: Vec<usize> = Vec::with_capacity(t);
                            let tmp_kv_0 = (self.scratch.comp_kv_f32.ptr as *mut u8).add(t * f32_row) as *mut c_void;
                            let tmp_kv_1 = (self.scratch.comp_kv_f32.ptr as *mut u8).add((t + 1) * f32_row) as *mut c_void;
                            let tmp_sc_0 = (self.scratch.comp_sc_f32.ptr as *mut u8).add(t * f32_row) as *mut c_void;
                            let tmp_sc_1 = (self.scratch.comp_sc_f32.ptr as *mut u8).add((t + 1) * f32_row) as *mut c_void;
                            for ti in 0..t {
                                let p = tm.pos_ids[ti] as usize;
                                if (p + 1) % compress_ratio == 0 {
                                    let (ev_kv, ev_sc) = if ti == 0 {
                                        (st_kv.ptr as *const c_void, st_sc.ptr as *const c_void)
                                    } else {
                                        let pi = tm.parents[ti] as usize;
                                        (
                                            (self.scratch.comp_kv_f32.ptr as *const u8).add(pi * f32_row) as *const c_void,
                                            (self.scratch.comp_sc_f32.ptr as *const u8).add(pi * f32_row) as *const c_void,
                                        )
                                    };
                                    spark_cuda_memcpy_d2d_async(tmp_kv_0, ev_kv, f32_row, stream);
                                    spark_cuda_memcpy_d2d_async(tmp_kv_1, (self.scratch.comp_kv_f32.ptr as *const u8).add(ti * f32_row) as *const c_void, f32_row, stream);
                                    spark_cuda_memcpy_d2d_async(tmp_sc_0, ev_sc, f32_row, stream);
                                    spark_cuda_memcpy_d2d_async(tmp_sc_1, (self.scratch.comp_sc_f32.ptr as *const u8).add(ti * f32_row) as *const c_void, f32_row, stream);
                                    fuego_launch_ds_compressor_pool2(
                                        tmp_kv_0 as *const f32,
                                        tmp_sc_0 as *const f32,
                                        (self.scratch.comp_latent.ptr as *mut u8).add(n_new_latents * head_dim * 2) as *mut c_void,
                                        1,
                                        head_dim as i32,
                                        stream,
                                    );
                                    stage_owners.push(ti);
                                    tree_latent_pos.push(p as i32);
                                    n_new_latents += 1;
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
                            shared.tree_base_cmp_len = start_pos / compress_ratio;
                            shared.tree_stage_owners = stage_owners;
                            cmp_len = shared.tree_base_cmp_len + n_new_latents;
                        } else if start_pos == 0 {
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
                            }
                        } else {
                            // O(1)-launch batched ratio-2 pooling for ANY start_pos > 0 and ANY t (kills 12,804 launches at 4k!)
                            let mut cur_off = 0usize;
                            if start_pos % 2 == 1 {
                                spark_cuda_memcpy_d2d_async(
                                    (st_kv.ptr as *mut u8).add(f32_row) as *mut c_void,
                                    self.scratch.comp_kv_f32.ptr,
                                    f32_row,
                                    stream,
                                );
                                spark_cuda_memcpy_d2d_async(
                                    (st_sc.ptr as *mut u8).add(f32_row) as *mut c_void,
                                    self.scratch.comp_sc_f32.ptr,
                                    f32_row,
                                    stream,
                                );
                                fuego_launch_ds_compressor_pool2(
                                    st_kv.ptr as *const f32,
                                    st_sc.ptr as *const f32,
                                    self.scratch.comp_latent.ptr,
                                    1,
                                    head_dim as i32,
                                    stream,
                                );
                                n_new_latents = 1;
                                cur_off = 1;
                            }
                            let rem_t = t - cur_off;
                            let n_pairs = rem_t / 2;
                            if n_pairs > 0 {
                                fuego_launch_ds_compressor_pool2(
                                    (self.scratch.comp_kv_f32.ptr as *const u8).add(cur_off * f32_row) as *const f32,
                                    (self.scratch.comp_sc_f32.ptr as *const u8).add(cur_off * f32_row) as *const f32,
                                    (self.scratch.comp_latent.ptr as *mut u8).add(n_new_latents * head_dim * 2) as *mut c_void,
                                    n_pairs as i32,
                                    head_dim as i32,
                                    stream,
                                );
                                n_new_latents += n_pairs;
                            }
                            if rem_t % 2 == 1 {
                                let last_i = t - 1;
                                spark_cuda_memcpy_d2d_async(
                                    st_kv.ptr,
                                    (self.scratch.comp_kv_f32.ptr as *const u8).add(last_i * f32_row) as *const c_void,
                                    f32_row,
                                    stream,
                                );
                                spark_cuda_memcpy_d2d_async(
                                    st_sc.ptr,
                                    (self.scratch.comp_sc_f32.ptr as *const u8).add(last_i * f32_row) as *const c_void,
                                    f32_row,
                                    stream,
                                );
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
            prof_lap!(2);

            // Compute latent_pos_ids directly on GPU (or upload tree latent_pos for Tree-DSpark!)
            if is_kv_source && n_new_latents > 0 {
                if is_tree {
                    unsafe {
                        spark_cuda_stream_sync(stream);
                        spark_cuda_memcpy_h2d(
                            self.scratch.latent_pos_ids_dev.ptr,
                            tree_latent_pos.as_ptr() as *const c_void,
                            tree_latent_pos.len() * 4,
                        );
                    }
                } else {
                    unsafe {
                        fuego_launch_ds_fill_latent_pos(
                            self.scratch.latent_pos_ids_dev.ptr as *mut i32,
                            start_pos as i32,
                            n_new_latents as i32,
                            compress_ratio as i32,
                            stream,
                        );
                    }
                }
            }

            // Indexer runs BEFORE RoPE/FP4 overwrite of `comp_latent`!
            let mut cmp_idxs_opt: Option<(Vec<i32>, usize)> = None;
        let mut gpu_topk_filled = false;
            if is_index_source {
                if cmp_len > 0 {
                    {
                        let layer = &self.layers[idx];
                        let kv_st = &self.kv_states[idx];
                        let idxr = layer.indexer.as_ref().unwrap();
                        let cos_p = self.cos_cmp.ptr as *const f32;
                        let sin_p = self.sin_cmp.ptr as *const f32;
                        unsafe {
                            if idxr.owns_k {
                                let ik_cache = kv_st.index_k.as_ref().unwrap();
                                shared.index_k_ptr = ik_cache.ptr;
                                if n_new_latents > 0 {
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
                                        self.scratch.latent_pos_ids_dev.ptr as *const i32,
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
                                }
                            }
                        }
                    }

                    if let Some(tm) = tree.filter(|m| !m.is_linear) {
                        let base_cmp = shared.tree_base_cmp_len;
                        let n_stage = shared.tree_stage_owners.len();
                        let cmp_topk_len = self.cfg.index_topk.min(cmp_len);
                        if cmp_len <= self.cfg.index_topk {
                            let mut out_idxs = vec![-1i32; t * cmp_topk_len];
                            for qi in 0..t {
                                let mut col = 0;
                                for j in 0..base_cmp {
                                    out_idxs[qi * cmp_topk_len + col] = (j + win_kv_slots) as i32;
                                    col += 1;
                                }
                                for (k, &owner) in shared.tree_stage_owners.iter().enumerate() {
                                    if (tm.anc_mask[qi] & (1u16 << owner)) != 0 && col < cmp_topk_len {
                                        out_idxs[qi * cmp_topk_len + col] = (base_cmp + k + win_kv_slots) as i32;
                                        col += 1;
                                    }
                                }
                            }
                            shared.last_topk_idxs = out_idxs.clone();
                            shared.last_topk_len = cmp_topk_len;
                            shared.last_topk_gpu_len = 0;
                            cmp_idxs_opt = Some((out_idxs, cmp_topk_len));
                        } else {
                            {
                                let layer = &self.layers[idx];
                                let idxr = layer.indexer.as_ref().unwrap();
                                let cos_p = self.cos_cmp.ptr as *const f32;
                                let sin_p = self.sin_cmp.ptr as *const f32;
                                unsafe {
                                    fuego_launch_ds_fp8_ue8m0_gemm(idxr.wq_b.w.ptr, idxr.wq_b.s.ptr as *const u8, self.scratch.qr.ptr, self.scratch.idx_q.ptr, idxr.wq_b.m as i32, idxr.wq_b.k as i32, t as i32, stream);
                                    fuego_launch_ds_rope_complex(self.scratch.idx_q.ptr, cos_p, sin_p, self.scratch.pos_ids_dev.ptr as *const i32, t as i32, idxr.n_local_heads as i32, self.cfg.index_head_dim as i32, rope_dim as i32, 0, stream);
                                    fuego_launch_ds_act_quant_fp4_inplace(self.scratch.idx_q.ptr, (t * idxr.n_local_heads * self.cfg.index_head_dim) as i32, 32, 0, stream);
                                    let w_scale = (self.cfg.index_head_dim as f32).powf(-0.5) * (self.cfg.index_n_heads as f32).powf(-0.5);
                                    fuego_launch_ds_bf16_linear(idxr.weights_proj.ptr, self.scratch.x_norm.ptr, self.scratch.idx_w.ptr as *mut f32, std::ptr::null_mut(), idxr.n_local_heads as i32, h_dim as i32, t as i32, w_scale, stream);
                                    fuego_launch_ds_indexer_score(self.scratch.idx_q.ptr, shared.index_k_ptr, self.scratch.idx_w.ptr as *const f32, self.scratch.idx_scores.ptr as *mut f32, t as i32, idxr.n_local_heads as i32, cmp_len as i32, stream);
                                    spark_cuda_stream_sync(stream);
                                }
                            }
                            let mut scores = vec![0.0f32; t * cmp_len];
                            unsafe {
                                spark_cuda_memcpy_d2h(scores.as_mut_ptr() as *mut c_void, self.scratch.idx_scores.ptr, scores.len() * 4);
                            }
                            if self.layout.tp_size > 1 {
                                let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
                                let mut bf: Vec<u16> = scores.iter().map(|&v| f32_to_bf16(v)).collect();
                                rdma.allreduce_bf16(&mut bf, 0);
                                for (s, b) in scores.iter_mut().zip(bf.iter()) {
                                    *s = bf16_to_f32(*b);
                                }
                            }
                            let mut out_idxs = vec![-1i32; t * cmp_topk_len];
                            for qi in 0..t {
                                let row = &mut scores[qi * cmp_len..(qi + 1) * cmp_len];
                                for k in 0..n_stage {
                                    let owner = shared.tree_stage_owners[k];
                                    if (tm.anc_mask[qi] & (1u16 << owner)) == 0 {
                                        row[base_cmp + k] = f32::NEG_INFINITY;
                                    }
                                }
                                let mut ord: Vec<usize> = (0..cmp_len).collect();
                                ord.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                                let mut top: Vec<usize> = ord[..cmp_topk_len].to_vec();
                                top.sort_unstable();
                                for (k, &j) in top.iter().enumerate() {
                                    out_idxs[qi * cmp_topk_len + k] = if row[j] > f32::NEG_INFINITY {
                                        (j + win_kv_slots) as i32
                                    } else {
                                        -1
                                    };
                                }
                            }
                            shared.last_topk_idxs = out_idxs.clone();
                            shared.last_topk_len = cmp_topk_len;
                            shared.last_topk_gpu_len = 0;
                            cmp_idxs_opt = Some((out_idxs, cmp_topk_len));
                        }
                    } else if !short_ctx_gpu {
                        let cand_src = self.cfg.candidate_source_layer_id;
                        let is_cand_src = cand_src >= 0 && layer_id == cand_src as usize;
                        let max_cand_slots = self.cfg.candidate_topk_blocks * self.cfg.candidate_block_size;
                        let use_gpu_topk = cmp_len <= 16384 && cmp_len <= max_cand_slots;
                        let mut tc_scored_bf16 = false;
                        {
                            let layer = &self.layers[idx];
                            let idxr = layer.indexer.as_ref().unwrap();
                            let cos_p = self.cos_cmp.ptr as *const f32;
                            let sin_p = self.sin_cmp.ptr as *const f32;
                            unsafe {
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
                                if use_gpu_topk && t >= 32 {
                                    tc_scored_bf16 = fuego_launch_ds_indexer_score_tc_bf16(
                                        self.scratch.idx_q.ptr,
                                        shared.index_k_ptr,
                                        self.scratch.idx_w.ptr as *const f32,
                                        self.scratch.idx_scores_bf16.ptr,
                                        t as i32,
                                        idxr.n_local_heads as i32,
                                        cmp_len as i32,
                                        start_pos as i32,
                                        compress_ratio as i32,
                                        stream,
                                    ) != 0;
                                }
                                if !tc_scored_bf16 {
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
                                }
                            }
                        }

                        if use_gpu_topk {
                            let n_el = t * cmp_len;
                            let cmp_topk_len = self.cfg.index_topk.min(cmp_len);
                            if !tc_scored_bf16 {
                                unsafe {
                                    fuego_launch_ds_f32_to_bf16(
                                        self.scratch.idx_scores.ptr as *const f32,
                                        self.scratch.idx_scores_bf16.ptr,
                                        n_el as i32,
                                        stream,
                                    );
                                }
                            }
                            if self.layout.tp_size == 4 && self.rdma.is_some() {
                                // Zero-copy GPU-UMA Ring-BW AllReduce on idx_scores_bf16 (kills 182 MB CPU D2H/H2D at 4k!)
                                crate::tp::uma_allreduce_4_ring_bw_inplace(
                                    self.rdma.as_mut().unwrap(),
                                    self.scratch.idx_scores_bf16.ptr,
                                    n_el,
                                    stream,
                                );
                            } else if self.layout.tp_size > 1 {
                                unsafe { spark_cuda_stream_sync(stream); }
                                let mut bf = vec![0u16; n_el];
                                unsafe {
                                    spark_cuda_memcpy_d2h(
                                        bf.as_mut_ptr() as *mut c_void,
                                        self.scratch.idx_scores_bf16.ptr,
                                        n_el * 2,
                                    );
                                }
                                let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
                                const MAX_CHUNK: usize = 2 * 1024 * 1024;
                                let mut off = 0usize;
                                let mut chunk_idx = 0usize;
                                while off < bf.len() {
                                    let end = (off + MAX_CHUNK).min(bf.len());
                                    rdma.allreduce_bf16(&mut bf[off..end], (chunk_idx & 3) * 2);
                                    off = end;
                                    chunk_idx += 1;
                                }
                                unsafe {
                                    spark_cuda_memcpy_h2d(
                                        self.scratch.idx_scores_bf16.ptr,
                                        bf.as_ptr() as *const c_void,
                                        n_el * 2,
                                    );
                                }
                            }
                            unsafe {
                                fuego_launch_ds_indexer_topk_and_win_gpu(
                                    self.scratch.idx_scores_bf16.ptr,
                                    self.scratch.topk_idxs_dev.ptr as *mut i32,
                                    self.scratch.last_cmp_topk_dev.ptr as *mut i32,
                                    start_pos as i32,
                                    t as i32,
                                    win as i32,
                                    win_kv_slots as i32,
                                    win_topk as i32,
                                    compress_ratio as i32,
                                    cmp_len as i32,
                                    cmp_topk_len as i32,
                                    stream,
                                );
                            }
                            shared.last_topk_gpu_len = cmp_topk_len;
                            shared.last_topk_len = 0;
                            gpu_topk_filled = true;
                            total_topk = win_topk + cmp_topk_len;
                        } else {
                        unsafe { spark_cuda_stream_sync(stream); }
                        let mut scores = vec![0.0f32; t * cmp_len];
                        unsafe {
                            spark_cuda_memcpy_d2h(
                                scores.as_mut_ptr() as *mut c_void,
                                self.scratch.idx_scores.ptr,
                                scores.len() * 4,
                            );
                        }
                        if self.layout.tp_size > 1 {
                            let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
                            let mut bf: Vec<u16> = scores.iter().map(|&v| f32_to_bf16(v)).collect();
                            const MAX_CHUNK: usize = 2 * 1024 * 1024;
                            let mut off = 0usize;
                            let mut chunk_idx = 0usize;
                            while off < bf.len() {
                                let end = (off + MAX_CHUNK).min(bf.len());
                                rdma.allreduce_bf16(&mut bf[off..end], (chunk_idx & 3) * 2);
                                off = end;
                                chunk_idx += 1;
                            }
                            for (s, b) in scores.iter_mut().zip(bf.iter()) {
                                *s = bf16_to_f32(*b);
                            }
                        }

                        let uses_cand = cand_src >= 0 && layer_id > cand_src as usize;
                        if is_cand_src {
                            shared.l20_candidates = vec![false; t * cmp_len];
                            shared.l20_cmp_len = cmp_len;
                        }

                        let cmp_topk_len = self.cfg.index_topk.min(cmp_len);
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
                        shared.last_topk_idxs = out_idxs.clone();
                        shared.last_topk_len = cmp_topk_len;
                        shared.last_topk_gpu_len = 0;
                        cmp_idxs_opt = Some((out_idxs, cmp_topk_len));
                        }
                    }
                }
            } else if !short_ctx_gpu && shared.last_topk_gpu_len > 0 {
                let cmp_topk_len = shared.last_topk_gpu_len;
                unsafe {
                    fuego_launch_ds_fill_win_and_cached_cmp(
                        self.scratch.topk_idxs_dev.ptr as *mut i32,
                        self.scratch.last_cmp_topk_dev.ptr as *const i32,
                        start_pos as i32,
                        t as i32,
                        win as i32,
                        win_topk as i32,
                        cmp_topk_len as i32,
                        stream,
                    );
                }
                gpu_topk_filled = true;
                total_topk = win_topk + cmp_topk_len;
            } else if !short_ctx_gpu && shared.last_topk_len > 0 {
                cmp_idxs_opt = Some((shared.last_topk_idxs.clone(), shared.last_topk_len));
            }
            prof_lap!(3);

            // Now apply RoPE + NVFP4 (1x16 E4M3) quant to newly compressed latents & write to `compress_kv`!
            if is_kv_source && n_new_latents > 0 {
                let cmp_cache = self.kv_states[idx].compress_kv.as_ref().unwrap();
                unsafe {
                    fuego_launch_ds_rope_complex(
                        self.scratch.comp_latent.ptr,
                        self.cos_cmp.ptr as *const f32,
                        self.sin_cmp.ptr as *const f32,
                        self.scratch.latent_pos_ids_dev.ptr as *const i32,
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
                }
            }

            if gpu_topk_filled {
                // Already filled directly on GPU (2-Pass BF16 Radix Top-K + win_idxs)!
            } else if short_ctx_gpu {
                total_topk = win_topk + cmp_len;
                unsafe {
                    fuego_launch_ds_fill_short_topk_idxs(
                        self.scratch.topk_idxs_dev.ptr as *mut i32,
                        start_pos as i32,
                        t as i32,
                        win as i32,
                        win_kv_slots as i32,
                        win_topk as i32,
                        compress_ratio as i32,
                        cmp_len as i32,
                        stream,
                    );
                }
            } else {
                // Build win_idxs + merge long-context Indexer top-K and upload synchronously (zero UAF!)
                let mut win_idxs = vec![-1i32; t * win_topk];
                if let Some(tm) = tree.filter(|m| !m.is_linear) {
                    for qi in 0..t {
                        let mut ancs = Vec::with_capacity(t);
                        let mut cur = qi as i32;
                        while cur >= 0 {
                            ancs.push(cur as usize);
                            cur = tm.parents[cur as usize];
                        }
                        ancs.reverse();
                        let q_pos = tm.pos_ids[qi] as usize;
                        let win_start = (q_pos + 1).saturating_sub(win);
                        let mut col = 0;
                        for p in win_start..start_pos {
                            if col < win_topk {
                                win_idxs[qi * win_topk + col] = (p % win) as i32;
                                col += 1;
                            }
                        }
                        for &a in &ancs {
                            if col < win_topk {
                                win_idxs[qi * win_topk + col] = (win + a) as i32;
                                col += 1;
                            }
                        }
                    }
                } else if start_pos == 0 {
                    for qi in 0..t {
                        let base = (qi as isize - win as isize + 1).max(0);
                        for j in 0..win_topk {
                            let pos = base + j as isize;
                            win_idxs[qi * win_topk + j] = if pos <= qi as isize { pos as i32 } else { -1 };
                        }
                    }
                } else {
                    let last_end = start_pos + t - 1;
                    for qi in 0..t {
                        let q_pos = start_pos + qi;
                        let oldest = q_pos % win + 1;
                        let mut col = 0;
                        for s in (oldest..win).chain(0..oldest) {
                            let slot_pos = if s <= last_end {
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
                let combined_idxs = if let Some((cmp_idxs, cmp_topk_len)) = cmp_idxs_opt {
                    let old_w = win_topk;
                    total_topk = old_w + cmp_topk_len;
                    let mut merged = vec![-1i32; t * total_topk];
                    for qi in 0..t {
                        merged[qi * total_topk..qi * total_topk + old_w]
                            .copy_from_slice(&win_idxs[qi * old_w..(qi + 1) * old_w]);
                        merged[qi * total_topk + old_w..(qi + 1) * total_topk]
                            .copy_from_slice(&cmp_idxs[qi * cmp_topk_len..(qi + 1) * cmp_topk_len]);
                    }
                    merged
                } else {
                    win_idxs
                };
                unsafe {
                    spark_cuda_stream_sync(stream);
                    spark_cuda_memcpy_h2d(
                        self.scratch.topk_idxs_dev.ptr,
                        combined_idxs.as_ptr() as *const c_void,
                        combined_idxs.len() * 4,
                    );
                }
            }
        } else if let Some(tm) = tree.filter(|m| !m.is_linear) {
            // compress_ratio == 0 (layers 0..1) in Tree-DSpark mode: exact tree-ancestor sliding window!
            let mut win_idxs = vec![-1i32; t * win_topk];
            for qi in 0..t {
                let mut ancs = Vec::with_capacity(t);
                let mut cur = qi as i32;
                while cur >= 0 {
                    ancs.push(cur as usize);
                    cur = tm.parents[cur as usize];
                }
                ancs.reverse();
                let q_pos = tm.pos_ids[qi] as usize;
                let win_start = (q_pos + 1).saturating_sub(win);
                let mut col = 0;
                for p in win_start..start_pos {
                    if col < win_topk {
                        win_idxs[qi * win_topk + col] = (p % win) as i32;
                        col += 1;
                    }
                }
                for &a in &ancs {
                    if col < win_topk {
                        win_idxs[qi * win_topk + col] = (win + a) as i32;
                        col += 1;
                    }
                }
            }
            unsafe {
                spark_cuda_stream_sync(stream);
                spark_cuda_memcpy_h2d(
                    self.scratch.topk_idxs_dev.ptr,
                    win_idxs.as_ptr() as *const c_void,
                    win_idxs.len() * 4,
                );
            }
        } else {
            // compress_ratio == 0 (layers 0..1): pure sliding window filled directly on GPU!
            unsafe {
                fuego_launch_ds_fill_short_topk_idxs(
                    self.scratch.topk_idxs_dev.ptr as *mut i32,
                    start_pos as i32,
                    t as i32,
                    win as i32,
                    win_kv_slots as i32,
                    win_topk as i32,
                    0,
                    0,
                    stream,
                );
            }
        }
        let softmax_scale = (head_dim as f32).powf(-0.5);
        let group_in = (self.cfg.num_attention_heads / self.cfg.o_groups) * head_dim; // 8 * 512 = 4096
        let (cos_p, sin_p) = if compress_ratio > 0 {
            (self.cos_cmp.ptr as *const f32, self.sin_cmp.ptr as *const f32)
        } else {
            (self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32)
        };
        {
            let layer = &self.layers[idx];
            let kv_win_ptr = if start_pos == 0 && !is_tree { self.scratch.kv_cur.ptr as *const c_void } else { self.kv_states[idx].window_kv.ptr as *const c_void };
            let kv_cmp_ptr = if compress_ratio > 0 && cmp_len > 0 { shared.compress_kv_ptr } else { std::ptr::null() };
            unsafe {
                fuego_launch_ds_sparse_mla_attn_dual_fused(
                    self.scratch.q.ptr,
                    kv_win_ptr,
                    kv_cmp_ptr,
                    layer.attn_sink.ptr as *const f32,
                    self.scratch.topk_idxs_dev.ptr as *const i32,
                    cos_p,
                    sin_p,
                    self.scratch.pos_ids_dev.ptr as *const i32,
                    self.scratch.attn_out.ptr,
                    t as i32,
                    self.layout.n_q_local as i32,
                    total_topk as i32,
                    win_kv_slots as i32,
                    rope_dim as i32,
                    softmax_scale,
                    stream,
                );
            }
        }
        prof_lap!(4);
        {
            let layer = &self.layers[idx];
            unsafe {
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
        }
        prof_lap!(5);
        } // end if !attn_staged_in_graph

        // Zero-copy UMA GPU RDMA AllReduce (Attn) + Split CUDA Graph for ENTIRE MoE FFN sublayer across ALL T=1..8!
        let use_ffn_graph = !self.profile_enabled
            && self.layout.tp_size == 4
            && self.rdma.is_some()
            && t_slot.map(|ts| self.ffn_warmed[ts]).unwrap_or(false);

        if self.layout.tp_size == 4 && self.rdma.is_some() {
            // Throttled Blackwell L2 prefetch (~4.9 MB) of THIS layer's immediate FFN weights during Attn RDMA!
            let pf_ffn = {
                let l = &self.layers[idx];
                [
                    (l.hc_ffn_fn.ptr as *const c_void, l.hc_ffn_fn.bytes),
                    (l.gate_w.ptr as *const c_void, l.gate_w.bytes),
                ]
            };
            if t >= 64 && !attn_staged_in_graph && !use_ffn_graph {
                crate::tp::uma_allreduce_4_ring_bw_inplace(
                    self.rdma.as_mut().unwrap(),
                    self.scratch.sub_out.ptr,
                    t * h_dim,
                    stream,
                );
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
                }
            } else {
            let (rx1, rx2, rx3) = if attn_staged_in_graph {
                unsafe { crate::tp::launch_l2_prefetch_4(&pf_ffn, self.pf_stream); }
                crate::tp::uma_exchange_4(self.rdma.as_mut().unwrap(), 0, t * h_dim * 2)
            } else {
                crate::tp::uma_allreduce_4_exchange_pf(
                    self.rdma.as_mut().unwrap(),
                    self.scratch.sub_out.ptr,
                    0,
                    t * h_dim,
                    stream,
                    self.pf_stream,
                    &pf_ffn,
                )
            };
            // Prepare next-layer immediate Attn weights (~7.6 MB: hc_attn_fn + wkv + first 4MB of wq_a) during FFN RDMA!
            let pf_next: Vec<(*const c_void, usize)> = if idx + 1 < self.layers.len() {
                let nl = &self.layers[idx + 1];
                vec![
                    (nl.hc_attn_fn.ptr as *const c_void, nl.hc_attn_fn.bytes),
                    (nl.wkv.w.ptr as *const c_void, nl.wkv.w.bytes),
                    (nl.wq_a.w.ptr as *const c_void, nl.wq_a.w.bytes.min(4 * 1024 * 1024)),
                ]
            } else if let Some(ref hw) = self.head_w {
                vec![(hw.ptr as *const c_void, hw.bytes.min(4 * 1024 * 1024))]
            } else {
                Vec::new()
            };
            if use_ffn_graph {
                let ts = t_slot.unwrap();
                let existing = self.ffn_graphs[ts][idx];
                if let Some(exec) = existing {
                    unsafe {
                        assert_eq!(spark_cuda_graph_launch(exec, stream), 0);
                        spark_cuda_stream_sync(stream);
                    }
                } else {
                    unsafe {
                        assert_eq!(spark_cuda_graph_begin(stream), 0);
                        fuego_launch_ds_mhc_post_combine_tp4(
                            self.scratch.sub_out.ptr, rx1, rx2, rx3,
                            self.scratch.h_stream.ptr,
                            self.scratch.post_mix.ptr as *const f32,
                            self.scratch.comb_mix.ptr as *const f32,
                            self.scratch.h_stream_alt.ptr,
                            t as i32, h_dim as i32, stream,
                        );
                        let layer = &self.layers[idx];
                        fuego_launch_ds_mhc_mix_sinkhorn_bf16(
                            self.scratch.h_stream_alt.ptr,
                            layer.hc_ffn_fn.ptr,
                            layer.hc_ffn_scale.ptr as *const f32,
                            layer.hc_ffn_base.ptr as *const f32,
                            self.scratch.pre_mix.ptr as *mut f32,
                            self.scratch.post_mix.ptr as *mut f32,
                            self.scratch.comb_mix.ptr as *mut f32,
                            t as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream,
                        );
                        fuego_launch_ds_mhc_pre_norm_dual(
                            self.scratch.h_stream_alt.ptr,
                            self.scratch.pre_mix_next.ptr as *const f32,
                            layer.ffn_norm.ptr,
                            self.scratch.x_norm.ptr,
                            self.scratch.x_norm_f16.ptr,
                            t as i32, h_dim as i32, norm_eps, stream,
                        );
                        fuego_launch_ds_bf16_linear(
                            layer.gate_w.ptr, self.scratch.x_norm.ptr,
                            self.scratch.gate_scores.ptr as *mut f32, std::ptr::null_mut(),
                            layer.n_routed_experts as i32, h_dim as i32, t as i32, 1.0, stream,
                        );
                        fuego_launch_ds_moe_gate(
                            self.scratch.gate_scores.ptr as *const f32,
                            layer.gate_bias.ptr as *const f32,
                            self.scratch.moe_ids.ptr as *mut i32,
                            self.scratch.moe_weights.ptr as *mut f32,
                            t as i32, layer.n_routed_experts as i32, layer.top_k as i32,
                            1.0, self.cfg.routed_scaling_factor, 1, stream,
                        );
                        fuego_launch_ds_mxfp4_moe_f16in(
                            layer.w1_all.ptr as *const u8, layer.s1_all.ptr as *const u8,
                            layer.w3_all.ptr as *const u8, layer.s3_all.ptr as *const u8,
                            layer.w2_all.ptr as *const u8, layer.s2_all.ptr as *const u8,
                            self.scratch.x_norm_f16.ptr,
                            self.scratch.moe_ids.ptr as *const i32,
                            self.scratch.moe_weights.ptr as *const f32,
                            self.scratch.moe_mid.ptr, self.scratch.sub_out.ptr,
                            t as i32, layer.top_k as i32, h_dim as i32, self.layout.inter_local as i32,
                            self.cfg.swiglu_limit, stream,
                        );
                        fuego_launch_ds_shared_mlp_accum_f16in(
                            layer.sh_w1.w.ptr, layer.sh_w1.s.ptr as *const u8,
                            layer.sh_w3.w.ptr, layer.sh_w3.s.ptr as *const u8,
                            layer.sh_w2.w.ptr, layer.sh_w2.s.ptr as *const u8,
                            self.scratch.x_norm_f16.ptr, self.scratch.sh_gate.ptr, self.scratch.sub_out.ptr,
                            self.layout.inter_local as i32, h_dim as i32, t as i32, self.cfg.swiglu_limit, stream,
                        );
                        crate::tp::uma_stage_2hop_async(
                            self.rdma.as_ref().unwrap(),
                            self.scratch.sub_out.ptr,
                            2,
                            (t * h_dim) as i32,
                            stream,
                        );
                        let mut exec: CudaGraphExec = std::ptr::null_mut();
                        assert_eq!(spark_cuda_graph_end_instantiate(stream, &mut exec), 0);
                        assert_eq!(spark_cuda_graph_launch(exec, stream), 0);
                        spark_cuda_stream_sync(stream);
                        self.ffn_graphs[ts][idx] = Some(exec);
                    }
                }
                unsafe { crate::tp::launch_l2_prefetch_4(&pf_next, self.pf_stream); }
                let (frx1, frx2, frx3) = crate::tp::uma_exchange_4(self.rdma.as_mut().unwrap(), 2, t * h_dim * 2);
                unsafe {
                    fuego_launch_ds_mhc_post_combine_tp4(
                        self.scratch.sub_out.ptr, frx1, frx2, frx3,
                        self.scratch.h_stream_alt.ptr,
                        self.scratch.post_mix.ptr as *const f32,
                        self.scratch.comb_mix.ptr as *const f32,
                        self.scratch.h_stream.ptr,
                        t as i32, h_dim as i32, stream,
                    );
                }
                return;
            }
            unsafe {
                fuego_launch_ds_mhc_post_combine_tp4(
                    self.scratch.sub_out.ptr,
                    rx1,
                    rx2,
                    rx3,
                    self.scratch.h_stream.ptr,
                    self.scratch.post_mix.ptr as *const f32,
                    self.scratch.comb_mix.ptr as *const f32,
                    self.scratch.h_stream_alt.ptr,
                    t as i32,
                    h_dim as i32,
                    stream,
                );
            }
            }
        } else {
            self.allreduce_bf16_inplace(self.scratch.sub_out.ptr, t * h_dim);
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
            }
        }
        prof_lap!(6);

        // --- 2. MoE FFN sublayer: mHC mixes -> pre(using attn's pre_mix_next!)+norm -> Router+MXFP4+Shared -> post ---
        {
            let layer = &self.layers[idx];
            unsafe {
                fuego_launch_ds_mhc_mix_sinkhorn_bf16(
                    self.scratch.h_stream_alt.ptr,
                    layer.hc_ffn_fn.ptr,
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
            }
        }
        prof_lap!(7);
        {
            let layer = &self.layers[idx];
            unsafe {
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
            }
        }
        prof_lap!(8);
        {
            let layer = &self.layers[idx];
            unsafe {
                // Fused Shared Expert: gate+up+SwiGLU (1 read of x_norm!) + w2 accumulated directly into sub_out!
                fuego_launch_ds_shared_mlp_accum(
                    layer.sh_w1.w.ptr,
                    layer.sh_w1.s.ptr as *const u8,
                    layer.sh_w3.w.ptr,
                    layer.sh_w3.s.ptr as *const u8,
                    layer.sh_w2.w.ptr,
                    layer.sh_w2.s.ptr as *const u8,
                    self.scratch.x_norm.ptr,
                    self.scratch.sh_gate.ptr,
                    self.scratch.sub_out.ptr,
                    self.layout.inter_local as i32,
                    h_dim as i32,
                    t as i32,
                    self.cfg.swiglu_limit,
                    stream,
                );
            }
        }
        prof_lap!(9);

        // Zero-copy UMA GPU RDMA AllReduce + Overlapped L2 Prefetch + Fused mHC post combine for MoE FFN -> h_stream!
        if self.layout.tp_size == 4 && self.rdma.is_some() {
            let pf_next: Vec<(*const c_void, usize)> = if idx + 1 < self.layers.len() {
                let nl = &self.layers[idx + 1];
                vec![
                    (nl.hc_attn_fn.ptr as *const c_void, nl.hc_attn_fn.bytes),
                    (nl.wkv.w.ptr as *const c_void, nl.wkv.w.bytes),
                ]
            } else if let Some(ref hw) = self.head_w {
                vec![(hw.ptr as *const c_void, hw.bytes.min(4 * 1024 * 1024))]
            } else {
                Vec::new()
            };
            if t >= 64 {
                crate::tp::uma_allreduce_4_ring_bw_inplace(
                    self.rdma.as_mut().unwrap(),
                    self.scratch.sub_out.ptr,
                    t * h_dim,
                    stream,
                );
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
            } else {
                let (rx1, rx2, rx3) = crate::tp::uma_allreduce_4_exchange_pf(
                    self.rdma.as_mut().unwrap(),
                    self.scratch.sub_out.ptr,
                    2,
                    t * h_dim,
                    stream,
                    self.pf_stream,
                    &pf_next,
                );
                unsafe {
                    fuego_launch_ds_mhc_post_combine_tp4(
                        self.scratch.sub_out.ptr,
                        rx1,
                        rx2,
                        rx3,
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
        } else {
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
        prof_lap!(10);
    }

    /// Run `self.layers` in sequence on `token_ids` starting at `start_pos` without D2H sync,
    /// leaving the collapsed hidden state `[last_chunk_t, 5120]` in `self.scratch.x_norm` on GPU!
    /// Automatically chunks long prompts (> `self.scratch.max_t`) for zero-OOM 4k/16k+ prefill!
    pub fn forward_tokens_gpu(&mut self, token_ids: &[u32], start_pos: usize) -> Result<usize, String> {
        self.forward_tokens_inner(token_ids, start_pos, None)
    }

    fn forward_tokens_inner(
        &mut self,
        token_ids: &[u32],
        start_pos: usize,
        tree: Option<&DsTreeMeta>,
    ) -> Result<usize, String> {
        let is_tree = tree.map(|m| !m.is_linear).unwrap_or(false);
        let max_t = self.scratch.max_t;
        if !is_tree && token_ids.len() > max_t {
            let mut off = 0usize;
            let mut last_len = 0usize;
            while off < token_ids.len() {
                let end = (off + max_t).min(token_ids.len());
                last_len = self.forward_tokens_inner(&token_ids[off..end], start_pos + off, None)?;
                off = end;
            }
            return Ok(last_len);
        }
        let t = token_ids.len();
        let h_dim = self.cfg.hidden_size;
        let stream = self.stream;

        // 1. Embed lookup -> expand to 4 HC lanes + identity pre_mix [1, 0, 0, 0] + upload 24B step_meta!
        let meta_host: [i32; 6] = if let Some(tm) = tree.filter(|m| !m.is_linear) {
            let win_topk = (start_pos + tm.max_depth + 1).min(self.cfg.sliding_window);
            let n_stage_r2 = (0..t).filter(|&i| (tm.pos_ids[i] as usize + 1) % 2 == 0).count();
            let cmp_r2 = (start_pos / 2 + n_stage_r2).min(self.cfg.index_topk);
            let cmp_r1 = (start_pos + t).min(self.cfg.index_topk);
            [start_pos as i32, win_topk as i32, cmp_r2 as i32, cmp_r1 as i32, 0, 0]
        } else {
            [
                start_pos as i32,
                (start_pos + t).min(self.cfg.sliding_window) as i32,
                ((start_pos + t) / 2) as i32,
                (start_pos + t) as i32,
                0,
                0,
            ]
        };
        self.scratch.step_meta_dev.copy_from_slice(unsafe {
            std::slice::from_raw_parts(meta_host.as_ptr() as *const u8, 24)
        });
        // For Tree-DSpark: pre-upload L0..L1 tree window indices ONCE before Layer 0 so L0 & L1 run 100% CUDA-graphed!
        if let Some(tm) = tree.filter(|m| !m.is_linear) {
            let win = self.cfg.sliding_window;
            let win_topk = (start_pos + tm.max_depth + 1).min(win);
            let mut win_idxs = vec![-1i32; t * win_topk];
            for qi in 0..t {
                let mut ancs = Vec::with_capacity(t);
                let mut cur = qi as i32;
                while cur >= 0 {
                    ancs.push(cur as usize);
                    cur = tm.parents[cur as usize];
                }
                ancs.reverse();
                let q_pos = tm.pos_ids[qi] as usize;
                let win_start = (q_pos + 1).saturating_sub(win);
                let mut col = 0;
                for p in win_start..start_pos {
                    if col < win_topk {
                        win_idxs[qi * win_topk + col] = (p % win) as i32;
                        col += 1;
                    }
                }
                for &a in &ancs {
                    if col < win_topk {
                        win_idxs[qi * win_topk + col] = (win + a) as i32;
                        col += 1;
                    }
                }
            }
            unsafe {
                spark_cuda_memcpy_h2d(
                    self.scratch.topk_idxs_dev.ptr,
                    win_idxs.as_ptr() as *const c_void,
                    win_idxs.len() * 4,
                );
            }
        }
        let embed = self.embed_w.as_ref().ok_or("embed_w not loaded")?;
        unsafe {
            for (ti, &tok) in token_ids.iter().enumerate() {
                if (tok as usize) >= self.cfg.vocab_size {
                    return Err(format!("token_id {} out of vocab range {}", tok, self.cfg.vocab_size));
                }
                spark_cuda_memcpy_d2d_async(
                    (self.scratch.x_norm.ptr as *mut u8).add(ti * h_dim * 2) as *mut c_void,
                    (embed.ptr as *const u8).add((tok as usize) * h_dim * 2) as *const c_void,
                    h_dim * 2,
                    stream,
                );
            }
            fuego_launch_ds_hc_expand(self.scratch.x_norm.ptr, self.scratch.h_stream.ptr, t as i32, h_dim as i32, stream);
            fuego_launch_ds_fill_pos_pre(
                self.scratch.pos_ids_dev.ptr as *mut i32,
                self.scratch.pre_mix.ptr as *mut f32,
                start_pos as i32,
                t as i32,
                self.cfg.hc_mult as i32,
                stream,
            );
            if let Some(tm) = tree.filter(|m| !m.is_linear) {
                spark_cuda_stream_sync(stream);
                spark_cuda_memcpy_h2d(
                    self.scratch.pos_ids_dev.ptr,
                    tm.pos_ids.as_ptr() as *const c_void,
                    tm.pos_ids.len() * 4,
                );
            }
        }

        let mut shared = DsSharedAttnState {
            compress_kv_ptr: std::ptr::null(),
            index_k_ptr: std::ptr::null(),
            last_topk_idxs: Vec::new(),
            last_topk_len: 0,
            last_topk_gpu_len: 0,
            l20_candidates: Vec::new(),
            l20_cmp_len: 0,
            tree_stage_owners: Vec::new(),
            tree_base_cmp_len: 0,
        };

        // Precompute Engram n-gram hashes & launch async O_DIRECT QD=64 prefetch BEFORE Layer 0 starts!
        let engram_hashes = self.engram_hash.as_mut().map(|eh| {
            if let Some(tm) = tree.filter(|m| !m.is_linear) {
                eh.hash_tree(token_ids, &tm.parents, start_pos)
            } else {
                eh.push_and_hash(token_ids, start_pos)
            }
        });
        if let (Some(ref hashes_all), Some(host_rank)) = (&engram_hashes, self.engram_host_rank) {
            if self.layout.tp_rank == host_rank {
                for l in &mut self.layers {
                    if let Some(ref mut eng) = l.engram {
                        if let Some(ref mut tbl) = eng.table {
                            tbl.start_async_prefetch(&hashes_all[eng.engram_idx]);
                        }
                    }
                }
            }
        }

        let n_layers = self.layers.len();
        if self.profile_enabled {
            self.prof_calls += 1;
        }
        let target_ids = self.cfg.dspark_target_layer_ids.clone();
        let n_targets = target_ids.len();
        for idx in 0..n_layers {
            let lid = self.layers[idx].layer_id;
            // Apply Distributed Column-Sharded Engram n-gram lookup & signed-sqrt gate before layer attention!
            if let (Some(ref hashes_all), Some(host_rank)) = (&engram_hashes, self.engram_host_rank) {
                if self.layers[idx].engram.is_some() {
                    let (engram_idx, h_start, h_len) = {
                        let e = self.layers[idx].engram.as_ref().unwrap();
                        (e.engram_idx, e.hash_col_start, e.hash_col_len)
                    };
                    let row_ids = &hashes_all[engram_idx];
                    let n_rows = row_ids.len(); // t * 24
                    let hd = self.cfg.engram_head_dim; // 256
                    let sc = hd / 32; // 8
                    let row_bytes = hd + sc; // 264
                    let n_total_cols = (self.cfg.engram_max_ngram_size - 1) * self.cfg.engram_n_heads; // 24

                    let mut packed = if self.layout.tp_rank == host_rank {
                        let tbl = self.layers[idx].engram.as_mut().unwrap().table.as_mut().unwrap();
                        tbl.finish_async_prefetch()?
                    } else {
                        vec![0u8; n_rows * row_bytes]
                    };
                    if self.layout.tp_size > 1 {
                        // Dedicated slots 4,5 (Switch 1-Hop Direct on Switch, 2-Hop relay on Ring!), chunked <= 4 MB!
                        let grp = self.rdma.as_mut().unwrap();
                        let use_1hop = crate::tp::use_switch_1hop_uma(grp);
                        const MAX_BCAST_BYTES: usize = 4 * 1024 * 1024;
                        let mut off = 0usize;
                        while off < packed.len() {
                            let end = (off + MAX_BCAST_BYTES).min(packed.len());
                            if use_1hop {
                                grp.broadcast_bytes_1hop(host_rank, &mut packed[off..end], 4);
                            } else {
                                grp.broadcast_bytes(host_rank, &mut packed[off..end], 4);
                            }
                            if end < packed.len() {
                                let _ = grp.allreduce_argmax_f32(0, 0.0, 6);
                            }
                            off = end;
                        }
                    }

                    // Slice ONLY this rank's column shard of hashes ([t, h_len, hd] + [t, h_len, sc])
                    let n_local_rows = t * h_len;
                    let mut w_local = vec![0u8; n_local_rows * hd];
                    let mut s_local = vec![0u8; n_local_rows * sc];
                    for ti in 0..t {
                        for hi in 0..h_len {
                            let src_ri = ti * n_total_cols + (h_start + hi);
                            let dst_ri = ti * h_len + hi;
                            let base = src_ri * row_bytes;
                            w_local[dst_ri * hd..(dst_ri + 1) * hd].copy_from_slice(&packed[base..base + hd]);
                            s_local[dst_ri * sc..(dst_ri + 1) * sc].copy_from_slice(&packed[base + hd..base + row_bytes]);
                        }
                    }
                    self.scratch.engram_w_tmp.copy_from_slice(&w_local);
                    self.scratch.engram_s_tmp.copy_from_slice(&s_local);
                    {
                        let eng = self.layers[idx].engram.as_ref().unwrap();
                        unsafe {
                            fuego_launch_ds_engram_dequant(
                                self.scratch.engram_w_tmp.ptr,
                                self.scratch.engram_s_tmp.ptr as *const u8,
                                self.scratch.engram_emb.ptr,
                                n_local_rows as i32,
                                hd as i32,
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
                        }
                    }
                    // Sum partial [t, 25600] across TP ranks on dedicated slots 6,7 (zero race with Attn/FFN/Engram bcast!)
                    if self.layout.tp_size > 1 && h_len < n_total_cols {
                        self.allreduce_bf16_inplace_slot(self.scratch.engram_kv.ptr, t * (self.cfg.hc_mult + 1) * h_dim, 6);
                    }
                    {
                        let eng = self.layers[idx].engram.as_ref().unwrap();
                        unsafe {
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
            self.forward_single_layer_inner(idx, t, start_pos, &mut shared, tree);
        }
        if t >= 1 && t <= 12 {
            self.ffn_warmed[t - 1] = true;
        }

        // Collapse 4 HC lanes using final `pre_mix` (stays 100% on GPU for zero-stall lm_head!)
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
        }
        Ok(t)
    }

    /// Run `self.layers` in sequence on `token_ids` starting at `start_pos`, returning the final
    /// collapsed hidden state `[T, 5120]` on host (used for parity & diagnostics).
    pub fn forward_tokens(&mut self, token_ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        let last_t = self.forward_tokens_gpu(token_ids, start_pos)?;
        let h_dim = self.cfg.hidden_size;
        unsafe { spark_cuda_stream_sync(self.stream); }
        let mut out_bf16 = vec![0u16; last_t * h_dim];
        unsafe {
            spark_cuda_memcpy_d2h(out_bf16.as_mut_ptr() as *mut c_void, self.scratch.x_norm.ptr, last_t * h_dim * 2);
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
    /// for all `T` positions using ONE batched `lm_head` + ONE batched `argmax` + ONE RDMA round-trip!
    pub fn verify_block_greedy(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<(u32, f32)>, String> {
        let _ = self.forward_tokens_gpu(tokens, start_pos)?;
        self.batched_lm_head_argmax(tokens.len())
    }

    /// Run exact Markov-Branching Tree-DSpark verification (`T <= 8`, arbitrary tree `parents`).
    /// Pure linear chains automatically take the 100% CUDA-graphed `verify_block_greedy` fast path!
    pub fn verify_block_tree_greedy(
        &mut self,
        tokens: &[u32],
        parents: &[i32],
        start_pos: usize,
    ) -> Result<Vec<(u32, f32)>, String> {
        let tm = DsTreeMeta::new(parents, start_pos);
        if tm.is_linear {
            return self.verify_block_greedy(tokens, start_pos);
        }
        let _ = self.forward_tokens_inner(tokens, start_pos, Some(&tm))?;
        self.batched_lm_head_argmax(tokens.len())
    }

    fn batched_lm_head_argmax(&mut self, t: usize) -> Result<Vec<(u32, f32)>, String> {
        if t > 12 {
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
            fuego_launch_ds_argmax_batch_f32(
                self.scratch.logits_local.ptr as *const f32,
                vl as i32,
                t as i32,
                self.scratch.argmax_id.ptr as *mut i32,
                self.scratch.argmax_val.ptr as *mut f32,
                stream,
            );
            spark_cuda_stream_sync(stream);
        }
        let mut id_raw = [0u8; 64];
        let mut val_raw = [0u8; 64];
        unsafe {
            spark_cuda_memcpy_d2h(id_raw.as_mut_ptr() as *mut c_void, self.scratch.argmax_id.ptr, t * 4);
            spark_cuda_memcpy_d2h(val_raw.as_mut_ptr() as *mut c_void, self.scratch.argmax_val.ptr, t * 4);
        }
        let mut local_pairs = Vec::with_capacity(t);
        for i in 0..t {
            let lid = i32::from_le_bytes([id_raw[i * 4], id_raw[i * 4 + 1], id_raw[i * 4 + 2], id_raw[i * 4 + 3]]);
            let lv = f32::from_le_bytes([val_raw[i * 4], val_raw[i * 4 + 1], val_raw[i * 4 + 2], val_raw[i * 4 + 3]]);
            local_pairs.push(((self.layout.vocab_start + lid as usize) as u32, lv));
        }
        if self.layout.tp_size > 1 {
            let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
            Ok(rdma.allreduce_argmax_batch_f32(&local_pairs, 0))
        } else {
            Ok(local_pairs)
        }
    }

    /// Commit an accepted path (`accepted_nodes` in root-to-leaf order) from `verify_block_tree_greedy`:
    /// copies staged window KV, compressed KV, index K, ratio-2 partial state, `main_hiddens`, and Engram history!
    pub fn commit_verify_tree_state(
        &mut self,
        start_pos: usize,
        parents: &[i32],
        accepted_nodes: &[usize],
        accepted_tokens: &[u32],
    ) {
        let tm = DsTreeMeta::new(parents, start_pos);
        if tm.is_linear {
            self.commit_verify_state(start_pos, accepted_nodes.len());
            return;
        }
        let n_commit = accepted_nodes.len();
        let win = self.cfg.sliding_window;
        let head_dim = self.cfg.head_dim;
        let idx_dim = self.cfg.index_head_dim;
        let row_bytes = head_dim * 2;
        let idx_row_bytes = idx_dim * 2;
        let f32_row = head_dim * 4;
        let stream = self.stream;

        if let Some(ref mut eh) = self.engram_hash {
            eh.commit_tokens(accepted_tokens, start_pos);
        }

        // Precompute staging slot index per node for ratio==2
        let mut r2_stage_slot = vec![usize::MAX; parents.len()];
        let mut r2_cnt = 0usize;
        for i in 0..parents.len() {
            if (tm.pos_ids[i] as usize + 1) % 2 == 0 {
                r2_stage_slot[i] = r2_cnt;
                r2_cnt += 1;
            }
        }

        let mut acc_i32 = [0i32; 8];
        for (d, &node) in accepted_nodes.iter().enumerate() {
            acc_i32[d] = node as i32;
        }
        unsafe {
            spark_cuda_stream_sync(stream);
            spark_cuda_memcpy_h2d(
                self.scratch.step_meta_dev.ptr,
                acc_i32.as_ptr() as *const c_void,
                n_commit * 4,
            );
            for idx in 0..self.layers.len() {
                let kv_st = &self.kv_states[idx];
                // 1. Commit accepted window_kv slots in 1 single GPU kernel (kills 200 host memcpy calls!)
                fuego_launch_ds_tree_commit_window_kv(
                    kv_st.window_kv.ptr,
                    self.scratch.step_meta_dev.ptr as *const i32,
                    n_commit as i32,
                    start_pos as i32,
                    win as i32,
                    head_dim as i32,
                    stream,
                );
                // 2. Commit accepted compressed KV + index K + ratio-2 partial state on kv_source layers
                let layer = &self.layers[idx];
                if layer.is_kv_source {
                    let ratio = layer.compress_ratio;
                    let base_cmp = start_pos / ratio;
                    let mut src_slots: Vec<usize> = Vec::with_capacity(n_commit);
                    for (d, &node) in accepted_nodes.iter().enumerate() {
                        if ratio == 1 {
                            src_slots.push(node);
                        } else if (start_pos + d + 1) % 2 == 0 {
                            src_slots.push(r2_stage_slot[node]);
                        }
                    }
                    if !src_slots.is_empty() {
                        if let Some(cmp_cache) = kv_st.compress_kv.as_ref() {
                            for (j, &s_idx) in src_slots.iter().enumerate() {
                                spark_cuda_memcpy_d2d_async(
                                    (self.scratch.comp_latent.ptr as *mut u8).add(j * row_bytes) as *mut c_void,
                                    (cmp_cache.ptr as *const u8).add((base_cmp + s_idx) * row_bytes) as *const c_void,
                                    row_bytes,
                                    stream,
                                );
                            }
                            spark_cuda_memcpy_d2d_async(
                                (cmp_cache.ptr as *mut u8).add(base_cmp * row_bytes) as *mut c_void,
                                self.scratch.comp_latent.ptr,
                                src_slots.len() * row_bytes,
                                stream,
                            );
                        }
                        if let Some(ik_cache) = kv_st.index_k.as_ref() {
                            for (j, &s_idx) in src_slots.iter().enumerate() {
                                spark_cuda_memcpy_d2d_async(
                                    (self.scratch.idx_k_tmp.ptr as *mut u8).add(j * idx_row_bytes) as *mut c_void,
                                    (ik_cache.ptr as *const u8).add((base_cmp + s_idx) * idx_row_bytes) as *const c_void,
                                    idx_row_bytes,
                                    stream,
                                );
                            }
                            spark_cuda_memcpy_d2d_async(
                                (ik_cache.ptr as *mut u8).add(base_cmp * idx_row_bytes) as *mut c_void,
                                self.scratch.idx_k_tmp.ptr,
                                src_slots.len() * idx_row_bytes,
                                stream,
                            );
                        }
                    }
                    if ratio == 2 && (start_pos + n_commit) % 2 == 1 {
                        let last_node = *accepted_nodes.last().unwrap();
                        if let (Some(st_kv), Some(st_sc), Some(lkv), Some(lsc)) = (
                            kv_st.comp_kv_state.as_ref(),
                            kv_st.comp_sc_state.as_ref(),
                            kv_st.last_comp_kv.as_ref(),
                            kv_st.last_comp_sc.as_ref(),
                        ) {
                            spark_cuda_memcpy_d2d_async(
                                st_kv.ptr,
                                (lkv.ptr as *const u8).add(last_node * f32_row) as *const c_void,
                                f32_row,
                                stream,
                            );
                            spark_cuda_memcpy_d2d_async(
                                st_sc.ptr,
                                (lsc.ptr as *const u8).add(last_node * f32_row) as *const c_void,
                                f32_row,
                                stream,
                            );
                        }
                    }
                }
            }
            // 3. Compact main_hiddens rows for accepted_nodes into [0..n_commit] (always safe since node >= d!)
            let mh_stride = self.cfg.dspark_target_layer_ids.len() * self.cfg.hidden_size * 2;
            for (d, &node) in accepted_nodes.iter().enumerate() {
                if node != d {
                    spark_cuda_memcpy_d2d_async(
                        (self.scratch.main_hiddens.ptr as *mut u8).add(d * mh_stride) as *mut c_void,
                        (self.scratch.main_hiddens.ptr as *const u8).add(node * mh_stride) as *const c_void,
                        mh_stride,
                        stream,
                    );
                }
            }
        }
    }

    /// Restore exact ratio-2 Compressor partial state + Engram history after accepting `n_commit` verified tokens!
    pub fn commit_verify_state(&mut self, start_pos: usize, n_commit: usize) {
        let end_pos = start_pos + n_commit;
        if let Some(ref mut eh) = self.engram_hash {
            eh.truncate(end_pos);
        }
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

/// Output of Markov-Branching Tree-DSpark drafting (`T <= 8`, `tokens[0] = cur_tok`, `parents[0] = -1`).
pub struct DSparkTreeDraft {
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
    pub is_linear: bool,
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
    pub head_fp4_w: Option<DeviceBuf>, // [vocab_local, 2560] MXFP4 (4x smaller than BF16 head -> 4x faster draft head!)
    pub head_fp4_s: Option<DeviceBuf>, // [vocab_local, 160] UE8M0 scales
    pub markov_fp8_w: Option<DeviceBuf>, // [vocab_local, 256] FP8 (8.2 MB -> 100% L2 resident, ZERO acceptance loss!)
    pub markov_fp8_s: Option<DeviceBuf>, // [vocab_local, 8] UE8M0 scales
    pub attn_graphs: Vec<Option<CudaGraphExec>>,
    pub ffn_graphs: Vec<Option<CudaGraphExec>>,
    pub graphs_warmed: bool,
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
            block_logits: DeviceBuf::alloc_zeroed(cfg.dspark_block_size.max(8) * layout.vocab_local * 4),
            head_fp4_w: None,
            head_fp4_s: None,
            markov_fp8_w: None,
            markov_fp8_s: None,
            attn_graphs: vec![None; cfg.num_nextn_predict_layers],
            ffn_graphs: vec![None; cfg.num_nextn_predict_layers],
            graphs_warmed: false,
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

    /// Pre-quantize DSpark's draft head (331->88 MB) & Markov head (16.5->4.1 MB L2-resident!) once at startup!
    pub fn init_mxfp4_head(&mut self, head_w: &DeviceBuf, stream: CudaStream) {
        let vl = self.layout.vocab_local;
        if self.head_fp4_w.is_none() {
            let h_dim = self.cfg.hidden_size;
            let hw = DeviceBuf::alloc(vl * (h_dim / 2));
            let hs = DeviceBuf::alloc(vl * (h_dim / 32));
            unsafe {
                fuego_launch_ds_quant_bf16_to_mxfp4(
                    head_w.ptr,
                    hw.ptr as *mut u8,
                    hs.ptr as *mut u8,
                    vl as i32,
                    h_dim as i32,
                    stream,
                );
            }
            self.head_fp4_w = Some(hw);
            self.head_fp4_s = Some(hs);
        }
        if self.markov_fp8_w.is_none() {
            let mr = self.cfg.dspark_markov_rank;
            let mw = DeviceBuf::alloc(vl * mr);
            let ms = DeviceBuf::alloc(vl * (mr / 32));
            unsafe {
                fuego_launch_ds_quant_bf16_to_fp8_1x32(
                    self.markov_head.ptr,
                    mw.ptr,
                    ms.ptr as *mut u8,
                    vl as i32,
                    mr as i32,
                    stream,
                );
            }
            self.markov_fp8_w = Some(mw);
            self.markov_fp8_s = Some(ms);
        }
        unsafe { spark_cuda_stream_sync(stream); }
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

    /// Shared 3-layer DSpark CUDA-graphed forward pass + MXFP4 base logits (`self.block_logits [bs, vocab_local]`).
    /// When `pending_prev_n > 0`, projects ALL `pending_prev_n + 1` accepted `main_hiddens` in ONE single
    /// `main_proj` call (halving `78.6 MB` DRAM traffic per round!) and scatters `0..pending_prev_n` into `kv_windows`.
    #[allow(clippy::too_many_arguments)]
    fn run_dspark_backbone_and_logits(
        &mut self,
        last_token_id: u32,
        main_hidden_ptr: *const c_void, // [pending_prev_n + 1, 15360] BF16
        pending_prev_n: usize,          // number of prior accepted rows before `start_pos`
        start_pos: usize,
        embed_w: &DeviceBuf,
        head_w: &DeviceBuf,
        cos_win: *const f32,
        sin_win: *const f32,
        scratch: &mut DsScratch,
        rdma: &mut Option<&mut RdmaGroup>,
        stream: CudaStream,
    ) -> usize {
        let bs = std::env::var("FUEGO_DSPARK_DRAFT_LEN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(1, 7))
            .unwrap_or(self.cfg.dspark_block_size);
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

        // 1. Project ALL (pending_prev_n + 1) main_hiddens in ONE single 78.6 MB main_proj call!
        let n_proj = pending_prev_n + 1;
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
                n_proj as i32,
                stream,
            );
            fuego_launch_ds_rmsnorm(
                self.main_x_buf.ptr,
                self.main_norm.ptr,
                self.main_x_buf.ptr,
                n_proj as i32,
                h_dim as i32,
                norm_eps,
                stream,
            );
            if pending_prev_n > 0 {
                let prev_start = start_pos - pending_prev_n;
                fuego_launch_ds_fill_pos_pre(
                    scratch.pos_ids_dev.ptr as *mut i32,
                    scratch.pre_mix.ptr as *mut f32,
                    prev_start as i32,
                    pending_prev_n as i32,
                    self.cfg.hc_mult as i32,
                    stream,
                );
                for (si, layer) in self.layers.iter().enumerate() {
                    fuego_launch_ds_fp8_ue8m0_gemm(
                        layer.wkv.w.ptr,
                        layer.wkv.s.ptr as *const u8,
                        self.main_x_buf.ptr,
                        scratch.kv_cur.ptr,
                        layer.wkv.m as i32,
                        layer.wkv.k as i32,
                        pending_prev_n as i32,
                        stream,
                    );
                    fuego_launch_ds_rmsnorm(scratch.kv_cur.ptr, layer.kv_norm.ptr, scratch.kv_cur.ptr, pending_prev_n as i32, head_dim as i32, norm_eps, stream);
                    fuego_launch_ds_rope_complex(scratch.kv_cur.ptr, cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32, pending_prev_n as i32, 1, head_dim as i32, rope_dim as i32, 0, stream);
                    fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, (pending_prev_n * head_dim) as i32, stream);
                    fuego_launch_ds_scatter_window_kv_linear(
                        scratch.kv_cur.ptr,
                        self.kv_windows[si].ptr,
                        prev_start as i32,
                        pending_prev_n as i32,
                        win as i32,
                        head_dim as i32,
                        stream,
                    );
                }
                spark_cuda_memcpy_d2d_async(
                    self.main_x_buf.ptr,
                    (self.main_x_buf.ptr as *const u8).add(pending_prev_n * h_dim * 2) as *const c_void,
                    h_dim * 2,
                    stream,
                );
            }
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
        unsafe {
            fuego_launch_ds_fill_pos_pre(
                scratch.pos_ids_dev.ptr as *mut i32,
                scratch.pre_mix.ptr as *mut f32,
                (start_pos + 1) as i32,
                bs as i32,
                self.cfg.hc_mult as i32,
                stream,
            );
            fuego_launch_ds_fill_latent_pos(
                scratch.latent_pos_ids_dev.ptr as *mut i32,
                start_pos as i32,
                1,
                1,
                stream,
            );
        }

        let n_hist = win.min(start_pos + 1);
        let meta_host: [i32; 6] = [0, 0, 0, 0, start_pos as i32, n_hist as i32];
        scratch.step_meta_dev.copy_from_slice(unsafe {
            std::slice::from_raw_parts(meta_host.as_ptr() as *const u8, 24)
        });

        // 2. Run 3 DSpark stages (mtp.0..2) -- captured as 6 Split CUDA Graphs on TP4 after warmup round 0!
        let use_ds_graph = self.layout.tp_size == 4 && rdma.is_some() && self.graphs_warmed;
        for si in 0..self.layers.len() {
            let layer = &self.layers[si];
            if use_ds_graph {
                if let Some(a_exec) = self.attn_graphs[si] {
                    unsafe {
                        assert_eq!(spark_cuda_graph_launch(a_exec, stream), 0);
                        spark_cuda_stream_sync(stream);
                    }
                } else {
                    unsafe {
                        assert_eq!(spark_cuda_graph_begin(stream), 0);
                        fuego_launch_ds_mhc_mix_sinkhorn_bf16(
                            scratch.h_stream.ptr, layer.hc_attn_fn.ptr,
                            layer.hc_attn_scale.ptr as *const f32, layer.hc_attn_base.ptr as *const f32,
                            scratch.pre_mix_next.ptr as *mut f32, scratch.post_mix.ptr as *mut f32,
                            scratch.comb_mix.ptr as *mut f32,
                            bs as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream,
                        );
                        fuego_launch_ds_mhc_pre_norm_dual(
                            scratch.h_stream.ptr, scratch.pre_mix.ptr as *const f32,
                            layer.attn_norm.ptr, scratch.x_norm.ptr, scratch.x_norm_f16.ptr, bs as i32, h_dim as i32, norm_eps, stream,
                        );
                        fuego_launch_ds_fp8_ue8m0_gemm(layer.wkv.w.ptr, layer.wkv.s.ptr as *const u8, self.main_x_buf.ptr, scratch.kv_cur.ptr, layer.wkv.m as i32, layer.wkv.k as i32, 1, stream);
                        fuego_launch_ds_rmsnorm(scratch.kv_cur.ptr, layer.kv_norm.ptr, scratch.kv_cur.ptr, 1, head_dim as i32, norm_eps, stream);
                        fuego_launch_ds_rope_complex(scratch.kv_cur.ptr, cos_win, sin_win, scratch.latent_pos_ids_dev.ptr as *const i32, 1, 1, head_dim as i32, rope_dim as i32, 0, stream);
                        fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, head_dim as i32, stream);
                        fuego_launch_ds_dspark_scatter_and_topk_meta(
                            scratch.kv_cur.ptr, self.kv_windows[si].ptr,
                            scratch.topk_idxs_dev.ptr as *mut i32,
                            scratch.step_meta_dev.ptr as *const i32,
                            win as i32, bs as i32, head_dim as i32, if si == 0 { 1 } else { 0 }, stream,
                        );
                        fuego_launch_ds_fp8_ue8m0_gemm_f16in(layer.wq_a.w.ptr, layer.wq_a.s.ptr as *const u8, scratch.x_norm_f16.ptr, scratch.qr.ptr, layer.wq_a.m as i32, layer.wq_a.k as i32, bs as i32, stream);
                        fuego_launch_ds_rmsnorm(scratch.qr.ptr, layer.q_norm.ptr, scratch.qr.ptr, bs as i32, self.cfg.q_lora_rank as i32, norm_eps, stream);
                        fuego_launch_ds_fp8_ue8m0_gemm(layer.wq_b.w.ptr, layer.wq_b.s.ptr as *const u8, scratch.qr.ptr, scratch.q.ptr, layer.wq_b.m as i32, layer.wq_b.k as i32, bs as i32, stream);
                        fuego_launch_ds_rope_complex(scratch.q.ptr, cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32, bs as i32, self.layout.n_q_local as i32, head_dim as i32, rope_dim as i32, 0, stream);
                        fuego_launch_ds_fp8_ue8m0_gemm_f16in(layer.wkv.w.ptr, layer.wkv.s.ptr as *const u8, scratch.x_norm_f16.ptr, scratch.kv_cur.ptr, layer.wkv.m as i32, layer.wkv.k as i32, bs as i32, stream);
                        fuego_launch_ds_rmsnorm(scratch.kv_cur.ptr, layer.kv_norm.ptr, scratch.kv_cur.ptr, bs as i32, head_dim as i32, norm_eps, stream);
                        fuego_launch_ds_rope_complex(scratch.kv_cur.ptr, cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32, bs as i32, 1, head_dim as i32, rope_dim as i32, 0, stream);
                        fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, (bs * head_dim) as i32, stream);
                        fuego_launch_ds_dspark_mla_fused_meta(
                            scratch.q.ptr, self.kv_windows[si].ptr, scratch.kv_cur.ptr,
                            layer.attn_sink.ptr as *const f32, scratch.topk_idxs_dev.ptr as *const i32,
                            cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32,
                            scratch.step_meta_dev.ptr as *const i32, scratch.attn_out.ptr,
                            bs as i32, self.layout.n_q_local as i32, win as i32, rope_dim as i32, softmax_scale, stream,
                        );
                        fuego_launch_ds_grouped_wo_a_fp8(layer.wo_a.w.ptr, layer.wo_a.s.ptr as *const u8, scratch.attn_out.ptr, scratch.wo_a_out.ptr, bs as i32, self.layout.n_o_groups_local as i32, self.cfg.o_lora_rank as i32, group_in as i32, stream);
                        fuego_launch_ds_fp8_ue8m0_gemm(layer.wo_b.w.ptr, layer.wo_b.s.ptr as *const u8, scratch.wo_a_out.ptr, scratch.sub_out.ptr, layer.wo_b.m as i32, layer.wo_b.k as i32, bs as i32, stream);
                        crate::tp::uma_stage_2hop_async(rdma.as_deref().unwrap(), scratch.sub_out.ptr, 0, (bs * h_dim) as i32, stream);
                        let mut a_exec: CudaGraphExec = std::ptr::null_mut();
                        assert_eq!(spark_cuda_graph_end_instantiate(stream, &mut a_exec), 0);
                        assert_eq!(spark_cuda_graph_launch(a_exec, stream), 0);
                        spark_cuda_stream_sync(stream);
                        self.attn_graphs[si] = Some(a_exec);
                    }
                }
                let (rx1, rx2, rx3) = crate::tp::uma_exchange_4(rdma.as_deref_mut().unwrap(), 0, bs * h_dim * 2);
                if let Some(f_exec) = self.ffn_graphs[si] {
                    unsafe {
                        assert_eq!(spark_cuda_graph_launch(f_exec, stream), 0);
                        spark_cuda_stream_sync(stream);
                    }
                } else {
                    unsafe {
                        assert_eq!(spark_cuda_graph_begin(stream), 0);
                        fuego_launch_ds_mhc_post_combine_tp4(scratch.sub_out.ptr, rx1, rx2, rx3, scratch.h_stream.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream_alt.ptr, bs as i32, h_dim as i32, stream);
                        fuego_launch_ds_mhc_mix_sinkhorn_bf16(scratch.h_stream_alt.ptr, layer.hc_ffn_fn.ptr, layer.hc_ffn_scale.ptr as *const f32, layer.hc_ffn_base.ptr as *const f32, scratch.pre_mix.ptr as *mut f32, scratch.post_mix.ptr as *mut f32, scratch.comb_mix.ptr as *mut f32, bs as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream);
                        fuego_launch_ds_mhc_pre_norm_dual(scratch.h_stream_alt.ptr, scratch.pre_mix_next.ptr as *const f32, layer.ffn_norm.ptr, scratch.x_norm.ptr, scratch.x_norm_f16.ptr, bs as i32, h_dim as i32, norm_eps, stream);
                        fuego_launch_ds_bf16_linear(layer.gate_w.ptr, scratch.x_norm.ptr, scratch.gate_scores.ptr as *mut f32, std::ptr::null_mut(), layer.n_routed_experts as i32, h_dim as i32, bs as i32, 1.0, stream);
                        fuego_launch_ds_moe_gate(scratch.gate_scores.ptr as *const f32, layer.gate_bias.ptr as *const f32, scratch.moe_ids.ptr as *mut i32, scratch.moe_weights.ptr as *mut f32, bs as i32, layer.n_routed_experts as i32, layer.top_k as i32, 1.0, self.cfg.routed_scaling_factor, 1, stream);
                        fuego_launch_ds_mxfp4_moe_f16in(layer.w1_all.ptr as *const u8, layer.s1_all.ptr as *const u8, layer.w3_all.ptr as *const u8, layer.s3_all.ptr as *const u8, layer.w2_all.ptr as *const u8, layer.s2_all.ptr as *const u8, scratch.x_norm_f16.ptr, scratch.moe_ids.ptr as *const i32, scratch.moe_weights.ptr as *const f32, scratch.moe_mid.ptr, scratch.sub_out.ptr, bs as i32, layer.top_k as i32, h_dim as i32, self.layout.inter_local as i32, self.cfg.swiglu_limit, stream);
                        fuego_launch_ds_shared_mlp_accum_f16in(layer.sh_w1.w.ptr, layer.sh_w1.s.ptr as *const u8, layer.sh_w3.w.ptr, layer.sh_w3.s.ptr as *const u8, layer.sh_w2.w.ptr, layer.sh_w2.s.ptr as *const u8, scratch.x_norm_f16.ptr, scratch.sh_gate.ptr, scratch.sub_out.ptr, self.layout.inter_local as i32, h_dim as i32, bs as i32, self.cfg.swiglu_limit, stream);
                        crate::tp::uma_stage_2hop_async(rdma.as_deref().unwrap(), scratch.sub_out.ptr, 2, (bs * h_dim) as i32, stream);
                        let mut f_exec: CudaGraphExec = std::ptr::null_mut();
                        assert_eq!(spark_cuda_graph_end_instantiate(stream, &mut f_exec), 0);
                        assert_eq!(spark_cuda_graph_launch(f_exec, stream), 0);
                        spark_cuda_stream_sync(stream);
                        self.ffn_graphs[si] = Some(f_exec);
                    }
                }
                let (frx1, frx2, frx3) = crate::tp::uma_exchange_4(rdma.as_deref_mut().unwrap(), 2, bs * h_dim * 2);
                unsafe {
                    fuego_launch_ds_mhc_post_combine_tp4(scratch.sub_out.ptr, frx1, frx2, frx3, scratch.h_stream_alt.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream.ptr, bs as i32, h_dim as i32, stream);
                }
                continue;
            }
            let topk = n_hist + bs;
            if si == 0 {
                unsafe {
                    fuego_launch_ds_dspark_fill_topk(scratch.topk_idxs_dev.ptr as *mut i32, n_hist as i32, win as i32, bs as i32, stream);
                }
            }
            unsafe {
                fuego_launch_ds_mhc_mix_sinkhorn_bf16(scratch.h_stream.ptr, layer.hc_attn_fn.ptr, layer.hc_attn_scale.ptr as *const f32, layer.hc_attn_base.ptr as *const f32, scratch.pre_mix_next.ptr as *mut f32, scratch.post_mix.ptr as *mut f32, scratch.comb_mix.ptr as *mut f32, bs as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream);
                fuego_launch_ds_mhc_pre_norm(scratch.h_stream.ptr, scratch.pre_mix.ptr as *const f32, layer.attn_norm.ptr, scratch.x_norm.ptr, bs as i32, h_dim as i32, norm_eps, stream);
                fuego_launch_ds_fp8_ue8m0_gemm(layer.wkv.w.ptr, layer.wkv.s.ptr as *const u8, self.main_x_buf.ptr, scratch.kv_cur.ptr, layer.wkv.m as i32, layer.wkv.k as i32, 1, stream);
                fuego_launch_ds_rmsnorm(scratch.kv_cur.ptr, layer.kv_norm.ptr, scratch.kv_cur.ptr, 1, head_dim as i32, norm_eps, stream);
                fuego_launch_ds_rope_complex(scratch.kv_cur.ptr, cos_win, sin_win, scratch.latent_pos_ids_dev.ptr as *const i32, 1, 1, head_dim as i32, rope_dim as i32, 0, stream);
                fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, head_dim as i32, stream);
                spark_cuda_memcpy_d2d_async((self.kv_windows[si].ptr as *mut u8).add((start_pos % win) * head_dim * 2) as *mut c_void, scratch.kv_cur.ptr, head_dim * 2, stream);

                fuego_launch_ds_fp8_ue8m0_gemm(layer.wq_a.w.ptr, layer.wq_a.s.ptr as *const u8, scratch.x_norm.ptr, scratch.qr.ptr, layer.wq_a.m as i32, layer.wq_a.k as i32, bs as i32, stream);
                fuego_launch_ds_rmsnorm(scratch.qr.ptr, layer.q_norm.ptr, scratch.qr.ptr, bs as i32, self.cfg.q_lora_rank as i32, norm_eps, stream);
                fuego_launch_ds_fp8_ue8m0_gemm(layer.wq_b.w.ptr, layer.wq_b.s.ptr as *const u8, scratch.qr.ptr, scratch.q.ptr, layer.wq_b.m as i32, layer.wq_b.k as i32, bs as i32, stream);
                fuego_launch_ds_rope_complex(scratch.q.ptr, cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32, bs as i32, self.layout.n_q_local as i32, head_dim as i32, rope_dim as i32, 0, stream);

                fuego_launch_ds_fp8_ue8m0_gemm(layer.wkv.w.ptr, layer.wkv.s.ptr as *const u8, scratch.x_norm.ptr, scratch.kv_cur.ptr, layer.wkv.m as i32, layer.wkv.k as i32, bs as i32, stream);
                fuego_launch_ds_rmsnorm(scratch.kv_cur.ptr, layer.kv_norm.ptr, scratch.kv_cur.ptr, bs as i32, head_dim as i32, norm_eps, stream);
                fuego_launch_ds_rope_complex(scratch.kv_cur.ptr, cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32, bs as i32, 1, head_dim as i32, rope_dim as i32, 0, stream);
                fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, (bs * head_dim) as i32, stream);

                fuego_launch_ds_sparse_mla_attn_dual_fused(scratch.q.ptr, self.kv_windows[si].ptr, scratch.kv_cur.ptr, layer.attn_sink.ptr as *const f32, scratch.topk_idxs_dev.ptr as *const i32, cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32, scratch.attn_out.ptr, bs as i32, self.layout.n_q_local as i32, topk as i32, win as i32, rope_dim as i32, softmax_scale, stream);
                fuego_launch_ds_grouped_wo_a_fp8(layer.wo_a.w.ptr, layer.wo_a.s.ptr as *const u8, scratch.attn_out.ptr, scratch.wo_a_out.ptr, bs as i32, self.layout.n_o_groups_local as i32, self.cfg.o_lora_rank as i32, group_in as i32, stream);
                fuego_launch_ds_fp8_ue8m0_gemm(layer.wo_b.w.ptr, layer.wo_b.s.ptr as *const u8, scratch.wo_a_out.ptr, scratch.sub_out.ptr, layer.wo_b.m as i32, layer.wo_b.k as i32, bs as i32, stream);
            }
            if let Some(grp) = rdma.as_deref_mut() {
                if self.layout.tp_size == 4 {
                    let (rx1, rx2, rx3) = crate::tp::uma_allreduce_4_exchange(grp, scratch.sub_out.ptr, 0, bs * h_dim, stream);
                    unsafe {
                        fuego_launch_ds_mhc_post_combine_tp4(scratch.sub_out.ptr, rx1, rx2, rx3, scratch.h_stream.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream_alt.ptr, bs as i32, h_dim as i32, stream);
                    }
                } else {
                    unsafe { spark_cuda_stream_sync(stream) };
                    let mut host = vec![0u16; bs * h_dim];
                    unsafe { spark_cuda_memcpy_d2h(host.as_mut_ptr() as *mut c_void, scratch.sub_out.ptr, host.len() * 2) };
                    grp.allreduce_bf16(&mut host, 0);
                    unsafe {
                        spark_cuda_memcpy_h2d(scratch.sub_out.ptr, host.as_ptr() as *const c_void, host.len() * 2);
                        fuego_launch_ds_mhc_post_combine(scratch.sub_out.ptr, scratch.h_stream.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream_alt.ptr, bs as i32, h_dim as i32, stream);
                    }
                }
            } else {
                unsafe {
                    fuego_launch_ds_mhc_post_combine(scratch.sub_out.ptr, scratch.h_stream.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream_alt.ptr, bs as i32, h_dim as i32, stream);
                }
            }
            unsafe {
                fuego_launch_ds_mhc_mix_sinkhorn_bf16(scratch.h_stream_alt.ptr, layer.hc_ffn_fn.ptr, layer.hc_ffn_scale.ptr as *const f32, layer.hc_ffn_base.ptr as *const f32, scratch.pre_mix.ptr as *mut f32, scratch.post_mix.ptr as *mut f32, scratch.comb_mix.ptr as *mut f32, bs as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream);
                fuego_launch_ds_mhc_pre_norm(scratch.h_stream_alt.ptr, scratch.pre_mix_next.ptr as *const f32, layer.ffn_norm.ptr, scratch.x_norm.ptr, bs as i32, h_dim as i32, norm_eps, stream);
                fuego_launch_ds_bf16_linear(layer.gate_w.ptr, scratch.x_norm.ptr, scratch.gate_scores.ptr as *mut f32, std::ptr::null_mut(), layer.n_routed_experts as i32, h_dim as i32, bs as i32, 1.0, stream);
                fuego_launch_ds_moe_gate(scratch.gate_scores.ptr as *const f32, layer.gate_bias.ptr as *const f32, scratch.moe_ids.ptr as *mut i32, scratch.moe_weights.ptr as *mut f32, bs as i32, layer.n_routed_experts as i32, layer.top_k as i32, 1.0, self.cfg.routed_scaling_factor, 1, stream);
                fuego_launch_ds_mxfp4_moe(layer.w1_all.ptr as *const u8, layer.s1_all.ptr as *const u8, layer.w3_all.ptr as *const u8, layer.s3_all.ptr as *const u8, layer.w2_all.ptr as *const u8, layer.s2_all.ptr as *const u8, scratch.x_norm.ptr, scratch.moe_ids.ptr as *const i32, scratch.moe_weights.ptr as *const f32, scratch.moe_mid.ptr, scratch.sub_out.ptr, bs as i32, layer.top_k as i32, h_dim as i32, self.layout.inter_local as i32, self.cfg.swiglu_limit, stream);
                fuego_launch_ds_shared_mlp_accum(layer.sh_w1.w.ptr, layer.sh_w1.s.ptr as *const u8, layer.sh_w3.w.ptr, layer.sh_w3.s.ptr as *const u8, layer.sh_w2.w.ptr, layer.sh_w2.s.ptr as *const u8, scratch.x_norm.ptr, scratch.sh_gate.ptr, scratch.sub_out.ptr, self.layout.inter_local as i32, h_dim as i32, bs as i32, self.cfg.swiglu_limit, stream);
            }
            if let Some(grp) = rdma.as_deref_mut() {
                if self.layout.tp_size == 4 {
                    let (rx1, rx2, rx3) = crate::tp::uma_allreduce_4_exchange(grp, scratch.sub_out.ptr, 2, bs * h_dim, stream);
                    unsafe {
                        fuego_launch_ds_mhc_post_combine_tp4(scratch.sub_out.ptr, rx1, rx2, rx3, scratch.h_stream_alt.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream.ptr, bs as i32, h_dim as i32, stream);
                    }
                } else {
                    unsafe { spark_cuda_stream_sync(stream) };
                    let mut host = vec![0u16; bs * h_dim];
                    unsafe { spark_cuda_memcpy_d2h(host.as_mut_ptr() as *mut c_void, scratch.sub_out.ptr, host.len() * 2) };
                    grp.allreduce_bf16(&mut host, 0);
                    unsafe {
                        spark_cuda_memcpy_h2d(scratch.sub_out.ptr, host.as_ptr() as *const c_void, host.len() * 2);
                        fuego_launch_ds_mhc_post_combine(scratch.sub_out.ptr, scratch.h_stream_alt.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream.ptr, bs as i32, h_dim as i32, stream);
                    }
                }
            } else {
                unsafe {
                    fuego_launch_ds_mhc_post_combine(scratch.sub_out.ptr, scratch.h_stream_alt.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream.ptr, bs as i32, h_dim as i32, stream);
                }
            }
        }
        self.graphs_warmed = true;

        if self.head_fp4_w.is_none() || self.markov_fp8_w.is_none() {
            self.init_mxfp4_head(head_w, stream);
        }
        unsafe {
            fuego_launch_ds_hc_collapse(scratch.h_stream.ptr, scratch.pre_mix.ptr as *const f32, scratch.x_norm.ptr, bs as i32, h_dim as i32, 0, stream);
            fuego_launch_ds_rmsnorm(scratch.x_norm.ptr, self.final_norm.ptr, scratch.sub_out.ptr, bs as i32, h_dim as i32, norm_eps, stream);
            fuego_launch_ds_mxfp4_linear_f32(
                self.head_fp4_w.as_ref().unwrap().ptr as *const u8,
                self.head_fp4_s.as_ref().unwrap().ptr as *const u8,
                scratch.sub_out.ptr,
                self.block_logits.ptr as *mut f32,
                self.layout.vocab_local as i32,
                h_dim as i32,
                bs as i32,
                stream,
            );
        }
        bs
    }

    /// Run one linear DSpark block-diffusion draft step (`block_size = 5`) at `start_pos > 0`.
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
        let bs = self.run_dspark_backbone_and_logits(
            last_token_id, main_hidden_ptr, 0, start_pos, embed_w, head_w,
            cos_win, sin_win, scratch, &mut rdma, stream,
        );
        let h_dim = self.cfg.hidden_size;
        let vl = self.layout.vocab_local;
        let mr = self.cfg.dspark_markov_rank;
        let use_markov_fp8 = std::env::var("FUEGO_DSPARK_MARKOV_FP8").map(|v| v != "0").unwrap_or(true);
        let mut out_tokens = Vec::with_capacity(bs);
        let mut out_confs = Vec::with_capacity(bs);
        let mut prev_tok = last_token_id;
        let mut id_buf = [0u8; 4];
        let mut val_buf = [0u8; 4];
        let mut conf_buf = [0u8; 4];
        for step in 0..bs {
            let emb_ptr = unsafe { (self.markov_embed.ptr as *const u8).add((prev_tok as usize) * mr * 2) as *const c_void };
            let base_ptr = unsafe { (self.block_logits.ptr as *const f32).add(step * vl) };
            let x_ptr = unsafe { (scratch.x_norm.ptr as *const u8).add(step * h_dim * 2) as *const c_void };
            unsafe {
                if use_markov_fp8 {
                    fuego_launch_ds_dspark_markov_fp8_argmax(
                        self.markov_fp8_w.as_ref().unwrap().ptr,
                        self.markov_fp8_s.as_ref().unwrap().ptr as *const u8,
                        emb_ptr,
                        base_ptr,
                        vl as i32,
                        mr as i32,
                        scratch.argmax_id.ptr as *mut i32,
                        scratch.argmax_val.ptr as *mut f32,
                        stream,
                    );
                } else {
                    fuego_launch_ds_bf16_linear(self.markov_head.ptr, emb_ptr, self.markov_logits.ptr as *mut f32, std::ptr::null_mut(), vl as i32, mr as i32, 1, 1.0, stream);
                    fuego_launch_ds_add_argmax_f32(base_ptr, self.markov_logits.ptr as *const f32, vl as i32, scratch.argmax_id.ptr as *mut i32, scratch.argmax_val.ptr as *mut f32, stream);
                }
                fuego_launch_ds_dspark_conf_dot(x_ptr, emb_ptr, self.conf_proj.ptr, h_dim as i32, mr as i32, scratch.gate_scores.ptr as *mut f32, stream);
                spark_cuda_stream_sync(stream);
            }
            unsafe {
                spark_cuda_memcpy_d2h(id_buf.as_mut_ptr() as *mut c_void, scratch.argmax_id.ptr, 4);
                spark_cuda_memcpy_d2h(val_buf.as_mut_ptr() as *mut c_void, scratch.argmax_val.ptr, 4);
                spark_cuda_memcpy_d2h(conf_buf.as_mut_ptr() as *mut c_void, scratch.gate_scores.ptr, 4);
            }
            let local_tok = (self.layout.vocab_start + i32::from_le_bytes(id_buf) as usize) as u32;
            let best_v = f32::from_le_bytes(val_buf);
            let next_tok = if let Some(grp) = rdma.as_deref_mut() {
                grp.allreduce_argmax_f32(local_tok, best_v, 0).0
            } else {
                local_tok
            };
            out_tokens.push(next_tok);
            out_confs.push(f32::from_le_bytes(conf_buf));
            prev_tok = next_tok;
        }
        (out_tokens, out_confs)
    }

    /// Novel Spark-Adaptive Deep Speculation + Zero-Extra-Forward-Pass Markov-Branching Tree-DSpark!
    /// - Single-pass `main_proj` over all `pending_prev_n + 1` accepted rows (halves 78.6 MB DRAM read).
    /// - Margin-adaptive budget: uncertain steps (`margins[0] < tree_margin` or `k_ver <= 3`) branch up to `max_nodes` (8);
    ///   confident linear steps extend up to `T <= 12` via suffix match (amortizing Spark's fixed 15 ms dense+RDMA tax!),
    ///   or stay at 6 nodes when confident with no suffix match.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_tree(
        &mut self,
        last_token_id: u32,
        main_hidden_ptr: *const c_void,
        pending_prev_n: usize,
        start_pos: usize,
        embed_w: &DeviceBuf,
        head_w: &DeviceBuf,
        cos_win: *const f32,
        sin_win: *const f32,
        scratch: &mut DsScratch,
        mut rdma: Option<&mut RdmaGroup>,
        stream: CudaStream,
        conf_thresh: f32,
        tree_margin: f32,
        max_nodes: usize,
        enable_copy_ext: bool,
        full_seq: &[u32],
    ) -> DSparkTreeDraft {
        let bs = self.run_dspark_backbone_and_logits(
            last_token_id, main_hidden_ptr, pending_prev_n, start_pos, embed_w, head_w,
            cos_win, sin_win, scratch, &mut rdma, stream,
        );
        let h_dim = self.cfg.hidden_size;
        let vl = self.layout.vocab_local;
        let mr = self.cfg.dspark_markov_rank;
        let max_n = max_nodes.clamp(2, 8);
        let max_copy_t: usize = std::env::var("FUEGO_DSPARK_COPY_MAX_T")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8)
            .clamp(6, 12);

        let mut trunk = Vec::with_capacity(bs);
        let mut alts = Vec::with_capacity(bs);
        let mut margins = Vec::with_capacity(bs);
        let mut confs = Vec::with_capacity(bs);
        let mut prev_tok = last_token_id;
        let mut ids2_buf = [0u8; 8];
        let mut vals2_buf = [0u8; 8];
        let mut conf_buf = [0u8; 4];

        for step in 0..bs {
            let emb_ptr = unsafe { (self.markov_embed.ptr as *const u8).add((prev_tok as usize) * mr * 2) as *const c_void };
            let base_ptr = unsafe { (self.block_logits.ptr as *const f32).add(step * vl) };
            let x_ptr = unsafe { (scratch.x_norm.ptr as *const u8).add(step * h_dim * 2) as *const c_void };
            unsafe {
                fuego_launch_ds_dspark_markov_fp8_top2(
                    self.markov_fp8_w.as_ref().unwrap().ptr,
                    self.markov_fp8_s.as_ref().unwrap().ptr as *const u8,
                    emb_ptr,
                    base_ptr,
                    vl as i32,
                    mr as i32,
                    scratch.argmax_id.ptr as *mut i32,
                    scratch.argmax_val.ptr as *mut f32,
                    stream,
                );
                fuego_launch_ds_dspark_conf_dot(x_ptr, emb_ptr, self.conf_proj.ptr, h_dim as i32, mr as i32, scratch.gate_scores.ptr as *mut f32, stream);
                spark_cuda_stream_sync(stream);
                spark_cuda_memcpy_d2h(ids2_buf.as_mut_ptr() as *mut c_void, scratch.argmax_id.ptr, 8);
                spark_cuda_memcpy_d2h(vals2_buf.as_mut_ptr() as *mut c_void, scratch.argmax_val.ptr, 8);
                spark_cuda_memcpy_d2h(conf_buf.as_mut_ptr() as *mut c_void, scratch.gate_scores.ptr, 4);
            }
            let l1_id = (self.layout.vocab_start + i32::from_le_bytes([ids2_buf[0], ids2_buf[1], ids2_buf[2], ids2_buf[3]]) as usize) as u32;
            let l2_id = (self.layout.vocab_start + i32::from_le_bytes([ids2_buf[4], ids2_buf[5], ids2_buf[6], ids2_buf[7]]) as usize) as u32;
            let l1_v = f32::from_le_bytes([vals2_buf[0], vals2_buf[1], vals2_buf[2], vals2_buf[3]]);
            let l2_v = f32::from_le_bytes([vals2_buf[4], vals2_buf[5], vals2_buf[6], vals2_buf[7]]);
            let ((t1, v1), (t2, v2)) = if let Some(grp) = rdma.as_deref_mut() {
                grp.allreduce_top2_f32((l1_id, l1_v), (l2_id, l2_v), 0)
            } else {
                ((l1_id, l1_v), (l2_id, l2_v))
            };
            trunk.push(t1);
            alts.push(t2);
            margins.push(v1 - v2);
            confs.push(f32::from_le_bytes(conf_buf));
            prev_tok = t1;
        }

        let mut k_ver = trunk.len();
        if conf_thresh > -1e8 {
            for j in 1..trunk.len() {
                if confs[j] < conf_thresh {
                    k_ver = j;
                    break;
                }
            }
        }
        k_ver = k_ver.min(max_n - 1);

        let mut tokens = Vec::with_capacity(max_copy_t);
        let mut parents = Vec::with_capacity(max_copy_t);
        tokens.push(last_token_id);
        parents.push(-1i32);
        for j in 0..k_ver {
            tokens.push(trunk[j]);
            parents.push(j as i32);
        }

        // First: on high-confidence full-trunk steps, check extended 3-gram suffix match up to T<=12!
        let mut did_copy_ext = false;
        if enable_copy_ext && k_ver == bs && margins[0] >= 1.5 && tokens.len() >= 4 && full_seq.len() >= 6 {
            let tail3 = &tokens[tokens.len() - 3..];
            let h_end = full_seq.len() - 3;
            for pos in (0..h_end).rev() {
                if full_seq[pos..pos + 3] == *tail3 {
                    let avail = (full_seq.len() - (pos + 3)).min(max_copy_t - tokens.len());
                    for j in 0..avail {
                        let par = (tokens.len() - 1) as i32;
                        tokens.push(full_seq[pos + 3 + j]);
                        parents.push(par);
                    }
                    did_copy_ext = avail > 0;
                    break;
                }
            }
        }

        // Spark Margin-Adaptive Tree Budget (all 1-pass T <= 8 -> ~36-39 ms verify!):
        // - Any uncertain early step (any margin in 0..3 < tree_margin or k_ver <= 3): branch up to max_n (8)
        // - Fully confident trunk with no tight margins: stay lean at 6 linear nodes (~36.4 ms!)
        let step_budget = if did_copy_ext {
            tokens.len()
        } else if k_ver <= 3 || (0..k_ver.min(3)).any(|p| margins[p] < tree_margin) {
            max_n
        } else {
            tokens.len()
        };

        let mut is_linear = true;
        if !did_copy_ext && tokens.len() < step_budget {
            let mut cands: Vec<(f32, usize)> = (0..k_ver)
                .filter(|&p| margins[p] < tree_margin && alts[p] != trunk[p])
                .map(|p| (margins[p] + 0.35 * (p as f32), p))
                .collect();
            cands.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut id1_buf = [0u8; 4];
            let mut val1_buf = [0u8; 4];
            for &(_, p) in &cands {
                if tokens.len() >= step_budget {
                    break;
                }
                let alt_tok = alts[p];
                let alt_node = tokens.len();
                tokens.push(alt_tok);
                parents.push(p as i32);
                is_linear = false;

                let mut chain_tok = alt_tok;
                let mut chain_parent = alt_node;
                let max_cont = if p == 0 && margins[0] < 1.2 { 2usize } else { 1usize };
                for d in 1..=max_cont {
                    if p + d >= bs || tokens.len() >= step_budget {
                        break;
                    }
                    let emb_ptr = unsafe { (self.markov_embed.ptr as *const u8).add((chain_tok as usize) * mr * 2) as *const c_void };
                    let base_ptr = unsafe { (self.block_logits.ptr as *const f32).add((p + d) * vl) };
                    unsafe {
                        fuego_launch_ds_dspark_markov_fp8_argmax(
                            self.markov_fp8_w.as_ref().unwrap().ptr,
                            self.markov_fp8_s.as_ref().unwrap().ptr as *const u8,
                            emb_ptr,
                            base_ptr,
                            vl as i32,
                            mr as i32,
                            scratch.argmax_id.ptr as *mut i32,
                            scratch.argmax_val.ptr as *mut f32,
                            stream,
                        );
                        spark_cuda_stream_sync(stream);
                        spark_cuda_memcpy_d2h(id1_buf.as_mut_ptr() as *mut c_void, scratch.argmax_id.ptr, 4);
                        spark_cuda_memcpy_d2h(val1_buf.as_mut_ptr() as *mut c_void, scratch.argmax_val.ptr, 4);
                    }
                    let lid = (self.layout.vocab_start + i32::from_le_bytes(id1_buf) as usize) as u32;
                    let lv = f32::from_le_bytes(val1_buf);
                    let next_c = if let Some(grp) = rdma.as_deref_mut() {
                        grp.allreduce_argmax_f32(lid, lv, 0).0
                    } else {
                        lid
                    };
                    let c_node = tokens.len();
                    tokens.push(next_c);
                    parents.push(chain_parent as i32);
                    chain_tok = next_c;
                    chain_parent = c_node;
                }
            }
        }

        DSparkTreeDraft { tokens, parents, is_linear }
    }
}
