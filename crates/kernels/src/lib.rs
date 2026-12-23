//! CUDA sm_121a kernels + runtime FFI for Muse Glimmer 1.5 NVFP4 & DFlash2 (v0.2).

use std::ffi::c_void;

pub type CudaStream = *mut c_void;
pub type CudaGraphExec = *mut c_void;

extern "C" {
    pub fn spark_launch_nvfp4_gemm(
        w: *const u8, s: *const c_void, scale2: f32,
        x: *const c_void, y: *mut c_void, m: i32, k: i32, t: i32, stream: CudaStream,
    );
    pub fn spark_launch_nvfp4_fused2_gemm(
        w: *const u8, s: *const c_void,
        m0: i32, s2_0: f32, y0: *mut c_void,
        m1: i32, s2_1: f32, y1: *mut c_void,
        x: *const c_void, k: i32, t: i32, stream: CudaStream,
    );
    pub fn spark_launch_nvfp4_fused3_gemm(
        w: *const u8, s: *const c_void,
        m0: i32, s2_0: f32, y0: *mut c_void,
        m1: i32, s2_1: f32, y1: *mut c_void,
        m2: i32, s2_2: f32, y2: *mut c_void,
        x: *const c_void, k: i32, t: i32, stream: CudaStream,
    );
    pub fn spark_launch_nvfp4_fused4_gemm(
        w: *const u8, s: *const c_void,
        m0: i32, s2_0: f32, y0: *mut c_void,
        m1: i32, s2_1: f32, y1: *mut c_void,
        m2: i32, s2_2: f32, y2: *mut c_void,
        m3: i32, s2_3: f32, y3: *mut c_void,
        x: *const c_void, k: i32, t: i32, stream: CudaStream,
    );
    pub fn spark_launch_nvfp4_embed(
        w: *const u8, s: *const c_void, scale2: f32,
        token_ids: *const u32, out: *mut c_void, t: i32, h: i32,
        apply_rms_norm: i32, eps: f32, stream: CudaStream,
    );
    pub fn spark_launch_rms_norm(
        x: *const c_void, w: *const c_void, y: *mut c_void,
        t: i32, h: i32, eps: f32, mode: i32, stream: CudaStream,
    );
    pub fn spark_launch_residual_add(dst: *mut c_void, src: *const c_void, n: i32, stream: CudaStream);
    pub fn spark_launch_add_bf16(dst: *mut c_void, peer: *const c_void, n: i32, stream: CudaStream);
    pub fn spark_launch_qk_norm_rope_kv_write(
        q: *mut c_void, k_in: *const c_void, v_in: *const c_void,
        k_cache: *mut c_void, v_cache: *mut c_void,
        pos_ids: *const i32, slot_ids: *const i32,
        t: i32, n_q: i32, n_kv: i32, d: i32,
        qk_scale_factor: f32, eps: f32, apply_rope: i32, rope_theta: f32, stream: CudaStream,
    );
    pub fn spark_launch_gqa_attention(
        q: *const c_void, k_cache: *const c_void, v_cache: *const c_void,
        gate: *const c_void, out: *mut c_void,
        pos_ids: *const i32, tree_mask: *const u32,
        prefix_len: i32, t: i32, n_q: i32, n_kv: i32, d: i32,
        sliding_window: i32, attn_scale: f32, stream: CudaStream,
    );
    pub fn spark_launch_gqa_attention_dlen(
        q: *const c_void, k_cache: *const c_void, v_cache: *const c_void,
        gate: *const c_void, out: *mut c_void,
        pos_ids: *const i32, tree_mask: *const u32, d_prefix_len: *const i32,
        t: i32, n_q: i32, n_kv: i32, d: i32,
        sliding_window: i32, attn_scale: f32, stream: CudaStream,
    );
    pub fn spark_launch_flash_gqa_dlen(
        q: *const c_void, k_cache: *const c_void, v_cache: *const c_void,
        gate: *const c_void, out: *mut c_void,
        pos_ids: *const i32, tree_mask: *const u32, d_prefix_len: *const i32,
        t: i32, n_q: i32, n_kv: i32, d: i32,
        sliding_window: i32, attn_scale: f32, stream: CudaStream,
    );
    pub fn spark_launch_qk_norm_rope_kv_write_swa_v3(
        q: *mut c_void, k_in: *const c_void, v_in: *const c_void,
        k_cache: *mut c_void, v_cache: *mut c_void,
        pos_ids: *const i32, slot_ids: *const i32, seq_ids: *const i32,
        t: i32, n_q: i32, n_kv: i32,
        qk_scale_factor: f32, eps: f32, rope_theta: f32, stream: CudaStream,
    );
    pub fn spark_launch_qk_norm_kv_write_nvfp4_v3(
        q: *mut c_void, k_in: *const c_void, v_in: *const c_void,
        k_q: *mut u8, k_s: *mut c_void, v_q: *mut u8, v_s: *mut c_void,
        slot_ids: *const i32, seq_ids: *const i32,
        t: i32, n_q: i32, n_kv: i32, max_seq_stride: i32,
        qk_scale_factor: f32, eps: f32, stream: CudaStream,
    );
    pub fn spark_launch_flash_gqa_swa_v3(
        q: *const c_void, k_cache: *const c_void, v_cache: *const c_void,
        gate: *const c_void, out: *mut c_void,
        pos_ids: *const i32, tree_mask: *const u32, d_prefix_len: *const i32,
        d_seq_ids: *const i32, d_seq_prefix_lens: *const i32, d_seq_local_idx: *const i32,
        t: i32, n_q: i32, n_kv: i32, sliding_window: i32, attn_scale: f32, stream: CudaStream,
    );
    pub fn spark_launch_flash_gqa_nvfp4_v3(
        q: *const c_void, k_q: *const u8, k_s: *const c_void, v_q: *const u8, v_s: *const c_void,
        gate: *const c_void, out: *mut c_void,
        tree_mask: *const u32, d_prefix_len: *const i32,
        d_seq_ids: *const i32, d_seq_prefix_lens: *const i32, d_seq_local_idx: *const i32,
        t: i32, n_q: i32, n_kv: i32, max_seq_stride: i32, attn_scale: f32, stream: CudaStream,
    );
    pub fn spark_launch_add3_bf16_broadcast(
        local_io: *mut c_void, rx1: *const c_void, rx2: *const c_void,
        tx1: *mut c_void, tx2: *mut c_void, n: i32, stream: CudaStream,
    );
    pub fn spark_launch_add4_bf16_inplace(
        local_io: *mut c_void, rx1: *const c_void, rx2: *const c_void, rx3: *const c_void,
        n: i32, stream: CudaStream,
    );
    pub fn spark_launch_broadcast3_bf16(
        src: *const c_void, dst0: *mut c_void, dst1: *mut c_void, dst2: *mut c_void,
        n: i32, stream: CudaStream,
    );
    pub fn spark_launch_fused_tp_post_norm_residual(
        h: *mut c_void, x0: *const c_void, x1: *const c_void, x2: *const c_void, x3: *const c_void,
        w: *const c_void, t: i32, hidden: i32, eps: f32, stream: CudaStream,
    );
    pub fn spark_launch_swiglu(gate: *const c_void, up: *const c_void, out: *mut c_void, n: i32, stream: CudaStream);
    pub fn spark_launch_softcap_logits(
        in_logits: *const c_void, out_f32: *mut f32, n: i32, mult: f32, cap: f32, stream: CudaStream,
    );
    pub fn spark_launch_dflash2_concat5(src: *const c_void, dst: *mut c_void, t: i32, h: i32, stream: CudaStream);
    pub fn spark_launch_bf16_gemm(w: *const c_void, x: *const c_void, y: *mut c_void, m: i32, k: i32, t: i32, stream: CudaStream);
    pub fn spark_launch_dflash2_conv(x: *const c_void, delta: *const c_void, base: *const c_void, res: *const c_void, y: *mut c_void, b: i32, h: i32, side: i32, stream: CudaStream);
    pub fn spark_launch_dflash2_qk_norm_rope(
        q: *mut c_void, k: *mut c_void, v: *const c_void, w_q: *const c_void, w_k: *const c_void,
        k_cache: *mut c_void, v_cache: *mut c_void, pos_ids: *const i32, slot_ids: *const i32,
        t: i32, n_q: i32, n_kv: i32, d: i32, eps: f32, rope_theta: f32, stream: CudaStream,
    );
    pub fn spark_launch_dflash2_attn(
        q_blk: *const c_void, k_ctx: *const c_void, v_ctx: *const c_void, k_blk: *const c_void, v_blk: *const c_void, out: *mut c_void,
        ctx_len: i32, b: i32, n_q: i32, n_kv: i32, d: i32, window: i32, attn_scale: f32, stream: CudaStream,
    );
    pub fn spark_launch_dflash2_attn_dlen(
        q_blk: *const c_void, k_ctx: *const c_void, v_ctx: *const c_void, k_blk: *const c_void, v_blk: *const c_void, out: *mut c_void,
        d_ctx_len: *const i32, b: i32, n_q: i32, n_kv: i32, d: i32, window: i32, attn_scale: f32, stream: CudaStream,
    );
    pub fn spark_launch_dflash2_attn_dlen_slot(
        q_blk: *const c_void, k_ctx: *const c_void, v_ctx: *const c_void, k_blk: *const c_void, v_blk: *const c_void, out: *mut c_void,
        d_ctx_len: *const i32, d_slot_id: *const i32, b: i32, n_q: i32, n_kv: i32, d: i32, window: i32, attn_scale: f32, stream: CudaStream,
    );
    pub fn spark_launch_topk16_f32(logits: *const f32, out_vals: *mut f32, out_ids: *mut u32, b: i32, v: i32, stream: CudaStream);
    pub fn spark_launch_top2_bf16_softcap(
        logits: *const c_void, out_vals: *mut f32, out_ids: *mut u32,
        b: i32, v: i32, mult: f32, cap: f32, stream: CudaStream,
    );
    pub fn spark_launch_argmax_f32(logits: *const f32, out_ids: *mut u32, t: i32, v: i32, stream: CudaStream);
    pub fn spark_launch_argmax_val_f32(logits: *const f32, out_ids: *mut u32, out_vals: *mut f32, t: i32, v: i32, id_offset: i32, stream: CudaStream);

    pub fn spark_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
    pub fn spark_cuda_free(ptr: *mut c_void) -> i32;
    pub fn spark_cuda_host_register(ptr: *mut c_void, bytes: usize) -> i32;
    pub fn spark_cuda_host_unregister(ptr: *mut c_void) -> i32;
    pub fn spark_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn spark_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn spark_cuda_memcpy_d2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn spark_cuda_memcpy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: CudaStream) -> i32;
    pub fn spark_cuda_memcpy_d2h_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: CudaStream) -> i32;
    pub fn spark_cuda_memcpy_d2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: CudaStream) -> i32;
    pub fn spark_cuda_memset(dst: *mut c_void, val: i32, bytes: usize) -> i32;
    pub fn spark_cuda_sync() -> i32;
    pub fn spark_cuda_stream_create(stream: *mut CudaStream) -> i32;
    pub fn spark_cuda_stream_sync(stream: CudaStream) -> i32;
    pub fn spark_cuda_graph_begin(stream: CudaStream) -> i32;
    pub fn spark_cuda_graph_end_instantiate(stream: CudaStream, out_exec: *mut CudaGraphExec) -> i32;
    pub fn spark_cuda_graph_launch(exec: CudaGraphExec, stream: CudaStream) -> i32;
    pub fn spark_cuda_graph_destroy(exec: CudaGraphExec) -> i32;

    fn spark_nvfp4_self_test_and_bench(
        m: i32, k: i32, out_max_rel_err: *mut f32,
        out_ms_t1: *mut f32, out_ms_t8: *mut f32, out_ms_t16: *mut f32, out_gbs_t1: *mut f32,
    ) -> i32;

    // ---- DeepSeek-V4.1-Flash (DS1214) Blackwell sm_121a kernels ----
    pub fn fuego_launch_ds_fp8_ue8m0_gemm(
        w: *const c_void, s: *const u8, x: *const c_void, y: *mut c_void,
        m: i32, k: i32, t: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_shared_mlp_accum(
        w1: *const c_void, s1: *const u8,
        w3: *const c_void, s3: *const u8,
        w2: *const c_void, s2: *const u8,
        x: *const c_void, mid: *mut c_void, out_accum: *mut c_void,
        m_inter: i32, k_hidden: i32, t: i32, swiglu_limit: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mxfp4_moe(
        w1_all: *const u8, s1_all: *const u8,
        w3_all: *const u8, s3_all: *const u8,
        w2_all: *const u8, s2_all: *const u8,
        x: *const c_void, topk_ids: *const i32, topk_weights: *const f32,
        mid_buf: *mut c_void, out: *mut c_void,
        t: i32, top_k: i32, hidden: i32, inter_local: i32, swiglu_limit: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mhc_mix_sinkhorn(
        x: *const c_void, hc_fn: *const f32, hc_scale: *const f32, hc_base: *const f32,
        out_pre: *mut f32, out_post: *mut f32, out_comb: *mut f32,
        t: i32, hc_dim: i32, sinkhorn_iters: i32, norm_eps: f32, hc_eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mhc_mix_sinkhorn_bf16(
        x: *const c_void, hc_fn_bf16: *const c_void, hc_scale: *const f32, hc_base: *const f32,
        out_pre: *mut f32, out_post: *mut f32, out_comb: *mut f32,
        t: i32, hc_dim: i32, sinkhorn_iters: i32, norm_eps: f32, hc_eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mhc_pre_norm(
        x: *const c_void, pre_mix: *const f32, norm_w: *const c_void, y: *mut c_void,
        t: i32, dim: i32, norm_eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mhc_post_combine(
        sub_out: *const c_void, res_in: *const c_void, post: *const f32, comb: *const f32, res_out: *mut c_void,
        t: i32, dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mhc_post_combine_tp4(
        sub_out: *const c_void, rx1: *const c_void, rx2: *const c_void, rx3: *const c_void,
        res_in: *const c_void, post: *const f32, comb: *const f32, res_out: *mut c_void,
        t: i32, dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_moe_gate(
        raw_scores: *const f32, bias: *const f32, out_ids: *mut i32, out_weights: *mut f32,
        t: i32, e: i32, top_k: i32, gate_temp: f32, route_scale: f32, norm_topk_prob: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_sparse_mla_attn(
        q: *const c_void, kv_all: *const c_void, attn_sink: *const f32, topk_idxs: *const i32, out: *mut c_void,
        t: i32, n_heads: i32, topk: i32, softmax_scale: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_sparse_mla_attn_dual(
        q: *const c_void, kv_win: *const c_void, kv_cmp: *const c_void, attn_sink: *const f32,
        topk_idxs: *const i32, out: *mut c_void,
        t: i32, n_heads: i32, topk: i32, win_kv_slots: i32, softmax_scale: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_sparse_mla_attn_dual_fused(
        q: *const c_void, kv_win: *const c_void, kv_cmp: *const c_void, attn_sink: *const f32,
        topk_idxs: *const i32, cos_tab: *const f32, sin_tab: *const f32, pos_ids: *const i32,
        out: *mut c_void,
        t: i32, n_heads: i32, topk: i32, win_kv_slots: i32, rope_dim: i32, softmax_scale: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_engram_gate(
        h: *mut c_void, kv: *const c_void, qk_w: *const c_void,
        t: i32, dim: i32, norm_eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_rope_complex(
        x: *mut c_void, cos_tab: *const f32, sin_tab: *const f32, pos_ids: *const i32,
        t: i32, n_heads: i32, head_dim: i32, rope_dim: i32, inverse: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_act_quant_fp8_inplace(x: *mut c_void, total_elems: i32, stream: CudaStream);
    pub fn fuego_launch_ds_act_quant_fp4_inplace(
        x: *mut c_void, total_elems: i32, group_size: i32, use_e4m3_scale: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_grouped_wo_a_fp8(
        w: *const c_void, s: *const u8, o: *const c_void, out: *mut c_void,
        t: i32, n_groups: i32, o_lora_rank: i32, group_in: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_bf16_linear(
        w: *const c_void, x: *const c_void, y_f32: *mut f32, y_bf16: *mut c_void,
        m: i32, k: i32, t: i32, scale: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_clamped_swiglu(
        gate: *const c_void, up: *const c_void, out: *mut c_void,
        total: i32, swiglu_limit: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_compressor_pool2(
        kv_pair: *const f32, score_pair: *const f32, out_bf16: *mut c_void,
        n_pairs: i32, head_dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_rmsnorm(
        x: *const c_void, w: *const c_void, y: *mut c_void,
        t: i32, dim: i32, eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_hc_expand(x: *const c_void, h: *mut c_void, t: i32, dim: i32, stream: CudaStream);
    pub fn fuego_launch_ds_hc_collapse(
        h: *const c_void, pre_mix: *const f32, y: *mut c_void,
        t: i32, dim: i32, use_mean: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_bf16_add_inplace(dst: *mut c_void, src: *const c_void, total: i32, stream: CudaStream);
    pub fn fuego_launch_ds_engram_dequant(
        w_fp8: *const c_void, s_u8: *const u8, out_bf16: *mut c_void,
        n_rows: i32, head_dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_indexer_score(
        q_idx: *const c_void, k_idx: *const c_void, weights: *const f32, scores_out: *mut f32,
        t: i32, n_heads: i32, cmp_len: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_argmax_f32(
        logits: *const f32, v: i32, out_id: *mut i32, out_val: *mut f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_add_argmax_f32(
        a: *const f32, b: *const f32, v: i32, out_id: *mut i32, out_val: *mut f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_dspark_conf_dot(
        x_coll: *const c_void, m_emb: *const c_void, conf_w: *const c_void,
        h_dim: i32, mr: i32, out_val: *mut f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_fill_pos_pre(
        pos_ids: *mut i32, pre_mix: *mut f32, start_pos: i32, t: i32, hc_mult: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_fill_latent_pos(
        latent_pos_ids: *mut i32, start_pos: i32, n_new: i32, ratio: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_fill_short_topk_idxs(
        out_idxs: *mut i32, start_pos: i32, t: i32, win: i32, win_kv_slots: i32, win_topk: i32,
        compress_ratio: i32, cmp_len: i32, stream: CudaStream,
    );
    pub fn fuego_launch_l2_prefetch(
        ptr0: *const c_void, bytes0: usize,
        ptr1: *const c_void, bytes1: usize,
        ptr2: *const c_void, bytes2: usize,
        ptr3: *const c_void, bytes3: usize,
        stream: CudaStream,
    );
    pub fn fuego_launch_ds_quant_bf16_to_mxfp4(
        src_bf16: *const c_void, out_w: *mut u8, out_s: *mut u8, m: i32, k: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mxfp4_linear_f32(
        w_fp4: *const u8, s_ue8m0: *const u8, x_bf16: *const c_void, y_f32: *mut f32,
        m: i32, k: i32, t: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_dspark_fill_topk(
        out_idxs: *mut i32, n_hist: i32, win: i32, bs: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_scatter_window_kv_meta(
        kv_cur: *const c_void, window_kv: *mut c_void, step_meta: *const i32,
        t: i32, win: i32, head_dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_fill_short_topk_idxs_meta(
        out_idxs: *mut i32, step_meta: *const i32, t: i32, win: i32,
        compress_ratio: i32, max_total_topk: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_sparse_mla_attn_dual_fused_meta(
        q: *const c_void, kv_win: *const c_void, kv_cmp: *const c_void, attn_sink: *const f32,
        topk_idxs: *const i32, cos_tab: *const f32, sin_tab: *const f32, pos_ids: *const i32,
        step_meta: *const i32, out: *mut c_void,
        t: i32, n_heads: i32, win: i32, compress_ratio: i32, rope_dim: i32, softmax_scale: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_dspark_scatter_and_topk_meta(
        kv_cur: *const c_void, kv_win: *mut c_void, topk_idxs: *mut i32, step_meta: *const i32,
        win: i32, bs: i32, head_dim: i32, fill_topk: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_dspark_mla_fused_meta(
        q: *const c_void, kv_win: *const c_void, kv_cur: *const c_void, attn_sink: *const f32,
        topk_idxs: *const i32, cos_tab: *const f32, sin_tab: *const f32, pos_ids: *const i32,
        step_meta: *const i32, out: *mut c_void,
        bs: i32, n_heads: i32, win: i32, rope_dim: i32, softmax_scale: f32, stream: CudaStream,
    );
    #[allow(dead_code)]
    fn fuego_ds_kernels_self_test(
        out_fp8_err: *mut f32, out_moe_err: *mut f32, out_mhc_err: *mut f32, out_attn_err: *mut f32,
        out_moe_us_t1: *mut f32, out_fp8_gbs_t1: *mut f32,
    ) -> i32;
}

pub struct DeviceBuf {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

unsafe impl Send for DeviceBuf {}
unsafe impl Sync for DeviceBuf {}

impl DeviceBuf {
    pub fn alloc(bytes: usize) -> Self {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { spark_cuda_malloc(&mut ptr, bytes.max(16)) };
        assert_eq!(rc, 0, "cudaMalloc({} bytes) failed: {}", bytes, rc);
        Self { ptr, bytes }
    }

    pub fn alloc_zeroed(bytes: usize) -> Self {
        let b = Self::alloc(bytes);
        let rc = unsafe { spark_cuda_memset(b.ptr, 0, bytes) };
        assert_eq!(rc, 0, "cudaMemset failed: {}", rc);
        b
    }

    pub fn copy_from_slice(&self, src: &[u8]) {
        assert!(src.len() <= self.bytes);
        let rc = unsafe { spark_cuda_memcpy_h2d(self.ptr, src.as_ptr() as *const c_void, src.len()) };
        assert_eq!(rc, 0, "cudaMemcpy H2D failed: {}", rc);
    }

    pub fn copy_to_slice(&self, dst: &mut [u8]) {
        assert!(dst.len() <= self.bytes);
        let rc = unsafe { spark_cuda_memcpy_d2h(dst.as_mut_ptr() as *mut c_void, self.ptr, dst.len()) };
        assert_eq!(rc, 0, "cudaMemcpy D2H failed: {}", rc);
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { spark_cuda_free(self.ptr) };
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Nvfp4BenchResult {
    pub max_rel_err: f32,
    pub ms_t1: f32,
    pub ms_t8: f32,
    pub ms_t16: f32,
    pub gbs_t1: f32,
}

pub fn bench_nvfp4_gemm(m: i32, k: i32) -> Nvfp4BenchResult {
    let (mut err, mut t1, mut t8, mut t16, mut gbs) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let rc = unsafe { spark_nvfp4_self_test_and_bench(m, k, &mut err, &mut t1, &mut t8, &mut t16, &mut gbs) };
    assert_eq!(rc, 0, "CUDA benchmark returned error {}", rc);
    Nvfp4BenchResult { max_rel_err: err, ms_t1: t1, ms_t8: t8, ms_t16: t16, gbs_t1: gbs }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_muse_glimmer_nvfp4_shapes_on_gb10() {
        for (name, m, k) in [("muse_tp3_mlp", 6656, 6656), ("muse_full_mlp", 19968, 6656)] {
            let r = bench_nvfp4_gemm(m, k);
            println!(
                "{} ({}x{}): max_rel_err={:.2e} | T1={:.4} ms ({:.1} GB/s) | T8={:.4} ms | T16={:.4} ms",
                name, m, k, r.max_rel_err, r.ms_t1, r.gbs_t1, r.ms_t8, r.ms_t16
            );
            assert!(r.max_rel_err < 1e-2);
        }
    }

    #[test]
    fn test_ds1214_kernels_on_gb10() {
        let (mut fp8_e, mut moe_e, mut mhc_e, mut attn_e, mut moe_us, mut fp8_gbs) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let rc = unsafe {
            fuego_ds_kernels_self_test(&mut fp8_e, &mut moe_e, &mut mhc_e, &mut attn_e, &mut moe_us, &mut fp8_gbs)
        };
        assert_eq!(rc, 0, "DS1214 kernel self-test failed rc={}", rc);
        println!(
            "DS1214 GB10 Kernels: FP8_ue8m0 err={:.2e} ({:.1} GB/s) | MXFP4_MoE_top6 err={:.2e} ({:.1} us/layer) | mHC_Sinkhorn dev={:.2e} | SparseMLA_512 err={:.2e}",
            fp8_e, fp8_gbs, moe_e, moe_us, mhc_e, attn_e
        );
        assert!(fp8_e < 1e-2, "FP8 ue8m0 error too high: {}", fp8_e);
        assert!(moe_e < 1e-2, "MXFP4 MoE error too high: {}", moe_e);
        assert!(mhc_e < 1e-4, "mHC Sinkhorn doubly-stochastic dev too high: {}", mhc_e);
        assert!(attn_e < 5e-3, "Sparse MLA 512 error too high: {}", attn_e);
    }
}
