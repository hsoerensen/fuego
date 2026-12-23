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
}
