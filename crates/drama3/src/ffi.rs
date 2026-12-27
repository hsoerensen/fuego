//! The CUDA kernels of this crate (csrc/).

use fuego_kernels::CudaStream;
use std::ffi::c_void;

extern "C" {
    /// The first CUDA error since the last call.
    #[link_name = "cudaGetLastError"]
    pub fn fuego_cuda_last_error() -> i32;
    // Drama 3 (drama3_kernels.cu). Positions, the sampling step and the RAS window are read from device memory.
    pub fn fuego_launch_d3_embed(frames: *const i32, text: *const c_void, books: *const c_void, out: *mut c_void, t: i32, sem_begin: i32, stream: CudaStream);
    pub fn fuego_launch_d3_shared_input(frames: *const i32, books: *const c_void, out: *mut c_void, t: i32, sem_begin: i32, stream: CudaStream);
    pub fn fuego_launch_d3_tower_embed(
        labels: *const i32, table: *const c_void, extra: *const c_void, out: *mut c_void, t: i32, col: i32, sem_begin: i32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_concat(a: *const c_void, b: *const c_void, out: *mut c_void, t: i32, stream: CudaStream);
    pub fn fuego_launch_d3_conv(x: *const c_void, w: *const c_void, state: *mut c_void, y: *mut c_void, t: i32, stream: CudaStream);
    pub fn fuego_launch_d3_gdn(
        qkv: *const c_void, b: *const c_void, a: *const c_void, a_log: *const c_void, dt_bias: *const c_void,
        state: *mut f32, y: *mut c_void, t: i32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_gated_norm(x: *const c_void, z: *const c_void, w: *const c_void, y: *mut c_void, t: i32, eps: f32, stream: CudaStream);
    pub fn fuego_launch_d3_qk_norm_rope(
        proj: *mut c_void, w_q: *const c_void, w_k: *const c_void, cos_sin: *const f32, k_cache: *mut c_void, v_cache: *mut c_void,
        d_pos: *const i32, t: i32, q_stride: i32, interleaved: i32, eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_attention(
        proj: *const c_void, k_cache: *const c_void, v_cache: *const c_void, out: *mut c_void,
        d_pos: *const i32, t: i32, q_stride: i32, gate_offset: i32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_experts(
        router_logits: *const f32, x: *const c_void, w13: *const u8, s13: *const f32, w2: *const u8, s2: *const f32,
        ids: *mut i32, route: *mut f32, perm: *mut i32, items: *mut i32, xq: *mut u8, xs: *mut f32,
        act: *mut c_void, pair_out: *mut c_void, fault: *mut i32, t: i32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_expert_sum(
        pair_out: *const c_void, shared: *const c_void, gate: *const f32, out: *mut c_void, t: i32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_row(
        w: *const u8, base: *const u8, first: *const i32, esc: *const u32, x: *const c_void, y: *mut c_void, y2: *mut f32, y3: *mut f32,
        m: i32, k: i32, kind: i32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_experts_row(
        router_logits: *const f32, x: *const c_void, w13: *const u8, s13: *const f32, w2: *const u8, s2: *const f32,
        shared_w: *const u8, shared_base: *const u8, shared_first: *const i32, shared_esc: *const u32, shared_act: *const c_void,
        gate: *const f32, ids: *mut i32, route: *mut f32, act: *mut c_void, h: *mut c_void, fault: *mut i32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_tower_input(
        label: *const i32, table: *const c_void, extra: *const c_void, code_norm: *const c_void, x: *const c_void,
        hidden_norm: *const c_void, out: *mut c_void, col: i32, sem_begin: i32, eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_sample(
        logits: *const f32, params: *const c_void, d_step: *const i32, window: *const i32, mass: *mut c_void, frame: *mut i32, top2: *mut f32, fault: *mut i32,
        col: i32, eos: i32, sem_begin: i32, stream: CudaStream,
    ) -> i32;
    // Products that are rounded once (drama3_once.cu).
    #[cfg(test)]
    pub fn cublasLtGetVersion() -> usize;
    pub fn fuego_d3_rounds_between(m: i32, k: i32, t: i32) -> i32;
    pub fn fuego_launch_d3_round(x: *const f32, y: *mut c_void, n: i32, stream: CudaStream);
}
