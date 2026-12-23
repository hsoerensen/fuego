//! Shared zero-copy GPU UMA Tensor-Parallel collective primitives for all Fuego models
//! (Muse-Glimmer, DeepSeek-V4.1-Flash, and future models).
//!
//! Registering RoCEv2 `RdmaGroup` TX/RX ring buffers once via `cudaHostRegister` lets any
//! model write GPU partial activations directly into RDMA slots and fuse the 4-rank reduction
//! directly inside the next GPU kernel (zero D2H, zero H2D, zero CPU BF16 loops), using the
//! bidirectional 2-hop exchange that eliminates 3-to-1 switch incast on both Switch and Ring.

use std::ffi::c_void;

use fuego_kernels::{
    fuego_launch_ds_bf16_add_inplace, fuego_launch_l2_prefetch, spark_cuda_host_register,
    spark_cuda_memcpy_d2d_async, spark_cuda_stream_sync, spark_launch_broadcast3_bf16, CudaStream,
};
use fuego_rdma::{RdmaGroup, Topology};

/// Whether `grp` should use Switch 1-Hop Direct UMA (all 3 peers in 1 hop, zero Hop-2 latency!)
/// instead of 2-Hop Bidirectional Ring. Override with `FUEGO_RDMA_ALGO=2hop` to benchmark both.
#[inline]
pub fn use_switch_1hop_uma(grp: &RdmaGroup) -> bool {
    static FORCE_2HOP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let f2 = *FORCE_2HOP.get_or_init(|| {
        std::env::var("FUEGO_RDMA_ALGO").ok().as_deref() == Some("2hop")
    });
    !f2 && grp.world_size == 4 && grp.topo == Topology::Switch && grp.peers[(grp.rank + 2) % 4].is_some()
}

/// Register all peer RDMA TX and RX buffers in `grp` as zero-copy GPU UMA memory.
pub fn register_rdma_group_uma(grp: &RdmaGroup) {
    for p in grp.peers.iter().flatten() {
        let (tx_p, bytes) = p.tx_base();
        let (rx_p, _) = p.rx_base();
        unsafe {
            assert_eq!(spark_cuda_host_register(tx_p, bytes), 0, "cudaHostRegister tx failed");
            assert_eq!(spark_cuda_host_register(rx_p, bytes), 0, "cudaHostRegister rx failed");
        }
    }
}

/// Broadcast `src_gpu` (`n_elems` BF16) from GPU directly into peer UMA TX slots on `stream`,
/// without synchronizing yet (safe to capture inside a CUDA Graph!).
/// Uses 3-peer 1-Hop Direct on Switch and 2-neighbor 2-Hop Bidirectional on DirectRing.
#[inline]
pub unsafe fn uma_stage_2hop_async(
    grp: &RdmaGroup,
    src_gpu: *const c_void,
    slot: usize,
    n_elems: i32,
    stream: CudaStream,
) {
    if use_switch_1hop_uma(grp) {
        let (tx1, tx2, tx3) = grp.uma_1hop_tx_slots(slot);
        spark_launch_broadcast3_bf16(src_gpu, tx1, tx2, tx3, n_elems, stream);
    } else {
        let (tx_l, tx_r) = grp.uma_2hop_tx_slots(slot);
        spark_launch_broadcast3_bf16(src_gpu, tx_l, tx_r, std::ptr::null_mut(), n_elems, stream);
    }
}

/// Execute the UMA RDMA exchange matching `uma_stage_2hop_async` (1-Hop Direct on Switch, 2-Hop on Ring).
#[inline]
pub fn uma_exchange_4(
    grp: &mut RdmaGroup,
    slot: usize,
    bytes: usize,
) -> (*const c_void, *const c_void, *const c_void) {
    if use_switch_1hop_uma(grp) {
        grp.exchange_uma_1hop(slot, bytes)
    } else {
        grp.exchange_uma_2hop(slot, bytes)
    }
}

/// Fire non-blocking throttled Blackwell `prefetch.global.L2` for up to 4 weight tensors on `pf_stream`
/// (capped to ~4 MB so prefetch completes inside the ~18-30 us RDMA window with zero NIC contention!).
#[inline]
pub unsafe fn launch_l2_prefetch_4(pf: &[(*const c_void, usize)], pf_stream: CudaStream) {
    static DISABLE_L2PF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *DISABLE_L2PF.get_or_init(|| {
        std::env::var("FUEGO_L2PF").ok().as_deref() == Some("0")
    });
    if off || pf.is_empty() || pf_stream.is_null() {
        return;
    }
    let (p0, b0) = pf.get(0).copied().unwrap_or((std::ptr::null(), 0));
    let (p1, b1) = pf.get(1).copied().unwrap_or((std::ptr::null(), 0));
    let (p2, b2) = pf.get(2).copied().unwrap_or((std::ptr::null(), 0));
    let (p3, b3) = pf.get(3).copied().unwrap_or((std::ptr::null(), 0));
    fuego_launch_l2_prefetch(p0, b0, p1, b1, p2, b2, p3, b3, pf_stream);
}

/// Stage `src_gpu` (`n_elems` BF16) to peer UMA TX slots, synchronize `stream`, optionally
/// kick off overlapped Blackwell L2 weight prefetch on `pf_stream`, and execute the Switch 1-Hop
/// or Ring 2-Hop RDMA exchange. Returns `(rx1, rx2, rx3)` GPU-readable pointers.
#[inline]
pub fn uma_allreduce_4_exchange_pf(
    grp: &mut RdmaGroup,
    src_gpu: *const c_void,
    slot: usize,
    n_elems: usize,
    stream: CudaStream,
    pf_stream: CudaStream,
    pf_weights: &[(*const c_void, usize)],
) -> (*const c_void, *const c_void, *const c_void) {
    unsafe {
        uma_stage_2hop_async(grp, src_gpu, slot, n_elems as i32, stream);
        spark_cuda_stream_sync(stream);
        launch_l2_prefetch_4(pf_weights, pf_stream);
    }
    uma_exchange_4(grp, slot, n_elems * 2)
}

/// Stage `src_gpu` (`n_elems` BF16) to neighbor UMA TX slots, synchronize `stream`, and execute
/// the 2-hop bidirectional RDMA exchange. Returns `(rx_left, rx_right, rx_opp)` GPU-readable pointers.
#[inline]
pub fn uma_allreduce_4_exchange(
    grp: &mut RdmaGroup,
    src_gpu: *const c_void,
    slot: usize,
    n_elems: usize,
    stream: CudaStream,
) -> (*const c_void, *const c_void, *const c_void) {
    uma_allreduce_4_exchange_pf(grp, src_gpu, slot, n_elems, stream, std::ptr::null_mut(), &[])
}

/// Bandwidth-optimal 4-node GPU-UMA Ring Reduce-Scatter + AllGather for large prefill tensors (`T >= 64`).
/// Sends 1.5x payload total (vs 3.0x on 1-Hop Direct) with ZERO 3-to-1 switch incast, ZERO CPU BF16 math,
/// and automatic chunking under the 8 MB RDMA slot cap! Works identically on both Switch and DirectRing.
pub fn uma_allreduce_4_ring_bw_inplace(
    grp: &mut RdmaGroup,
    buf_gpu: *mut c_void,
    total_elems: usize,
    stream: CudaStream,
) {
    debug_assert_eq!(grp.world_size, 4);
    let rank = grp.rank;
    let left = (rank + 3) % 4;
    let right = (rank + 1) % 4;
    // Max 4M elems per quarter = 8 MB; use 3.75M elems/quarter = 7.5 MB -> 15M elems/super-chunk (30 MB!)
    const MAX_SUPER_ELEMS: usize = 15 * 1024 * 1024;
    let mut base_el = 0usize;
    while base_el < total_elems {
        let chunk_el = (total_elems - base_el).min(MAX_SUPER_ELEMS);
        let q_base = chunk_el / 4;
        let q_rem = chunk_el % 4;
        let mut q_off = [0usize; 4];
        let mut q_len = [0usize; 4];
        let mut acc = base_el;
        for q in 0..4 {
            let l = q_base + if q < q_rem { 1 } else { 0 };
            q_off[q] = acc;
            q_len[q] = l;
            acc += l;
        }

        // 1. Reduce-Scatter (3 steps clockwise -> right, slots 0, 1, 2)
        for s in 0..3 {
            let send_q = (rank + 3 - s) % 4;
            let recv_q = (rank + 6 - s) % 4;
            let send_bytes = q_len[send_q] * 2;
            let recv_bytes = q_len[recv_q] * 2;
            let seq = grp.seq;
            grp.seq += 1;
            let p_right = grp.peers[right].as_ref().unwrap();
            let p_left = grp.peers[left].as_ref().unwrap();
            unsafe {
                let src = (buf_gpu as *const u8).add(q_off[send_q] * 2) as *const c_void;
                spark_cuda_memcpy_d2d_async(p_right.tx_slot(s), src, send_bytes, stream);
                spark_cuda_stream_sync(stream);
            }
            p_right.write_slot(s, send_bytes, seq);
            p_left.wait_slot(s, recv_bytes, seq);
            unsafe {
                let dst = (buf_gpu as *mut u8).add(q_off[recv_q] * 2) as *mut c_void;
                fuego_launch_ds_bf16_add_inplace(dst, p_left.rx_slot(s), q_len[recv_q] as i32, stream);
            }
        }

        // 2. AllGather (3 steps clockwise -> right, slots 3, 6, 7 - completely disjoint from Engram slots 4, 5!)
        const AG_SLOTS: [usize; 3] = [3, 6, 7];
        for s in 0..3 {
            let send_q = (rank + 4 - s) % 4;
            let recv_q = (rank + 3 - s) % 4;
            let slot = AG_SLOTS[s];
            let send_bytes = q_len[send_q] * 2;
            let recv_bytes = q_len[recv_q] * 2;
            let seq = grp.seq;
            grp.seq += 1;
            let p_right = grp.peers[right].as_ref().unwrap();
            let p_left = grp.peers[left].as_ref().unwrap();
            unsafe {
                let src = (buf_gpu as *const u8).add(q_off[send_q] * 2) as *const c_void;
                spark_cuda_memcpy_d2d_async(p_right.tx_slot(slot), src, send_bytes, stream);
                spark_cuda_stream_sync(stream);
            }
            p_right.write_slot(slot, send_bytes, seq);
            p_left.wait_slot(slot, recv_bytes, seq);
            unsafe {
                let dst = (buf_gpu as *mut u8).add(q_off[recv_q] * 2) as *mut c_void;
                spark_cuda_memcpy_d2d_async(dst, p_left.rx_slot(slot), recv_bytes, stream);
            }
        }

        base_el += chunk_el;
    }
}
