//! Shared zero-copy GPU UMA Tensor-Parallel collective primitives for all Fuego models
//! (Muse-Glimmer, DeepSeek-V4.1-Flash, and future models).
//!
//! Registering RoCEv2 `RdmaGroup` TX/RX ring buffers once via `cudaHostRegister` lets any
//! model write GPU partial activations directly into RDMA slots and fuse the 4-rank reduction
//! directly inside the next GPU kernel (zero D2H, zero H2D, zero CPU BF16 loops), using the
//! bidirectional 2-hop exchange that eliminates 3-to-1 switch incast on both Switch and Ring.

use std::ffi::c_void;

use fuego_kernels::{
    fuego_launch_ds_bf16_add_inplace, fuego_launch_ds_bf16_to_wire_fp8,
    fuego_launch_ds_wire_fp8_reduce_bf16, fuego_launch_l2_prefetch, spark_cuda_host_register,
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

/// Bandwidth-optimal Full-Duplex Bidirectional 4-node GPU-UMA Ring Reduce-Scatter + AllGather for large prefill tensors (`T >= 64`).
/// Splits each chunk into Half A (clockwise: send right / recv left) and Half B (counter-clockwise: send left / recv right)
/// simultaneously on disjoint peer links. When `FUEGO_RDMA_PREFILL_FP8` is enabled (default on for `total_elems >= 32K`),
/// packs BF16 directly into block-32 MXFP8 wire payloads (1.94x less RDMA traffic + zero separate D2D copy!).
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
    static USE_FP8_WIRE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let fp8_wire = *USE_FP8_WIRE.get_or_init(|| {
        std::env::var("FUEGO_RDMA_PREFILL_FP8").map(|v| v != "0").unwrap_or(true)
    }) && total_elems >= 32 * 1024 && (total_elems % 32) == 0;

    if fp8_wire {
        let wire_sz = |n: usize| -> usize { n + (n >> 5) };
        let split4_32 = |start: usize, len: usize| -> ([usize; 4], [usize; 4]) {
            let nblk = len / 32;
            let qb = nblk / 4;
            let qr = nblk % 4;
            let mut off = [0usize; 4];
            let mut qlen = [0usize; 4];
            let mut acc = start;
            for q in 0..4 {
                let l = (qb + if q < qr { 1 } else { 0 }) * 32;
                off[q] = acc;
                qlen[q] = l;
                acc += l;
            }
            (off, qlen)
        };

        // CRS812 Switch 1-Hop Direct Reduce-Scatter + AllGather (ONLY 2 RDMA hops + 2 GPU syncs vs 6 in Ring!)
        if use_switch_1hop_uma(grp) {
            // Each quarter <= 7.6M wire-FP8 elems -> 4 quarters = 28M elems (~5,460 tokens!) in 1 chunk!
            const MAX_SW_FP8: usize = 28 * 1024 * 1024;
            let mut base_el = 0usize;
            while base_el < total_elems {
                let chunk_el = (total_elems - base_el).min(MAX_SW_FP8);
                let (q_off, q_len) = split4_32(base_el, chunk_el);

                // Step 1: 1-Hop Reduce-Scatter (send quarter p directly to peer p over dual 200G rails!)
                let seq_rs = grp.seq;
                grp.seq += 1;
                unsafe {
                    for p in 0..4 {
                        if p != rank && q_len[p] > 0 {
                            let peer = grp.peers[p].as_ref().unwrap();
                            let src = (buf_gpu as *const u8).add(q_off[p] * 2) as *const c_void;
                            fuego_launch_ds_bf16_to_wire_fp8(src, peer.tx_slot(0), q_len[p] as i32, stream);
                        }
                    }
                    spark_cuda_stream_sync(stream);
                }
                for p in 0..4 {
                    if p != rank && q_len[p] > 0 {
                        grp.peers[p].as_ref().unwrap().write_slot(0, wire_sz(q_len[p]), seq_rs);
                    }
                }
                let my_n = q_len[rank];
                for p in 0..4 {
                    if p != rank && my_n > 0 {
                        grp.peers[p].as_ref().unwrap().wait_slot(0, wire_sz(my_n), seq_rs);
                    }
                }
                // Reduce all 3 peers' FP8 wire buffers into my quarter + quantize reduced quarter ONCE for AllGather!
                let seq_ag = grp.seq;
                grp.seq += 1;
                if my_n > 0 {
                    let my_dst = unsafe { (buf_gpu as *mut u8).add(q_off[rank] * 2) as *mut c_void };
                    let first_p = if rank == 0 { 1 } else { 0 };
                    let first_tx = grp.peers[first_p].as_ref().unwrap().tx_slot(1);
                    unsafe {
                        for p in 0..4 {
                            if p != rank {
                                let rx = grp.peers[p].as_ref().unwrap().rx_slot(0);
                                fuego_launch_ds_wire_fp8_reduce_bf16(my_dst, rx, my_n as i32, 0, stream);
                            }
                        }
                        fuego_launch_ds_bf16_to_wire_fp8(my_dst as *const c_void, first_tx, my_n as i32, stream);
                        for p in 0..4 {
                            if p != rank && p != first_p {
                                spark_cuda_memcpy_d2d_async(
                                    grp.peers[p].as_ref().unwrap().tx_slot(1),
                                    first_tx as *const c_void,
                                    wire_sz(my_n),
                                    stream,
                                );
                            }
                        }
                        spark_cuda_stream_sync(stream);
                    }
                }
                // Step 2: 1-Hop AllGather (broadcast my reduced quarter directly to all 3 peers simultaneously!)
                for p in 0..4 {
                    if p != rank && my_n > 0 {
                        grp.peers[p].as_ref().unwrap().write_slot(1, wire_sz(my_n), seq_ag);
                    }
                }
                for p in 0..4 {
                    if p != rank && q_len[p] > 0 {
                        grp.peers[p].as_ref().unwrap().wait_slot(1, wire_sz(q_len[p]), seq_ag);
                    }
                }
                unsafe {
                    for p in 0..4 {
                        if p != rank && q_len[p] > 0 {
                            let dst = (buf_gpu as *mut u8).add(q_off[p] * 2) as *mut c_void;
                            let rx = grp.peers[p].as_ref().unwrap().rx_slot(1);
                            fuego_launch_ds_wire_fp8_reduce_bf16(dst, rx, q_len[p] as i32, 1, stream);
                        }
                    }
                }
                base_el += chunk_el;
            }
            return;
        }

        // 8 MB slot holds up to 7.6M wire-FP8 elems per quarter -> 8 quarters = 60M elems (11,700 tokens!) in 1 chunk!
        const MAX_SUPER_FP8: usize = 56 * 1024 * 1024;
        let mut base_el = 0usize;
        while base_el < total_elems {
            let chunk_el = (total_elems - base_el).min(MAX_SUPER_FP8);
            let half_a_el = (chunk_el / 2) & !31usize;
            let half_b_el = chunk_el - half_a_el;

            let (qa_off, qa_len) = split4_32(base_el, half_a_el);
            let (qb_off, qb_len) = split4_32(base_el + half_a_el, half_b_el);

            // 1. Full-Duplex FP8 Wire Reduce-Scatter (slots 0, 1, 2)
            for s in 0..3 {
                let send_qa = (rank + 3 - s) % 4;
                let recv_qa = (rank + 6 - s) % 4;
                let send_qb = (rank + 1 + s) % 4;
                let recv_qb = (rank + 2 + s) % 4;
                let na = qa_len[send_qa];
                let rna = qa_len[recv_qa];
                let nb = qb_len[send_qb];
                let rnb = qb_len[recv_qb];
                let seq = grp.seq;
                grp.seq += 1;
                let p_right = grp.peers[right].as_ref().unwrap();
                let p_left = grp.peers[left].as_ref().unwrap();
                unsafe {
                    if na > 0 {
                        let src_a = (buf_gpu as *const u8).add(qa_off[send_qa] * 2) as *const c_void;
                        fuego_launch_ds_bf16_to_wire_fp8(src_a, p_right.tx_slot(s), na as i32, stream);
                    }
                    if nb > 0 {
                        let src_b = (buf_gpu as *const u8).add(qb_off[send_qb] * 2) as *const c_void;
                        fuego_launch_ds_bf16_to_wire_fp8(src_b, p_left.tx_slot(s), nb as i32, stream);
                    }
                    spark_cuda_stream_sync(stream);
                }
                if na > 0 { p_right.write_slot(s, wire_sz(na), seq); }
                if nb > 0 { p_left.write_slot(s, wire_sz(nb), seq); }
                if rna > 0 { p_left.wait_slot(s, wire_sz(rna), seq); }
                if rnb > 0 { p_right.wait_slot(s, wire_sz(rnb), seq); }
                unsafe {
                    if rna > 0 {
                        let dst_a = (buf_gpu as *mut u8).add(qa_off[recv_qa] * 2) as *mut c_void;
                        fuego_launch_ds_wire_fp8_reduce_bf16(dst_a, p_left.rx_slot(s), rna as i32, 0, stream);
                    }
                    if rnb > 0 {
                        let dst_b = (buf_gpu as *mut u8).add(qb_off[recv_qb] * 2) as *mut c_void;
                        fuego_launch_ds_wire_fp8_reduce_bf16(dst_b, p_right.rx_slot(s), rnb as i32, 0, stream);
                    }
                }
            }

            // 2. Full-Duplex FP8 Wire AllGather (slots 3, 6, 7) with GPU-unpack / NIC-forward overlap!
            const AG_SLOTS: [usize; 3] = [3, 6, 7];
            let mut deferred_unpack: Vec<(usize, *const c_void, usize)> = Vec::with_capacity(6);
            for s in 0..3 {
                let send_qa = (rank + 4 - s) % 4;
                let recv_qa = (rank + 3 - s) % 4;
                let send_qb = (rank + s) % 4;
                let recv_qb = (rank + 1 + s) % 4;
                let slot = AG_SLOTS[s];
                let na = qa_len[send_qa];
                let rna = qa_len[recv_qa];
                let nb = qb_len[send_qb];
                let rnb = qb_len[recv_qb];
                let seq = grp.seq;
                grp.seq += 1;
                let p_right = grp.peers[right].as_ref().unwrap();
                let p_left = grp.peers[left].as_ref().unwrap();
                if s == 0 {
                    unsafe {
                        if na > 0 {
                            let src_a = (buf_gpu as *const u8).add(qa_off[send_qa] * 2) as *const c_void;
                            fuego_launch_ds_bf16_to_wire_fp8(src_a, p_right.tx_slot(slot), na as i32, stream);
                        }
                        if nb > 0 {
                            let src_b = (buf_gpu as *const u8).add(qb_off[send_qb] * 2) as *const c_void;
                            fuego_launch_ds_bf16_to_wire_fp8(src_b, p_left.tx_slot(slot), nb as i32, stream);
                        }
                        spark_cuda_stream_sync(stream);
                    }
                } else {
                    // Forward received FP8 wire buffer on CPU UMA (ZERO GPU sync, ZERO blocking on unpack!)
                    let prev = AG_SLOTS[s - 1];
                    unsafe {
                        if na > 0 {
                            std::ptr::copy_nonoverlapping(
                                p_left.rx_slot(prev) as *const u8,
                                p_right.tx_slot(slot) as *mut u8,
                                wire_sz(na),
                            );
                        }
                        if nb > 0 {
                            std::ptr::copy_nonoverlapping(
                                p_right.rx_slot(prev) as *const u8,
                                p_left.tx_slot(slot) as *mut u8,
                                wire_sz(nb),
                            );
                        }
                    }
                }
                if na > 0 { p_right.write_slot(slot, wire_sz(na), seq); }
                if nb > 0 { p_left.write_slot(slot, wire_sz(nb), seq); }
                // Overlap previous step's GPU BF16 unpack with THIS step's NIC wire transfer!
                for (off_el, rx_ptr, n_el) in deferred_unpack.drain(..) {
                    unsafe {
                        let dst = (buf_gpu as *mut u8).add(off_el * 2) as *mut c_void;
                        fuego_launch_ds_wire_fp8_reduce_bf16(dst, rx_ptr, n_el as i32, 1, stream);
                    }
                }
                if rna > 0 { p_left.wait_slot(slot, wire_sz(rna), seq); }
                if rnb > 0 { p_right.wait_slot(slot, wire_sz(rnb), seq); }
                if rna > 0 { deferred_unpack.push((qa_off[recv_qa], p_left.rx_slot(slot), rna)); }
                if rnb > 0 { deferred_unpack.push((qb_off[recv_qb], p_right.rx_slot(slot), rnb)); }
            }
            for (off_el, rx_ptr, n_el) in deferred_unpack.drain(..) {
                unsafe {
                    let dst = (buf_gpu as *mut u8).add(off_el * 2) as *mut c_void;
                    fuego_launch_ds_wire_fp8_reduce_bf16(dst, rx_ptr, n_el as i32, 1, stream);
                }
            }
            base_el += chunk_el;
        }
        return;
    }

    // Exact BF16 fallback (when FUEGO_RDMA_PREFILL_FP8=0 or small tensor)
    const MAX_SUPER_ELEMS: usize = 30 * 1024 * 1024;
    let mut base_el = 0usize;
    while base_el < total_elems {
        let chunk_el = (total_elems - base_el).min(MAX_SUPER_ELEMS);
        let half_a_el = chunk_el / 2;
        let half_b_el = chunk_el - half_a_el;

        let split4 = |start: usize, len: usize| -> ([usize; 4], [usize; 4]) {
            let qb = len / 4;
            let qr = len % 4;
            let mut off = [0usize; 4];
            let mut qlen = [0usize; 4];
            let mut acc = start;
            for q in 0..4 {
                let l = qb + if q < qr { 1 } else { 0 };
                off[q] = acc;
                qlen[q] = l;
                acc += l;
            }
            (off, qlen)
        };
        let (qa_off, qa_len) = split4(base_el, half_a_el);
        let (qb_off, qb_len) = split4(base_el + half_a_el, half_b_el);

        // 1. Full-Duplex Reduce-Scatter (3 steps: Half A clockwise -> right, Half B counter-clockwise -> left, slots 0, 1, 2)
        for s in 0..3 {
            let send_qa = (rank + 3 - s) % 4;
            let recv_qa = (rank + 6 - s) % 4;
            let send_qb = (rank + 1 + s) % 4;
            let recv_qb = (rank + 2 + s) % 4;
            let send_bytes_a = qa_len[send_qa] * 2;
            let recv_bytes_a = qa_len[recv_qa] * 2;
            let send_bytes_b = qb_len[send_qb] * 2;
            let recv_bytes_b = qb_len[recv_qb] * 2;
            let seq = grp.seq;
            grp.seq += 1;
            let p_right = grp.peers[right].as_ref().unwrap();
            let p_left = grp.peers[left].as_ref().unwrap();
            unsafe {
                if send_bytes_a > 0 {
                    let src_a = (buf_gpu as *const u8).add(qa_off[send_qa] * 2) as *const c_void;
                    spark_cuda_memcpy_d2d_async(p_right.tx_slot(s), src_a, send_bytes_a, stream);
                }
                if send_bytes_b > 0 {
                    let src_b = (buf_gpu as *const u8).add(qb_off[send_qb] * 2) as *const c_void;
                    spark_cuda_memcpy_d2d_async(p_left.tx_slot(s), src_b, send_bytes_b, stream);
                }
                spark_cuda_stream_sync(stream);
            }
            // Launch BOTH directions simultaneously (full-duplex wire utilization!)
            if send_bytes_a > 0 {
                p_right.write_slot(s, send_bytes_a, seq);
            }
            if send_bytes_b > 0 {
                p_left.write_slot(s, send_bytes_b, seq);
            }
            if recv_bytes_a > 0 {
                p_left.wait_slot(s, recv_bytes_a, seq);
            }
            if recv_bytes_b > 0 {
                p_right.wait_slot(s, recv_bytes_b, seq);
            }
            unsafe {
                if recv_bytes_a > 0 {
                    let dst_a = (buf_gpu as *mut u8).add(qa_off[recv_qa] * 2) as *mut c_void;
                    fuego_launch_ds_bf16_add_inplace(dst_a, p_left.rx_slot(s), qa_len[recv_qa] as i32, stream);
                }
                if recv_bytes_b > 0 {
                    let dst_b = (buf_gpu as *mut u8).add(qb_off[recv_qb] * 2) as *mut c_void;
                    fuego_launch_ds_bf16_add_inplace(dst_b, p_right.rx_slot(s), qb_len[recv_qb] as i32, stream);
                }
            }
        }

        // 2. Full-Duplex AllGather (3 steps: Half A clockwise -> right, Half B counter-clockwise -> left, slots 3, 6, 7)
        const AG_SLOTS: [usize; 3] = [3, 6, 7];
        for s in 0..3 {
            let send_qa = (rank + 4 - s) % 4;
            let recv_qa = (rank + 3 - s) % 4;
            let send_qb = (rank + s) % 4;
            let recv_qb = (rank + 1 + s) % 4;
            let slot = AG_SLOTS[s];
            let send_bytes_a = qa_len[send_qa] * 2;
            let recv_bytes_a = qa_len[recv_qa] * 2;
            let send_bytes_b = qb_len[send_qb] * 2;
            let recv_bytes_b = qb_len[recv_qb] * 2;
            let seq = grp.seq;
            grp.seq += 1;
            let p_right = grp.peers[right].as_ref().unwrap();
            let p_left = grp.peers[left].as_ref().unwrap();
            unsafe {
                if send_bytes_a > 0 {
                    let src_a = (buf_gpu as *const u8).add(qa_off[send_qa] * 2) as *const c_void;
                    spark_cuda_memcpy_d2d_async(p_right.tx_slot(slot), src_a, send_bytes_a, stream);
                }
                if send_bytes_b > 0 {
                    let src_b = (buf_gpu as *const u8).add(qb_off[send_qb] * 2) as *const c_void;
                    spark_cuda_memcpy_d2d_async(p_left.tx_slot(slot), src_b, send_bytes_b, stream);
                }
                spark_cuda_stream_sync(stream);
            }
            if send_bytes_a > 0 {
                p_right.write_slot(slot, send_bytes_a, seq);
            }
            if send_bytes_b > 0 {
                p_left.write_slot(slot, send_bytes_b, seq);
            }
            if recv_bytes_a > 0 {
                p_left.wait_slot(slot, recv_bytes_a, seq);
            }
            if recv_bytes_b > 0 {
                p_right.wait_slot(slot, recv_bytes_b, seq);
            }
            unsafe {
                if recv_bytes_a > 0 {
                    let dst_a = (buf_gpu as *mut u8).add(qa_off[recv_qa] * 2) as *mut c_void;
                    spark_cuda_memcpy_d2d_async(dst_a, p_left.rx_slot(slot), recv_bytes_a, stream);
                }
                if recv_bytes_b > 0 {
                    let dst_b = (buf_gpu as *mut u8).add(qb_off[recv_qb] * 2) as *mut c_void;
                    spark_cuda_memcpy_d2d_async(dst_b, p_right.rx_slot(slot), recv_bytes_b, stream);
                }
            }
        }

        base_el += chunk_el;
    }
}
