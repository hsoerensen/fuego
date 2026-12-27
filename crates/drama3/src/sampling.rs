//! Sampling rules of the Drama 3 audio heads. The draws run on the GPU (`sample_kernel` in
//! drama3_kernels.cu); this module owns the request parameters, their limits and the RAS window,
//! and its tests hold a CPU version of the rules that the kernel is checked against.

use super::Frame;

/// A semantic first draw that repeats a main token of the last 16 rows is drawn again at
/// the settings below (fixed for the model and in the kernel, not request parameters).
pub const RAS_WINDOW: usize = 16;
pub const RAS_TEMPERATURE: f64 = 1.0;
pub const RAS_TOP_P: f64 = 0.95;
pub const RAS_TOP_K: i32 = 30;
/// Candidates a code head never exceeds, whatever the request's top-k.
pub const CODE_TOP_K: i32 = 30;
/// Pads the window of a short history; matches no token id.
pub const EMPTY_RAS_SLOT: i32 = -1;

/// Same layout as `D3Sampler` in drama3_kernels.cu.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerParams {
    pub seed: u64,
    pub temperature: f64,
    pub top_p: f64,
    /// Limit for the main token; the codebook heads never use more than `CODE_TOP_K`.
    pub top_k: i32,
    /// Non-zero takes the best candidate of every head and skips the repetition rule.
    pub greedy: i32,
}

impl SamplerParams {
    /// The reference's request defaults: temperature 1.0, top-p 0.9, no top-k cap.
    pub fn with_seed(seed: u64) -> Self {
        Self { seed, temperature: 1.0, top_p: 0.9, top_k: i32::MAX, greedy: 0 }
    }

    pub fn greedy() -> Self {
        Self { greedy: 1, ..Self::with_seed(0) }
    }

    pub fn validate(&self) -> Result<(), String> {
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            return Err(format!("temperature must be finite and >= 0; got {}", self.temperature));
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return Err(format!("top_p must be in (0, 1]; got {}", self.top_p));
        }
        if self.top_k < 1 {
            return Err(format!("top_k must be >= 1; got {}", self.top_k));
        }
        Ok(())
    }
}

/// Main tokens of the last 16 rows, oldest first, left-padded.
pub fn ras_window(rows: &[Frame]) -> [i32; RAS_WINDOW] {
    let mut window = [EMPTY_RAS_SLOT; RAS_WINDOW];
    for (slot, row) in window.iter_mut().rev().zip(rows.iter().rev()) {
        *slot = row[0];
    }
    window
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn mix(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    fn uniform(seed: u64, step: u32, stream: u32, col: u32) -> f64 {
        const G: u64 = 0x9E3779B97F4A7C15;
        let mut z = mix(seed.wrapping_add(G));
        z = mix(z ^ (((step as u64) << 32) | stream as u64));
        z = mix(z.wrapping_add((col as u64 + 1).wrapping_mul(G)));
        ((z >> 11) as f64 + 0.5) * 1.1102230246251565e-16
    }

    struct Draw { temperature: f64, top_p: f64, top_k: usize, keep_crossing: bool, stream: u32 }

    /// Columns a draw may return, best first, with their unnormalized probabilities.
    fn kept(logits: &[f32], d: &Draw) -> Vec<(usize, f64)> {
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        let top = logits[order[0]] as f64;
        let p: Vec<f64> = order.iter().map(|&c| ((logits[c] as f64 - top) / d.temperature.max(1e-5)).exp()).collect();
        let total: f64 = p.iter().sum();
        let mut cum = 0.0;
        let mut out = Vec::new();
        for (rank, (&col, &p)) in order.iter().zip(&p).enumerate() {
            let before = cum;
            cum += p;
            let in_p = (if d.keep_crossing { before } else { cum }) / total <= d.top_p;
            if rank == 0 || (rank < d.top_k && in_p) {
                out.push((col, p));
            }
        }
        out
    }

    fn draw(logits: &[f32], seed: u64, step: u32, d: &Draw) -> usize {
        let mut best = (-1.0, 0);
        for (col, p) in kept(logits, d) {
            let score = p / -uniform(seed, step, d.stream, col as u32).ln();
            if score > best.0 { best = (score, col); }
        }
        best.1
    }

    /// Column of label `col`: candidates are [eos, semantic 0..] for column 0, codes otherwise.
    pub(crate) fn sample(logits: &[f32], p: &SamplerParams, step: u32, window: &[i32], col: u32, sem_begin: i32) -> usize {
        if p.greedy != 0 {
            return kept(logits, &Draw { temperature: 1.0, top_p: 1e-9, top_k: 1, keep_crossing: false, stream: 0 })[0].0;
        }
        let top_k = if col == 0 { p.top_k } else { p.top_k.min(CODE_TOP_K) } as usize;
        let first = draw(logits, p.seed, step, &Draw {
            temperature: p.temperature, top_p: p.top_p, top_k, keep_crossing: col == 0, stream: col });
        if col == 0 && first != 0 && window.contains(&(sem_begin + first as i32 - 1)) {
            return draw(logits, p.seed, step, &Draw {
                temperature: RAS_TEMPERATURE, top_p: RAS_TOP_P, top_k: RAS_TOP_K as usize, keep_crossing: true, stream: 64 });
        }
        first
    }

    #[test]
    fn window_keeps_the_newest_rows_in_order() {
        let row = |t: i32| { let mut r = [0; 11]; r[0] = t; r };
        assert_eq!(ras_window(&[row(5), row(6)])[13..], [EMPTY_RAS_SLOT, 5, 6]);
        let rows: Vec<Frame> = (0..20).map(row).collect();
        assert_eq!(ras_window(&rows).to_vec(), (4..20).collect::<Vec<i32>>());
    }

    #[test]
    fn top_p_keeps_the_crossing_rank_only_for_the_main_token() {
        // Probabilities 0.5, 0.3, 0.2.
        let logits = [0.3f32.ln(), 0.5f32.ln(), 0.2f32.ln()];
        let d = |keep_crossing, top_k| Draw { temperature: 1.0, top_p: 0.6, top_k, keep_crossing, stream: 0 };
        let cols = |d: &Draw| kept(&logits, d).into_iter().map(|x| x.0).collect::<Vec<_>>();
        assert_eq!(cols(&d(false, 9)), [1]);
        assert_eq!(cols(&d(true, 9)), [1, 0]);
        assert_eq!(cols(&d(true, 1)), [1]);
    }

    #[test]
    fn draws_follow_the_distribution_and_the_seed() {
        let logits = [0.5f32.ln(), 0.3f32.ln(), 0.2f32.ln()];
        let p = SamplerParams { top_p: 1.0, ..SamplerParams::with_seed(7) };
        let mut n = [0usize; 3];
        for step in 0..60_000 { n[sample(&logits, &p, step, &[], 1, 0)] += 1; }
        for (n, want) in n.iter().zip([0.5, 0.3, 0.2]) {
            assert!((*n as f64 / 60_000.0 - want).abs() < 0.01, "{n} draws for probability {want}");
        }
        let run = |seed| (0..64).map(|s| sample(&logits, &SamplerParams { seed, ..p }, s, &[], 1, 0)).collect::<Vec<_>>();
        assert_eq!(run(1), run(1));
        assert_ne!(run(1), run(2));
    }

    #[test]
    fn a_repeated_semantic_token_is_drawn_again_and_eos_is_not() {
        // Column 1 is certain in the first draw; the second draw may also take column 2.
        let logits = [-50.0f32, 1.0, 0.9, -50.0];
        let p = SamplerParams { top_p: 0.1, ..SamplerParams::with_seed(3) };
        let hits = |window: &[i32]| (0..200).filter(|&s| sample(&logits, &p, s, window, 0, 100) == 2).count();
        assert_eq!(hits(&[-1]), 0);
        assert!(hits(&[100]) > 50);
        let eos = [5.0f32, 0.0, 0.0, 0.0];
        assert!((0..200).all(|s| sample(&eos, &p, s, &[99, 100, 101], 0, 100) == 0));
    }

    #[test]
    fn limits_are_checked() {
        let p = SamplerParams::with_seed(0);
        assert!(p.validate().is_ok() && SamplerParams::greedy().validate().is_ok());
        for bad in [
            SamplerParams { temperature: f64::NAN, ..p }, SamplerParams { temperature: -0.1, ..p },
            SamplerParams { top_p: 0.0, ..p }, SamplerParams { top_p: 1.1, ..p }, SamplerParams { top_k: 0, ..p },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
    }

    /// Needs a GPU: `cargo test -p fuego-drama3 -- --ignored`.
    #[test]
    #[ignore = "runs the CUDA sampler"]
    fn the_kernel_draws_what_the_rules_draw() {
        use crate::ffi::fuego_launch_d3_sample;
        use fuego_kernels::{spark_cuda_sync, DeviceBuf};
        const SEM: i32 = 1000;
        let bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
        let (d_logits, d_params, d_step) = (DeviceBuf::alloc(4097 * 4), DeviceBuf::alloc(32), DeviceBuf::alloc(4));
        let (d_window, d_frame, d_top) = (DeviceBuf::alloc(64), DeviceBuf::alloc(44), DeviceBuf::alloc(80));
        let (d_fault, d_mass) = (DeviceBuf::alloc_zeroed(4), DeviceBuf::alloc(66 * 8));
        let fault = || { let mut b = [0u8; 4]; d_fault.copy_to_slice(&mut b); i32::from_ne_bytes(b) };
        let (mut redraws, mut distinct) = (0, std::collections::HashSet::new());
        for case in 0..400u32 {
            let col = if case % 2 == 0 { 0 } else { 1 + case % 9 };
            let n = if col == 0 { 4097 } else { 4096 };
            // Coarse steps give many equal logits, whose order must agree too.
            let spread = [2.0, 8.0, 20.0][case as usize % 3];
            let logits: Vec<f32> = (0..n).map(|i| ((uniform(9, case, 0, i) * spread * 8.0).floor() / 8.0) as f32).collect();
            let p = SamplerParams {
                temperature: [1.0, 0.7, 0.0, 1.3][case as usize % 4], top_p: [0.9, 0.5, 1.0][case as usize / 4 % 3],
                top_k: [i32::MAX, 5, 100][case as usize / 12 % 3], greedy: (case % 11 == 0) as i32, seed: case as u64 * 77 + 1,
            };
            // Half of the main-token cases have the first draw in the window.
            let mut window = [EMPTY_RAS_SLOT; RAS_WINDOW];
            let plain = sample(&logits, &p, case, &window, col, SEM);
            if case % 4 == 0 { window[case as usize % RAS_WINDOW] = SEM + plain as i32 - 1; }
            let want = sample(&logits, &p, case, &window, col, SEM);
            redraws += (want != plain) as usize;
            distinct.insert(want);
            let mut params = p.seed.to_ne_bytes().to_vec();
            params.extend(p.temperature.to_ne_bytes().into_iter().chain(p.top_p.to_ne_bytes()));
            params.extend(p.top_k.to_ne_bytes().into_iter().chain(p.greedy.to_ne_bytes()));
            d_logits.copy_from_slice(&logits.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>());
            d_params.copy_from_slice(&params);
            d_step.copy_from_slice(&bytes(&[case as i32]));
            d_window.copy_from_slice(&bytes(&window));
            d_frame.copy_from_slice(&bytes(&[-7; 11]));
            let rc = unsafe {
                fuego_launch_d3_sample(d_logits.ptr as _, d_params.ptr, d_step.ptr as _, d_window.ptr as _, d_mass.ptr, d_frame.ptr as _,
                    d_top.ptr as _, d_fault.ptr as _, col as i32, 7, SEM, std::ptr::null_mut())
            };
            assert_eq!(rc, 0);
            assert_eq!(unsafe { spark_cuda_sync() }, 0);
            let mut frame = [0u8; 44];
            d_frame.copy_to_slice(&mut frame);
            let got: Vec<i32> = frame.chunks(4).map(|b| i32::from_ne_bytes(b.try_into().unwrap())).collect();
            let mut expect = vec![-7; 11];
            if col == 0 {
                expect[0] = if want == 0 { 7 } else { SEM + want as i32 - 1 };
                expect[1] = (want as i32 - 1).max(0);
            } else {
                expect[1 + col as usize] = want as i32;
            }
            assert_eq!(got, expect, "case {case}: {p:?}, column {col}");
        }
        assert_eq!(fault(), 0);
        for bad in [f32::NAN, f32::INFINITY] {
            let mut logits = vec![0.0f32; 4096];
            logits[4095] = bad;
            d_fault.copy_from_slice(&[0; 4]);
            d_logits.copy_from_slice(&logits.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>());
            let rc = unsafe {
                fuego_launch_d3_sample(d_logits.ptr as _, d_params.ptr, d_step.ptr as _, d_window.ptr as _, d_mass.ptr, d_frame.ptr as _,
                    d_top.ptr as _, d_fault.ptr as _, 1, 7, SEM, std::ptr::null_mut())
            };
            assert_eq!((rc, unsafe { spark_cuda_sync() }, fault()), (0, 0, 1), "{bad} in the logits");
        }
        assert!(redraws > 20 && distinct.len() > 100, "{redraws} redraws, {} distinct draws", distinct.len());
    }
}
