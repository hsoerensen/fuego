//! An exact 12-bit form of BF16 matrices, so that one row's products read a quarter less memory.
//!
//! Every group of PACK_GROUP weights stores a base exponent, and every weight its sign, 7 mantissa bits
//! and a 4-bit offset: exponent = base + offset. Offset 0 marks a weight outside that window (about
//! one in ten thousand here): it reads as zero, and unless it is zero its BF16 bits are in a list.

use crate::spark::PACK_GROUP as GROUP;

#[derive(Debug, Default, PartialEq)]
pub(super) struct Packed {
    pub rows: usize,
    pub cols: usize,
    /// Per row: `cols` bytes of sign and mantissa, then `cols / 2` bytes of offsets, low half first.
    pub weights: Vec<u8>,
    /// [rows, cols / PACK_GROUP]
    pub base: Vec<u8>,
    /// Row r's listed weights are escapes[first[r]..first[r + 1]], each column << 16 | bits.
    pub first: Vec<i32>,
    pub escapes: Vec<u32>,
}

/// Packs a row-major little-endian BF16 matrix. The width must be a multiple of 256: a thread of the
/// kernel reads 8 columns and it runs whole warps of 32 threads.
pub(super) fn pack(bf16: &[u8], cols: usize) -> Packed {
    assert!(cols % (2 * GROUP) == 0 && cols <= 1 << 16 && bf16.len() % (2 * cols) == 0);
    let rows = bf16.len() / (2 * cols);
    let mut p = Packed { rows, cols, weights: vec![0; rows * cols * 3 / 2], base: vec![0; rows * cols / GROUP], first: vec![0], escapes: Vec::new() };
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(crate::spark::PACK_THREADS);
    let per = rows.div_ceil(threads).max(1);
    let lists: Vec<Vec<Vec<u32>>> = std::thread::scope(|s| {
        let parts = bf16.chunks(per * cols * 2).zip(p.weights.chunks_mut(per * cols * 3 / 2)).zip(p.base.chunks_mut(per * cols / GROUP));
        let workers: Vec<_> = parts.map(|((src, dst), base)| s.spawn(move || {
            src.chunks(cols * 2).zip(dst.chunks_mut(cols * 3 / 2)).zip(base.chunks_mut(cols / GROUP))
                .map(|((src, dst), base)| pack_row(src, dst, base)).collect()
        })).collect();
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    });
    for list in lists.into_iter().flatten() {
        p.escapes.extend(list);
        p.first.push(p.escapes.len() as i32);
    }
    p
}

fn pack_row(src: &[u8], dst: &mut [u8], base: &mut [u8]) -> Vec<u32> {
    let (low, offsets) = dst.split_at_mut(src.len() / 2);
    let bits = |i: usize| u16::from_le_bytes([src[2 * i], src[2 * i + 1]]);
    let exponent = |i: usize| ((bits(i) >> 7) & 255) as u8;
    let mut escapes = Vec::new();
    for (g, base) in base.iter_mut().enumerate() {
        let group = g * GROUP..(g + 1) * GROUP;
        *base = group.clone().map(exponent).max().unwrap().saturating_sub(15);
        for i in group {
            let (b, e) = (bits(i), exponent(i));
            low[i] = (b >> 8) as u8 & 0x80 | b as u8 & 0x7F;
            if e > *base {
                offsets[i / 2] |= (e - *base) << (4 * (i & 1));
            } else if b & 0x7FFF != 0 {
                escapes.push((i as u32) << 16 | b as u32);
            }
        }
    }
    escapes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the kernel reads; -0 comes back as 0.
    fn unpack(p: &Packed) -> Vec<u16> {
        let mut out = Vec::new();
        for r in 0..p.rows {
            let w = &p.weights[r * p.cols * 3 / 2..];
            let start = out.len();
            for c in 0..p.cols {
                let offset = (w[p.cols + c / 2] >> (4 * (c & 1)) & 15) as u16;
                let low = w[c] as u16;
                let e = p.base[r * p.cols / GROUP + c / GROUP] as u16 + offset;
                out.push(if offset == 0 { 0 } else { (low & 0x80) << 8 | e << 7 | low & 0x7F });
            }
            for &x in &p.escapes[p.first[r] as usize..p.first[r + 1] as usize] {
                assert_eq!(out[start + (x >> 16) as usize], 0);
                out[start + (x >> 16) as usize] = x as u16;
            }
        }
        out
    }

    #[test]
    #[should_panic]
    fn a_width_the_kernel_would_cut_is_refused() {
        pack(&[0; 2 * 384], 384);
    }

    #[test]
    fn every_bf16_value_survives_packing() {
        // In order, then scattered so that groups mix all exponents.
        for step in [1u32, 40503] {
            let values: Vec<u16> = (0..65536u32).map(|i| (i * step) as u16).collect();
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            for cols in [512, 2048] {
                let p = pack(&bytes, cols);
                assert_eq!((p.rows, p.first.len()), (65536 / cols, 65536 / cols + 1));
                let want: Vec<u16> = values.iter().map(|&v| if v == 0x8000 { 0 } else { v }).collect();
                assert_eq!(unpack(&p), want);
            }
        }
    }
}
