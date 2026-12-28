//! Samples to codes: convolution stack, windowed transformer, two downsampling steps, a second
//! transformer, ten residual quantizers.
//!
//! The mirror image of the decoder, from the same layers and equally causal: history lies in the
//! rows before row 0, and a clip starts from silence. The buffers stay between calls, sized for the
//! longest clip so far (`Room`): about 240 MB for 30 s, about 680 MB for the longest one allowed.
//! Everything is float32: the clip's codes steer every line spoken with it, and FP16 changes many of them.

use super::ops::{Precision::F32, *};
use super::{FRAME_SAMPLES, MAX_FRAMES};
use fuego_model::safetensors::SafetensorsStore;
use crate::ffi::*;
use fuego_kernels::*;
use std::collections::BTreeMap;

const WIDTH: usize = 64;
const STRIDES: [usize; 4] = [2, 4, 8, 8];
const DOWNSAMPLE: usize = 2;
/// Rows per frame between the convolution stack and the downsampling.
const HOPS: usize = DOWNSAMPLE * DOWNSAMPLE;
const LATENT_TAPS: usize = 3;
/// Largest activation of the convolution stack per frame, in values.
const VALUES_PER_FRAME: usize = FRAME_SAMPLES * WIDTH;
/// Entries of the main codebook, then of each of the nine residual ones.
const BOOK_SIZES: [usize; 10] = [4096, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024];

type Trace = Option<BTreeMap<String, Vec<f32>>>;
/// Records rows of a buffer under a name: first row, rows, values per row.
type Keep<'a> = &'a mut dyn FnMut(&str, &Buf, usize, usize, usize) -> Result<(), String>;

struct Block { residuals: Vec<Residual>, down: Conv, stride: usize }

impl Block {
    fn load(store: &SafetensorsStore, i: usize) -> Result<Self, String> {
        let (p, c, stride) = (format!("encoder.block.{}.block", i + 1), WIDTH << i, STRIDES[i]);
        let residuals = DILATIONS.iter().enumerate()
            .map(|(r, &dilation)| Residual::load(store, &format!("{p}.{r}.block"), c, dilation, F32))
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self {
            residuals,
            down: Conv::load_strided(store, Some(&format!("{p}.3")), &format!("{p}.4"), 2 * c, c, 2 * stride, stride, F32)?,
            stride,
        })
    }

    /// `t * stride` rows of `x` to the `t - skip` rows after the first `skip` at `y`. `x` is
    /// overwritten and `scratch` has its size; it may hold `y`.
    fn run(&self, gpu: &Gpu, x: &Buf, scratch: &Buf, y: *mut f32, skip: usize, t: usize) -> Result<(), String> {
        for r in &self.residuals {
            r.run(gpu, x, scratch, t * self.stride, &mut None)?;
        }
        let kept = t - skip;
        self.down.apply(gpu, x.rows(skip, kept, self.down.input) as *const _, y as *mut _, kept, self.down.history().min(skip), false)
    }
}

/// Layers, final norm and rotary table (one row per position) of a windowed transformer.
struct Transformer { layers: Vec<Layer>, norm: DeviceBuf, rope: DeviceBuf, window: usize }

impl Transformer {
    fn load(store: &SafetensorsStore, prefix: &str, layers: usize, positions: usize, window: usize) -> Result<Self, String> {
        Ok(Self {
            layers: (0..layers).map(|i| Layer::load(store, &format!("{prefix}.layers.{i}"))).collect::<Result<_, _>>()?,
            norm: load(store, &format!("{prefix}.norm.weight"), &[DIM])?,
            rope: upload_bytes(&read_as(store, &format!("{prefix}.freqs_cis"), "BF16", 2, &[positions, 32, 2])?)?,
            window,
        })
    }

    /// Updates `t` rows of `x` in place; the others are scratch.
    fn run(&self, gpu: &Gpu, x: &Buf, y: &Buf, wide: &Buf, wide2: &Buf, t: usize, layer_name: &str, name: &str, keep: Keep) -> Result<(), String> {
        for (i, layer) in self.layers.iter().enumerate() {
            layer.run(gpu, x, y, wide, wide2, &self.rope, self.window, t, &mut None)?;
            keep(&format!("{layer_name}.{i}"), x, 0, t, DIM)?;
        }
        let p = x.rows(0, t, DIM);
        ok("the norm", unsafe { fuego_codec_norm(p, f32s(&self.norm), std::ptr::null(), p, t as i32, 0, RMS_EPS, gpu.stream) })?;
        keep(name, x, 0, t, DIM)
    }
}

struct Quantizer { in_w: DeviceBuf, in_bias: DeviceBuf, unit_book: DeviceBuf, book: DeviceBuf, entries: usize, out_w: DeviceBuf, out_bias: DeviceBuf }

impl Quantizer {
    fn load(store: &SafetensorsStore, c: usize) -> Result<Self, String> {
        let p = match c {
            0 => "quantizer.semantic_quantizer.quantizers.0".to_string(),
            _ => format!("quantizer.quantizer.quantizers.{}", c - 1),
        };
        let get = |n: &str, shape: &[usize]| load(store, &format!("{p}.{n}"), shape);
        let entries = BOOK_SIZES[c];
        let book = read(store, &format!("{p}.codebook.weight"), &[entries, CODE_DIM])?;
        Ok(Self {
            in_w: get("in_proj.weight", &[CODE_DIM, DIM, 1])?,
            in_bias: get("in_proj.bias", &[CODE_DIM])?,
            unit_book: upload(&unit_rows(&book))?,
            book: upload(&book)?,
            entries,
            out_w: get("out_proj.weight", &[DIM, CODE_DIM, 1])?,
            out_bias: get("out_proj.bias", &[DIM])?,
        })
    }

    /// Writes one code per row of `x` [n, DIM] and takes the entry's projection off the row;
    /// `projected` [n, CODE_DIM] is scratch.
    fn run(&self, gpu: &Gpu, x: *mut f32, projected: *mut f32, codes: *mut i32, n: usize) -> Result<(), String> {
        gpu.gemm(f32s(&self.in_w), x, projected, CODE_DIM, DIM, n, 0.0)?;
        ok("choosing the codes", unsafe {
            fuego_codec_quantize(
                projected, f32s(&self.in_bias), f32s(&self.unit_book), f32s(&self.book), self.entries as i32, f32s(&self.out_w),
                f32s(&self.out_bias), x, codes, n as i32, gpu.stream,
            )
        })
    }
}

/// Codebook entries scaled to length 1.
fn unit_rows(book: &[f32]) -> Vec<f32> {
    book.chunks_exact(CODE_DIM).flat_map(|e| {
        let length = e.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt().max(1e-12);
        e.iter().map(move |&x| (x as f64 / length) as f32)
    }).collect()
}

/// Ten lists of codes, one after another, to one row per frame.
fn to_frames(codes: &[i32], n: usize) -> Vec<[u16; 10]> {
    (0..n).map(|t| std::array::from_fn(|c| codes[c * n + t] as u16)).collect()
}

pub(super) struct Encoder {
    first: Conv,
    blocks: Vec<Block>,
    transformer: Transformer,
    last: Conv,
    downsample: Vec<(Conv, ConvNext)>,
    pre: Transformer,
    quantizers: Vec<Quantizer>,
    room: Option<Room>,
}

/// Buffers for clips of up to `frames` frames. They stay between calls, because taking and freeing GPU memory
/// may wait for every stream.
struct Room { frames: usize, x: Buf, y: Buf, wide: Buf, wide2: Buf, projected: Buf, codes: DeviceBuf, conv: [Buf; 2] }

impl Room {
    fn new(gpu: &Gpu, frames: usize) -> Result<Self, String> {
        let buf = |values: usize| Buf::new(gpu, values);
        let conv = || buf(frames.min(CHUNK + MARGIN) * VALUES_PER_FRAME);
        Ok(Self {
            frames, x: buf(frames * HOPS * DIM)?, y: buf(frames * HOPS * DIM)?, wide: buf(frames * HOPS * FFN)?, wide2: buf(frames * HOPS * FFN)?,
            projected: buf(frames * CODE_DIM)?, codes: gpu.alloc(frames * BOOK_SIZES.len() * 4)?, conv: [conv()?, conv()?],
        })
    }
}

impl Encoder {
    /// Makes room for clips of `frames` frames.
    pub fn reserve(&mut self, gpu: &Gpu, frames: usize) -> Result<(), String> {
        if self.room.as_ref().is_none_or(|r| r.frames < frames) {
            self.room = None; // first, so that not both need memory
            self.room = Some(Room::new(gpu, frames.next_multiple_of(CHUNK))?);
        }
        Ok(())
    }

    pub fn load(store: &SafetensorsStore) -> Result<Self, String> {
        Ok(Self {
            first: Conv::load_as(store, "encoder.block.0", WIDTH, 1, TAPS, 1, F32)?,
            blocks: (0..STRIDES.len()).map(|i| Block::load(store, i)).collect::<Result<_, _>>()?,
            transformer: Transformer::load(store, "encoder.block.4.block.5", 4, MAX_FRAMES * HOPS, 512)?,
            last: Conv::load_with_snake(store, "encoder.block", 5, DIM, DIM, LATENT_TAPS, 1, F32)?,
            downsample: (0..2).map(|i| {
                let p = format!("quantizer.downsample.{i}");
                Ok((Conv::load_strided(store, None, &format!("{p}.0"), DIM, DIM, DOWNSAMPLE, DOWNSAMPLE, F32)?, ConvNext::load(store, &format!("{p}.1"))?))
            }).collect::<Result<_, String>>()?,
            pre: Transformer::load(store, "quantizer.pre_module", 8, MAX_FRAMES, 128)?,
            quantizers: (0..BOOK_SIZES.len()).map(|c| Quantizer::load(store, c)).collect::<Result<_, _>>()?,
            room: None,
        })
    }

    /// One row of codes per started frame; the last frame is filled up with zeros.
    pub fn encode(&mut self, gpu: &Gpu, samples: &[f32], trace: &mut Trace) -> Result<Vec<[u16; 10]>, String> {
        if samples.is_empty() {
            return Err("no samples to encode".into());
        }
        if samples.len() > MAX_FRAMES * FRAME_SAMPLES {
            return Err(format!("{} samples; the codec takes at most {}", samples.len(), MAX_FRAMES * FRAME_SAMPLES));
        }
        gpu.forget_error();
        let _idle = gpu.idle_at_end();
        let n = samples.len().div_ceil(FRAME_SAMPLES);
        self.reserve(gpu, n)?;
        let Some(Room { x, y, wide, wide2, projected, codes, conv, .. }) = &self.room else { unreachable!("reserved") };
        // Appends `rows` rows starting at row `from`.
        let mut keep = |name: &str, b: &Buf, from: usize, rows: usize, c: usize| -> Result<(), String> {
            if let Some(t) = trace {
                t.entry(name.to_string()).or_default().extend(gpu.download(b.rows(from, rows, c), rows * c)?);
            }
            Ok(())
        };
        self.convolutions(gpu, samples, n, conv, x, &mut keep)?;
        let t = n * HOPS;
        self.transformer.run(gpu, x, y, wide, wide2, t, "encoder.layer", "encoder.transformer", &mut keep)?;
        self.last.apply(gpu, x.rows(0, t, DIM) as *const _, y.rows(0, t, DIM) as *mut _, t, 0, false)?;
        keep("latent", y, 0, t, DIM)?;
        let (mut from, mut to, mut t) = (y, x, t);
        for (i, (down, mix)) in self.downsample.iter().enumerate() {
            t /= DOWNSAMPLE;
            down.apply(gpu, from.rows(0, t, DOWNSAMPLE * DIM) as *const _, to.rows(0, t, DIM) as *mut _, t, 0, false)?;
            mix.run(gpu, to, from, wide, t, &mut None)?;
            keep(&format!("downsample.{i}"), to, 0, t, DIM)?;
            (from, to) = (to, from);
        }
        // Two steps, so the result is back in y.
        self.pre.run(gpu, y, x, wide, wide2, n, "layer", "transformer", &mut keep)?;

        for (c, q) in self.quantizers.iter().enumerate() {
            q.run(gpu, y.rows(0, n, DIM), projected.rows(0, n, CODE_DIM), unsafe { (codes.ptr as *mut i32).add(c * n) }, n)?;
        }
        let host = gpu.download(codes.ptr as *const i32, n * BOOK_SIZES.len())?;
        ok("a kernel launch", unsafe { fuego_cuda_last_error() })?;
        Ok(to_frames(&host, n))
    }

    /// Samples to `n * HOPS` rows of DIM in `out`, in the same pieces as the decoder.
    fn convolutions(&self, gpu: &Gpu, samples: &[f32], n: usize, bufs: &[Buf; 2], out: &Buf, keep: Keep) -> Result<(), String> {
        let [mut a, mut b] = bufs.each_ref();
        for (from, start, end) in chunks(n) {
            // `lead` of the `t` rows come before the kept ones.
            let (mut t, mut lead) = ((end - from) * FRAME_SAMPLES, (start - from) * FRAME_SAMPLES);
            let mut piece = samples[from * FRAME_SAMPLES..samples.len().min(end * FRAME_SAMPLES)].to_vec();
            piece.resize(t, 0.0);
            let bytes = to_bytes(&piece, f32::to_ne_bytes);
            gpu.send(b.rows(0, t, 1) as *mut _, &bytes)?;
            self.first.apply(gpu, b.rows(0, t, 1) as *const _, a.rows(0, t, WIDTH) as *mut _, t, 0, false)?;
            keep("conv.0", a, lead, t - lead, WIDTH)?;
            for (i, block) in self.blocks.iter().enumerate() {
                (t, lead) = (t / block.stride, lead / block.stride);
                let (name, c) = (format!("conv.{}", i + 1), block.down.out);
                if i + 1 < self.blocks.len() {
                    block.run(gpu, a, b, b.rows(0, t, c), 0, t)?;
                    keep(&name, b, lead, t - lead, c)?;
                    (a, b) = (b, a);
                } else {
                    // Only the rows to keep, straight to their place.
                    block.run(gpu, a, b, out.rows(start * HOPS, t - lead, c), lead, t)?;
                    keep(&name, out, start * HOPS, t - lead, c)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::ops::tests::noise;
    use super::*;

    #[test]
    fn entries_get_length_one() {
        let u = unit_rows(&[3.0, 4.0, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.]);
        assert_eq!((u[0], u[1]), (0.6, 0.8));
        assert!(u[8..].iter().all(|&x| x == 0.0));
    }

    /// Codes and what is left of the rows, against the same sums on the CPU, with an exact tie.
    #[test]
    #[ignore = "needs a GPU"]
    fn quantizer_takes_the_nearest_direction_and_its_projection_off() {
        let gpu = Gpu::new().unwrap();
        let n = 200;
        for entries in [1024, 4096] {
            let (rows, in_w, in_bias) = (noise(n * DIM, 1), noise(CODE_DIM * DIM, 2), noise(CODE_DIM, 3));
            let (out_w, out_bias) = (noise(DIM * CODE_DIM, 5), noise(DIM, 6));
            // Entries of very different length: only the direction counts.
            let mut book = noise(entries * CODE_DIM, 4);
            book.chunks_exact_mut(CODE_DIM).enumerate().for_each(|(i, e)| e.iter_mut().for_each(|v| *v *= 0.1 + (i % 7) as f32));
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>();
            let nearest = |book: &[f32], row: &[f32]| {
                let v: Vec<f64> = in_w.chunks_exact(DIM).zip(&in_bias).map(|(w, &b)| dot(w, row) + b as f64).collect();
                let cosine = |e: &[f32]| e.iter().zip(&v).map(|(&e, v)| e as f64 * v).sum::<f64>() / dot(e, e).sqrt();
                book.chunks_exact(CODE_DIM).map(cosine).enumerate().fold((0, f64::NEG_INFINITY), |b, s| if s.1 > b.1 { s } else { b }).0
            };
            // The winner of one row three times more: 300 and 556 are read by one thread, 513 by an earlier one.
            let (tied, winner) = rows.chunks_exact(DIM).map(|r| nearest(&book, r)).enumerate().find(|(_, e)| *e > 556).unwrap();
            for copy in [300, 513, 556] {
                book.copy_within(winner * CODE_DIM..(winner + 1) * CODE_DIM, copy * CODE_DIM);
            }
            let q = Quantizer {
                in_w: upload(&in_w).unwrap(), in_bias: upload(&in_bias).unwrap(), unit_book: upload(&unit_rows(&book)).unwrap(),
                book: upload(&book).unwrap(), entries, out_w: upload(&out_w).unwrap(), out_bias: upload(&out_bias).unwrap(),
            };
            let (x, projected, codes) = (upload(&rows).unwrap(), DeviceBuf::alloc(n * CODE_DIM * 4), DeviceBuf::alloc(n * 4));
            q.run(&gpu, x.ptr as *mut f32, projected.ptr as *mut f32, codes.ptr as *mut i32, n).unwrap();
            let left = gpu.download(f32s(&x), n * DIM).unwrap();
            let codes: Vec<usize> = gpu.download(f32s(&codes), n).unwrap().iter().map(|c| c.to_bits() as usize).collect();
            assert_eq!(codes[tied], 300, "of equal entries the first wins");
            for (r, row) in rows.chunks_exact(DIM).enumerate() {
                assert_eq!(codes[r], nearest(&book, row), "{entries} entries, row {r}");
                let e = &book[codes[r] * CODE_DIM..][..CODE_DIM];
                for d in 0..DIM {
                    let want = row[d] as f64 - dot(&out_w[d * CODE_DIM..][..CODE_DIM], e) - out_bias[d] as f64;
                    let got = left[r * DIM + d] as f64;
                    assert!((got - want).abs() < 2e-5, "{entries} entries, row {r}, value {d}: {got} {want}");
                }
            }
        }
    }

    #[test]
    fn codes_are_regrouped_by_frame() {
        let codes: Vec<i32> = (0..10).flat_map(|c| [c, 100 + c]).collect();
        assert_eq!(to_frames(&codes, 2)[1], [100, 101, 102, 103, 104, 105, 106, 107, 108, 109]);
    }

    #[test]
    fn a_frame_is_all_strides() {
        assert_eq!(STRIDES.iter().product::<usize>() * HOPS, FRAME_SAMPLES);
        assert_eq!(WIDTH << STRIDES.len(), DIM);
    }

    /// Walks from the last strided convolution back to the samples.
    #[test]
    fn margin_covers_the_receptive_field() {
        let mut rows = 0;
        for stride in STRIDES.iter().rev() {
            rows = rows * stride + stride;
            rows += DILATIONS.iter().map(|d| (TAPS - 1) * d).sum::<usize>();
        }
        rows += TAPS - 1;
        assert_eq!(rows, 6442);
        assert!(rows <= MARGIN * FRAME_SAMPLES);
    }

    #[test]
    fn activations_fit() {
        let mut rows = FRAME_SAMPLES;
        for (i, stride) in STRIDES.iter().enumerate() {
            let c = WIDTH << i;
            assert!(rows * c <= VALUES_PER_FRAME);
            rows /= stride;
            assert!(rows * 2 * c <= VALUES_PER_FRAME);
        }
        assert_eq!(rows, HOPS);
    }
}
