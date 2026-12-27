//! Decoding a line piece by piece while its codes are still being made.
//!
//! The joined samples are those of `decode` over the whole line, up to rounding: every operation gets
//! the rows it had before from the stream's own memory, so nothing is faded or smoothed at a seam.

use super::{decoder, ops, Codec, MAX_FRAMES};
use crate::ffi::try_alloc;
use fuego_kernels::{spark_cuda_memset, DeviceBuf};

/// One line being decoded. Streams of one codec share no memory; dropping one frees it.
#[derive(Default)]
pub struct StreamState {
    /// Allocated and cleared by the first call.
    memory: Option<DeviceBuf>,
    frames: usize,
    /// A call failed halfway, so the memory may belong to different frames.
    broken: bool,
}

impl StreamState {
    /// Frames decoded so far.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// GPU memory held, in bytes: 0 before the first call.
    pub fn bytes(&self) -> usize {
        self.memory.as_ref().map_or(0, |m| m.bytes)
    }

    /// Gives `step` the stream's `bytes` of memory, the frames before and the next at most CHUNK frames,
    /// until all are done. `step` returns their samples.
    fn advance(
        &mut self, bytes: usize, frames: &[[u16; 10]], mut step: impl FnMut(&DeviceBuf, usize, &[[u16; 10]]) -> Result<Vec<f32>, String>,
    ) -> Result<Vec<f32>, String> {
        if self.broken {
            return Err("this stream failed in an earlier call; start a new one".into());
        }
        if frames.len() > MAX_FRAMES - self.frames {
            return Err(format!("{} more frames after {}; a stream takes at most {MAX_FRAMES}", frames.len(), self.frames));
        }
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        if self.memory.is_none() {
            let memory = try_alloc(bytes)?;
            ops::ok("clearing a stream", unsafe { spark_cuda_memset(memory.ptr, 0, bytes) })?;
            self.memory = Some(memory);
        }
        let memory = self.memory.as_ref().unwrap();
        if memory.bytes != bytes {
            return Err("this stream belongs to a codec of another precision".into());
        }
        self.broken = true;
        let mut samples = Vec::with_capacity(frames.len() * super::FRAME_SAMPLES);
        for piece in frames.chunks(ops::CHUNK) {
            samples.extend(step(memory, self.frames, piece)?);
            self.frames += piece.len();
        }
        self.broken = false;
        Ok(samples)
    }
}

impl Codec {
    /// A new line, from silence.
    pub fn stream(&self) -> StreamState {
        StreamState::default()
    }

    /// The `frames.len() * FRAME_SAMPLES` samples that follow those `st` has had. As in `decode`, a code
    /// beyond its codebook is no error: it sounds as the last entry. An end marker passed on by mistake
    /// would be 46 ms of wrong sound, so the caller must check the codes and leave the end marker out.
    ///
    /// After an error in the middle of a call the stream cannot go on, and the samples of that call are
    /// lost. Other streams are not affected.
    pub fn decode_next(&mut self, st: &mut StreamState, frames: &[[u16; 10]]) -> Result<Vec<f32>, String> {
        st.advance(decoder::stream_bytes(self.decoder.precision()), frames, |memory, position, piece| {
            self.decoder.decode_next(&self.gpu, memory, position, piece, &mut self.trace)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::ops::{tests::noise_conv, *};
    use super::*;

    /// A stream of one convolution, with a real error after its memory has changed.
    #[test]
    #[ignore = "needs a GPU"]
    fn an_error_ends_its_stream_and_no_other() {
        const C: usize = 16;
        let gpu = Gpu::new().unwrap();
        let conv = noise_conv(C, TAPS, DILATIONS[2]);
        let (x, y) = (Buf::new((LEAD + CHUNK) * C).unwrap(), Buf::new(CHUNK * C).unwrap());
        let next = |st: &mut StreamState, frames: &[[u16; 10]], fail: bool| {
            st.advance(LEAD * C * 4, frames, |memory, position, piece| {
                let t = piece.len();
                let rows: Vec<f32> = piece.iter().flat_map(|f| (0..C).map(|c| f[c % 10] as f32 / 1024.0)).collect();
                let at = x.rows(LEAD, t, C) as *mut std::ffi::c_void;
                ok("copy to device", unsafe { fuego_kernels::spark_cuda_memcpy_h2d(at, rows.as_ptr() as *const _, rows.len() * 4) })?;
                Carry { memory, used: 0, position }.swap(&gpu, at, LEAD, t, C * 4)?;
                // A history no buffer has room for is refused.
                conv.apply(&gpu, at, y.rows(0, t, C) as *mut _, t, if fail { HEAD } else { LEAD }, false)?;
                download(y.rows(0, t, C), t * C)
            })
        };
        let line = |seed: usize| (0..200).map(|t| std::array::from_fn(|c| ((t * 37 + c * 101 + seed * 13) % 1024) as u16)).collect::<Vec<[u16; 10]>>();
        let bits = |v: Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let (a, b) = (line(1), line(2));
        let alone = |frames: &[[u16; 10]]| {
            let mut st = StreamState::default();
            bits(frames.chunks(20).flat_map(|p| next(&mut st, p, false).unwrap()).collect())
        };
        let (alone_a, alone_b) = (alone(&a), alone(&b));
        assert_eq!(bits(next(&mut StreamState::default(), &a, false).unwrap()), alone_a, "pieces are the whole");

        let (mut st_a, mut st_b, mut got_a, mut got_b) = (StreamState::default(), StreamState::default(), Vec::new(), Vec::new());
        for (i, (pa, pb)) in a.chunks(20).zip(b.chunks(20)).enumerate() {
            match i {
                0..4 => got_a.extend(next(&mut st_a, pa, false).unwrap()),
                4 => assert!(next(&mut st_a, pa, true).unwrap_err().contains("earlier rows")),
                // The same piece again, later ones and an empty one.
                _ => {
                    for piece in [&a[80..100], pa, &[]] {
                        assert!(next(&mut st_a, piece, false).unwrap_err().contains("failed in an earlier call"));
                    }
                }
            }
            got_b.extend(next(&mut st_b, pb, false).unwrap());
        }
        assert_eq!((st_a.frames(), st_b.frames()), (80, 200));
        assert_eq!(bits(got_a), alone_a[..80 * C], "before the error");
        assert_eq!(bits(got_b), alone_b, "the other stream");
        drop(st_a);
        assert_eq!(alone(&a), alone_a, "a new stream after the error");
    }

    #[test]
    fn a_full_or_empty_call_changes_nothing() {
        let mut st = StreamState { frames: MAX_FRAMES - 1, ..Default::default() };
        let mut never = |frames: &[[u16; 10]]| st.advance(16, frames, |_, _, _| panic!("nothing is to be decoded"));
        assert!(never(&[[0; 10]; 2]).unwrap_err().contains("2 more frames after 4095; a stream takes at most 4096"));
        assert_eq!(never(&[]), Ok(Vec::new()));
        assert_eq!((st.frames(), st.bytes(), st.broken), (MAX_FRAMES - 1, 0, false));
    }
}
