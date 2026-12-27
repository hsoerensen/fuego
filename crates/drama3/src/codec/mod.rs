//! The Drama 3 sound codec: ten codes per frame to mono 44.1 kHz samples, and voice clips to codes.

mod audio_in;
mod decoder;
mod encoder;
mod ops;
mod stream;

pub use audio_in::{read_wav, Clip, MAX_CLIP_BYTES, MAX_CLIP_SECONDS};
pub use stream::StreamState;

use crate::files::{check, Listed};
use fuego_model::safetensors::SafetensorsStore;
use std::collections::BTreeMap;

pub const SAMPLE_RATE: u32 = 44_100;
pub const FRAME_SAMPLES: usize = 2048;
/// Positions in the checkpoint's rotary table: 190 s of sound.
pub const MAX_FRAMES: usize = 4096;

/// Hash of `codec.pth` at the model revision, and size and hash of what the converter makes of it.
pub const SOURCE_SHA256: &str = "74fc41c5a7151c6f350af8bd7e5d6e3accfcc7f3dfbfac23afd35af07052bb2f";
const SIZE: u64 = 1_568_793_652;
pub const SHA256: &str = "a443a1eb578c936574aa64c4e123757256e82f49b04093494ab4c6ef19c439c6";

const CONVERTER: &str = "crates/drama3/scripts/drama3_codec_to_safetensors.py";

fn open(path: &str) -> Result<SafetensorsStore, String> {
    let listed = Listed { name: "model.safetensors", size: SIZE, sha256: SHA256 };
    check(std::path::Path::new(path), &[listed]).map_err(|e| format!("{e}; write it from codec.pth with {CONVERTER}"))?;
    SafetensorsStore::open(path)
}

pub struct Codec {
    gpu: ops::Gpu,
    store: SafetensorsStore,
    decoder: decoder::Decoder,
    /// Loaded by the first `encode`: it takes about as much memory as the decoder.
    encoder: Option<encoder::Encoder>,
    /// When set, the output of every block is stored here by name, [rows, channels] row by row.
    /// For comparison runs only: every entry is a blocking copy.
    pub trace: Option<BTreeMap<String, Vec<f32>>>,
}

impl Codec {
    /// `path` is the directory written by `crates/drama3/scripts/drama3_codec_to_safetensors.py`.
    pub fn load(path: &str) -> Result<Self, String> {
        Self::load_as(path, ops::Precision::F16)
    }

    /// With the decoder's convolution stack in float32 instead of FP16: slower, for comparison runs.
    pub fn load_float32(path: &str) -> Result<Self, String> {
        Self::load_as(path, ops::Precision::F32)
    }

    fn load_as(path: &str, precision: ops::Precision) -> Result<Self, String> {
        let store = open(path)?;
        Ok(Self { gpu: ops::Gpu::new()?, decoder: decoder::Decoder::load(&store, precision)?, encoder: None, store, trace: None })
    }

    /// `frames.len() * FRAME_SAMPLES` samples in [-1, 1]. Every call starts from silence. As in the
    /// reference, a code beyond its codebook counts as the last entry.
    pub fn decode(&mut self, frames: &[[u16; 10]]) -> Result<Vec<f32>, String> {
        if frames.len() > MAX_FRAMES {
            return Err(format!("{} frames; the codec takes at most {MAX_FRAMES}", frames.len()));
        }
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        self.decoder.decode(&self.gpu, frames, &mut self.trace)
    }

    /// Codes of mono samples at `SAMPLE_RATE`, one row per started frame.
    pub fn encode(&mut self, samples: &[f32]) -> Result<Vec<[u16; 10]>, String> {
        if samples.is_empty() {
            return Err("no samples to encode".into());
        }
        if samples.len() > MAX_FRAMES * FRAME_SAMPLES {
            return Err(format!("{} samples; the codec takes at most {}", samples.len(), MAX_FRAMES * FRAME_SAMPLES));
        }
        if self.encoder.is_none() {
            self.encoder = Some(encoder::Encoder::load(&self.store)?);
        }
        self.encoder.as_ref().unwrap().encode(&self.gpu, samples, &mut self.trace)
    }
}

/// How many codes of these frames are beyond their codebook, so that the codec takes its last entry. The model
/// draws from 4096 codes for every codebook, and nine of them have fewer entries.
pub fn limited_codes(frames: &[crate::Frame]) -> usize {
    frames.iter().flat_map(|f| f[1..].iter().zip(decoder::BOOK_SIZES)).filter(|&(&code, size)| code >= size as i32).count()
}

/// A mono 16-bit WAV file.
pub fn wav_pcm16(samples: &[f32], rate: u32) -> Vec<u8> {
    let bytes = samples.len() as u32 * 2;
    let mut out = Vec::with_capacity(44 + bytes as usize);
    out.extend(b"RIFF");
    out.extend((36 + bytes).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes()); // PCM
    out.extend(1u16.to_le_bytes()); // channels
    out.extend(rate.to_le_bytes());
    out.extend((rate * 2).to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend(bytes.to_le_bytes());
    out.extend(samples.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_or_other_file_is_refused_with_the_converter_named() {
        let dir = std::env::temp_dir().join(format!("fuego-codec-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let refused = || open(dir.to_str().unwrap()).err().unwrap();
        let missing = refused();
        std::fs::write(dir.join("model.safetensors"), "something else").unwrap();
        let other = refused();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(other.contains("found 14 bytes"), "{other}");
        for error in [missing, other] {
            for want in ["model.safetensors: ", "expected 1568793652 bytes", SHA256, crate::files::REVISION, CONVERTER] {
                assert!(error.contains(want), "{want} is not in {error}");
            }
        }
    }

    #[test]
    fn the_converter_names_the_hashes_of_the_accepted_files() {
        let script = include_str!("../../scripts/drama3_codec_to_safetensors.py");
        for hash in [SOURCE_SHA256, SHA256] {
            assert!(script.contains(hash), "{hash}");
        }
    }

    #[test]
    fn codes_beyond_their_codebook_are_counted() {
        let mut frame = [1023; 11];
        (frame[0], frame[1]) = (250_000, 4095); // the main token is no code
        assert_eq!(limited_codes(&[frame]), 0);
        (frame[2], frame[7], frame[10]) = (1024, 1706, 4095);
        assert_eq!(limited_codes(&[[0; 11], frame]), 3);
    }

    #[test]
    fn wav_header_and_samples() {
        let w = wav_pcm16(&[0.0, 1.0, -1.0, 2.0, 0.5], 44_100);
        assert_eq!(w.len(), 54);
        assert_eq!(&w[..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(w[4..8].try_into().unwrap()), 46);
        assert_eq!(&w[8..16], b"WAVEfmt ");
        assert_eq!(u32::from_le_bytes(w[24..28].try_into().unwrap()), 44_100);
        assert_eq!(u32::from_le_bytes(w[28..32].try_into().unwrap()), 88_200);
        assert_eq!(&w[36..40], b"data");
        assert_eq!(u32::from_le_bytes(w[40..44].try_into().unwrap()), 10);
        let pcm: Vec<i16> = w[44..].chunks(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
        assert_eq!(pcm, [0, 32767, -32767, 32767, 16384]);
    }
}
