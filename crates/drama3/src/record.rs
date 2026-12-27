//! What a take and its sound were made from, for the files beside them.

use crate::codec::limited_codes;
use crate::files::{MODEL, REVISION};
use crate::{
    Frame, Prompt, SamplerParams, CODE_TOP_K, NUM_CODEBOOKS, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P, RAS_WINDOW,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::Path;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn sha256(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

pub fn sha256_file(path: &Path) -> Result<String, String> {
    use std::io::Read;
    let fail = |e| format!("read {}: {e}", path.display());
    let (mut file, mut hash) = (std::fs::File::open(path).map_err(fail)?, Sha256::new());
    let mut buf = vec![0; 1 << 20];
    loop {
        match file.read(&mut buf).map_err(fail)? {
            0 => return Ok(hex(&hash.finalize())),
            n => hash.update(&buf[..n]),
        }
    }
}

pub fn engine() -> Value {
    json!({"name": "fuego-drama3", "version": env!("CARGO_PKG_VERSION"), "commit": fuego_build_commit::COMMIT})
}

/// `engine` for frames made with other prompt products than the usual ones, which gives other bytes.
pub fn engine_with(prompt_products: Option<&str>) -> Value {
    let mut engine = engine();
    if let Some(name) = prompt_products {
        engine["prompt_products"] = json!(name);
    }
    engine
}

/// The file beside a WAV: which codes, codec and program the sound came from.
pub fn sound_record(codes_name: &str, codes_sha256: &str, samples: usize, wav: &[u8]) -> Value {
    json!({
        "format": "fuego-drama3-wav", "format_version": 1, "engine": engine(),
        "codes": codes_name, "codes_sha256": codes_sha256, "codec_sha256": crate::codec::SHA256, "codec_source_sha256": crate::codec::SOURCE_SHA256,
        "sample_rate": crate::codec::SAMPLE_RATE, "samples": samples, "wav_sha256": sha256(wav),
    })
}

/// Ten lists of codes, one entry per frame.
pub fn codebooks(frames: &[Frame]) -> Vec<Vec<i32>> {
    (1..=NUM_CODEBOOKS).map(|c| frames.iter().map(|f| f[c]).collect()).collect()
}

/// A clip or an earlier take that the prompt holds: its transcript, and the codes file with its hash.
/// Codes that came without a file have no name, and the hash is that of ten lists as compact JSON.
pub struct Heard {
    pub text: String,
    pub codes: Option<String>,
    pub sha256: String,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Made {
    /// One line, one request.
    Alone,
    /// The model heard an earlier take of the same text.
    Redone,
    /// Another line was speaking during one of its steps.
    Together,
    /// The sound was made piece by piece while the line was speaking, whoever spoke beside it.
    Streamed,
}

impl Made {
    pub fn alone_or_redone(text: &str, earlier_takes: &[Heard]) -> Self {
        if earlier_takes.iter().any(|h| h.text == text) { Self::Redone } else { Self::Alone }
    }
}

#[derive(Clone, Copy)]
pub enum VoiceState {
    /// The whole prompt ran for this take.
    Fresh,
    /// The take continued from a saved reference turn.
    Restored,
}

pub struct Take<'a> {
    pub text: &'a str,
    pub references: &'a [Heard],
    pub earlier_takes: &'a [Heard],
    pub prompt: &'a Prompt,
    pub params: &'a SamplerParams,
    pub frame_limit: usize,
    pub max_seq: usize,
    /// How the clips became codes, if not by the exact encoder.
    pub clip_codes: Option<&'static str>,
    /// How the prompt was multiplied, if not in the usual way.
    pub prompt_products: Option<&'static str>,
    pub made: Made,
    pub voice_state: VoiceState,
    /// The most lines that shared one of its steps, itself included.
    pub largest_batch: usize,
    pub frames: &'a [Frame],
    /// The model chose the end token; otherwise the frame limit ended the take.
    pub ended: bool,
}

impl Take<'_> {
    /// The request, the prompt rows that ran, the settings, the result, the version and commit of this
    /// program, and the model revision its files were checked against. Not in it, because the program does
    /// not know them: hashes of the program file and the clips. `prompt` and `frames` are rows of the main token and the ten codes; the end
    /// token is not a frame. `codes` holds the same frames as ten lists. Both are as the model drew them;
    /// `limited_codes`, if it is there, counts those beyond their codebook, which the codec takes as its last entry.
    pub fn record(&self) -> Value {
        let heard = |parts: &[Heard]| parts.iter().map(|p| json!({"text": p.text, "codes": p.codes, "sha256": p.sha256})).collect::<Vec<_>>();
        let (p, greedy) = (self.params, self.params.greedy != 0);
        let mut record = json!({
            "format": "fuego-drama3-take", "format_version": 1, "engine": engine_with(self.prompt_products), "model": MODEL, "model_revision": REVISION,
            "text": self.text, "references": heard(self.references), "earlier_takes": heard(self.earlier_takes),
            "made": match self.made { Made::Alone => "alone", Made::Redone => "redone", Made::Together => "together", Made::Streamed => "streamed" },
            "seed": p.seed, "greedy": greedy, "temperature": p.temperature, "top_p": p.top_p,
            "top_k": (p.top_k != i32::MAX).then_some(p.top_k), "code_top_k": p.top_k.min(CODE_TOP_K),
            "repeat_rule": (!greedy).then(|| json!({"window": RAS_WINDOW, "temperature": RAS_TEMPERATURE, "top_p": RAS_TOP_P, "top_k": RAS_TOP_K})),
            "frame_limit": self.frame_limit, "max_seq": self.max_seq, "sample_rate": crate::codec::SAMPLE_RATE,
            "voice_state": match self.voice_state { VoiceState::Fresh => "fresh", VoiceState::Restored => "restored" },
            "largest_batch": self.largest_batch,
            "finish_reason": if self.ended { "stop" } else { "length" },
            "prompt": self.prompt.rows, "frames": self.frames, "codes": codebooks(self.frames),
        });
        if let Some(mode) = self.clip_codes {
            record["clip_codes"] = json!(mode);
        }
        let limited = limited_codes(self.frames);
        if limited > 0 {
            record["limited_codes"] = json!(limited);
        }
        record
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(t: i32) -> Frame {
        std::array::from_fn(|c| t + c as i32)
    }

    fn heard(text: &str, codes: &str) -> Heard {
        Heard { text: text.into(), codes: Some(codes.into()), sha256: sha256(codes.as_bytes()) }
    }

    #[test]
    fn a_take_records_how_it_was_made() {
        let prompt = Prompt { reference_rows: 1, rows: vec![row(0), row(100)] };
        let (clip, params, frames) = ([heard("Clip.", "a.json")], SamplerParams::with_seed(u64::MAX), [row(200), row(300)]);
        let take = Take {
            text: "[calm] Hi.", references: &clip, earlier_takes: &[], prompt: &prompt, params: &params, frame_limit: 50, max_seq: 150, clip_codes: None, prompt_products: None,
            made: Made::Alone, voice_state: VoiceState::Fresh, largest_batch: 1, frames: &frames, ended: true,
        };
        let d = take.record();
        assert!(d.get("clip_codes").is_none(), "the exact mode's record stays as it was");
        assert!(d["engine"].get("prompt_products").is_none(), "and that of the usual products");
        for (key, want) in [
            ("model", json!("fishaudio/drama-3")), ("model_revision", json!(REVISION)), ("text", json!("[calm] Hi.")), ("made", json!("alone")), ("seed", json!(u64::MAX)), ("greedy", json!(false)),
            ("temperature", json!(1.0)), ("top_p", json!(0.9)), ("top_k", Value::Null), ("code_top_k", json!(30)),
            ("repeat_rule", json!({"window": 16, "temperature": 1.0, "top_p": 0.95, "top_k": 30})),
            ("frame_limit", json!(50)), ("max_seq", json!(150)), ("sample_rate", json!(44100)), ("voice_state", json!("fresh")),
            ("finish_reason", json!("stop")), ("references", json!([{"text": "Clip.", "codes": "a.json", "sha256": sha256(b"a.json")}])),
            ("prompt", json!([row(0), row(100)])), ("frames", json!([row(200), row(300)])),
        ] {
            assert_eq!(d[key], want, "{key}");
        }
        assert_eq!((&d["codes"][0], &d["codes"][9]), (&json!([201, 301]), &json!([210, 310])));
        assert_eq!(d["engine"]["commit"], json!(fuego_build_commit::COMMIT));
        assert!(d.get("limited_codes").is_none());

        let mut beyond = row(300);
        beyond[7] = 1706;
        let d = Take { frames: &[row(200), beyond], ..take }.record();
        assert_eq!((&d["limited_codes"], &d["codes"][6], &d["frames"][1]), (&json!(1), &json!([207, 1706]), &json!(beyond)), "the record keeps the drawn code");

        let greedy = SamplerParams { top_k: 5, ..SamplerParams::greedy() };
        let again = [heard("Another line.", "b.json"), heard("[calm] Hi.", "line01.json")];
        let d = Take { params: &greedy, earlier_takes: &again, made: Made::Redone, ended: false, clip_codes: Some("other"), prompt_products: Some("joined"), ..take }.record();
        assert_eq!(d["engine"]["prompt_products"], "joined");
        for (key, want) in [
            ("made", json!("redone")), ("clip_codes", json!("other")), ("finish_reason", json!("length")),
            ("top_k", json!(5)), ("code_top_k", json!(5)), ("repeat_rule", Value::Null),
        ] {
            assert_eq!(d[key], want, "{key}");
        }
        assert_eq!(d["earlier_takes"][1]["sha256"], json!(sha256(b"line01.json")));
        assert_eq!(Made::alone_or_redone("[calm] Hi.", &again), Made::Redone);
        assert_eq!(Made::alone_or_redone("[calm] Hi.", &again[..1]), Made::Alone, "another line was heard, this one is new");
    }

    #[test]
    fn hashes_are_sha256() {
        let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let path = std::env::temp_dir().join(format!("fuego-drama3-sha-{}", std::process::id()));
        std::fs::write(&path, "abc").unwrap();
        let of_file = sha256_file(&path);
        std::fs::remove_file(&path).unwrap();
        assert_eq!((sha256(b"abc").as_str(), of_file.unwrap().as_str()), (abc, abc));
    }
}
