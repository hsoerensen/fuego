//! For tests and benchmarks: a folder with what every finished line was made from. It holds texts and sound,
//! so the server writes it only when started with --takes, and no more than `MOST` there.

use super::request::Line;
use super::worker::Finished;
use super::ApiError;
use crate::commands::write_all;
use axum::http::StatusCode;
use fuego_drama3::codec::{wav_pcm16, SAMPLE_RATE};
use fuego_drama3::record::{codebooks, sha256, sound_record, Heard, Made, Take, VoiceState};
use fuego_drama3::SpokenPart;
use serde_json::json;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

/// Takes, and bytes of their files, of one run of the server.
const MOST: (usize, u64) = (10_000, 8 << 30);

pub struct Takes {
    dir: PathBuf,
    max_seq: usize,
    clip_codes: Option<&'static str>,
    prompt_products: Option<&'static str>,
    next: AtomicU64,
    most: (usize, u64),
    written: Mutex<Written>,
}

#[derive(Default)]
struct Written {
    takes: usize,
    bytes: u64,
    /// A take did not fit any more.
    full: bool,
    /// Name and hash of every record by the hash of its codes, so that a redo names the take it heard.
    by_codes: HashMap<String, (String, String)>,
}

fn codes_hash(codes: &[Vec<i32>]) -> String {
    sha256(json!(codes).to_string().as_bytes())
}

impl Takes {
    /// `dir` must be empty, so that no take of an earlier run is taken for one of this run.
    pub fn new(dir: &str, max_seq: usize, clip_codes: Option<&'static str>, prompt_products: Option<&'static str>) -> Result<Self, String> {
        let fail = |e| format!("--takes {dir}: {e}");
        std::fs::create_dir_all(dir).map_err(fail)?;
        if std::fs::read_dir(dir).map_err(fail)?.next().is_some() {
            return Err(format!("--takes {dir}: the folder is not empty"));
        }
        Ok(Self { dir: dir.into(), max_seq, clip_codes, prompt_products, next: AtomicU64::new(1), most: MOST, written: Mutex::default() })
    }

    #[cfg(test)]
    pub fn for_test(dir: &std::path::Path) -> Self {
        Self::for_test_with(dir, MOST)
    }

    #[cfg(test)]
    pub fn for_test_with(dir: &std::path::Path, most: (usize, u64)) -> Self {
        Self { dir: dir.into(), max_seq: 512, clip_codes: None, prompt_products: None, next: AtomicU64::new(1), most, written: Mutex::default() }
    }

    fn full(&self) -> ApiError {
        let message = format!("the folder of --takes is full: at most {} takes and {} bytes; start the server again with an empty one", self.most.0, self.most.1);
        ApiError::new(StatusCode::INSUFFICIENT_STORAGE, "takes_full", message)
    }

    /// An error once a take did not fit, so that no more lines are made for nothing.
    pub fn has_room(&self) -> Result<(), ApiError> {
        let w = self.written.lock().unwrap();
        if w.full || w.takes >= self.most.0 { Err(self.full()) } else { Ok(()) }
    }

    /// Counts a take before it is written, so that several at once cannot go over the limit together.
    fn reserve(&self, bytes: u64) -> Result<(), ApiError> {
        let mut w = self.written.lock().unwrap();
        if w.takes >= self.most.0 || w.bytes + bytes > self.most.1 {
            w.full = true;
            return Err(self.full());
        }
        (w.takes, w.bytes) = (w.takes + 1, w.bytes + bytes);
        Ok(())
    }

    /// A name for the next line; the numbers follow the requests.
    pub fn name(&self) -> String {
        format!("take{:06}", self.next.fetch_add(1, Ordering::Relaxed))
    }

    /// Codes of a take from this folder are named by its record, others by their own hash.
    fn heard(&self, parts: &[SpokenPart]) -> Vec<Heard> {
        let written = self.written.lock().unwrap();
        parts.iter().map(|p| {
            let own = codes_hash(&p.codes);
            let (codes, sha256) = match written.by_codes.get(&own) {
                Some((name, hash)) => (Some(name.clone()), hash.clone()),
                None => (None, own),
            };
            Heard { text: p.transcript.clone(), codes, sha256 }
        }).collect()
    }

    /// Writes NAME.json as `drama3` does, NAME.wav, and NAME.wav.json as `drama3-wav` does: each is written beside
    /// its place first, and NAME.json is put there last. One that exists is never changed.
    pub fn write(&self, name: &str, line: &Line, streamed: bool, made: &Finished, sound: &[f32]) -> Result<(), ApiError> {
        let (references, earlier) = (self.heard(&made.references), self.heard(&line.earlier));
        let made_as = match Made::alone_or_redone(&line.text, &earlier) {
            Made::Redone => Made::Redone,
            _ if streamed => Made::Streamed,
            _ if made.largest_batch > 1 => Made::Together,
            other => other,
        };
        let record = Take {
            text: &line.text, references: &references, earlier_takes: &earlier, prompt: &made.prompt, params: &line.params,
            frame_limit: line.limit, max_seq: self.max_seq, clip_codes: self.clip_codes, prompt_products: self.prompt_products,
            made: made_as,
            voice_state: if made.new_voice { VoiceState::Fresh } else { VoiceState::Restored }, largest_batch: made.largest_batch, frames: &made.frames, ended: made.ended,
        }.record().to_string();
        let codes = format!("{name}.json");
        let wav = wav_pcm16(sound, SAMPLE_RATE);
        let of_sound = sound_record(&codes, &sha256(record.as_bytes()), sound.len(), &wav).to_string();
        let files = [(format!("{name}.wav"), &wav[..]), (format!("{name}.wav.json"), of_sound.as_bytes()), (codes, record.as_bytes())].map(|(file, bytes)| (self.dir.join(file), bytes));
        let size = files.iter().map(|f| f.1.len() as u64).sum();
        self.reserve(size)?;
        let there = files.iter().find(|f| f.0.symlink_metadata().is_ok()).map(|f| format!("{} is there already", f.0.display()));
        if let Err(e) = there.map_or_else(|| write_all(&files.each_ref().map(|f| (f.0.as_path(), f.1))), Err) {
            let mut w = self.written.lock().unwrap();
            (w.takes, w.bytes) = (w.takes - 1, w.bytes - size);
            eprintln!("serve: {e}");
            return Err(ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "take_not_written", "the take could not be written to the folder of --takes"));
        }
        // Of several takes with the same codes, as from one seed, the first stands for all.
        self.written.lock().unwrap().by_codes.entry(codes_hash(&codebooks(&made.frames))).or_insert_with(|| (format!("{name}.json"), sha256(record.as_bytes())));
        Ok(())
    }
}
