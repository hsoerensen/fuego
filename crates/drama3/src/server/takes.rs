//! For tests and benchmarks: a folder with what every finished line was made from. It holds texts and sound,
//! so the server writes it only when started with --takes.

use super::request::Line;
use super::worker::Finished;
use fuego_drama3::codec::{wav_pcm16, SAMPLE_RATE};
use fuego_drama3::record::{codebooks, sha256, sound_record, Heard, Made, Take, VoiceState};
use fuego_drama3::SpokenPart;
use serde_json::json;
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

pub struct Takes {
    dir: PathBuf,
    max_seq: usize,
    clip_codes: Option<&'static str>,
    prompt_products: Option<&'static str>,
    next: AtomicU64,
    /// Name and hash of every record by the hash of its codes, so that a redo names the take it heard.
    written: Mutex<HashMap<String, (String, String)>>,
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
        Ok(Self { dir: dir.into(), max_seq, clip_codes, prompt_products, next: AtomicU64::new(1), written: Mutex::default() })
    }

    #[cfg(test)]
    pub fn for_test(dir: &Path) -> Self {
        Self { dir: dir.into(), max_seq: 512, clip_codes: None, prompt_products: None, next: AtomicU64::new(1), written: Mutex::default() }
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
            let (codes, sha256) = match written.get(&own) {
                Some((name, hash)) => (Some(name.clone()), hash.clone()),
                None => (None, own),
            };
            Heard { text: p.transcript.clone(), codes, sha256 }
        }).collect()
    }

    /// Writes NAME.json as `drama3` does, NAME.wav, and NAME.wav.json as `drama3-wav` does.
    pub fn write(&self, name: &str, line: &Line, streamed: bool, made: &Finished, sound: &[f32]) -> Result<(), String> {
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
        for (file, bytes) in [(codes, record.as_bytes()), (format!("{name}.wav"), &wav[..]), (format!("{name}.wav.json"), of_sound.as_bytes())] {
            create(&self.dir.join(file), bytes)?;
        }
        // Of several takes with the same codes, as from one seed, the first stands for all.
        self.written.lock().unwrap().entry(codes_hash(&codebooks(&made.frames))).or_insert_with(|| (format!("{name}.json"), sha256(record.as_bytes())));
        Ok(())
    }
}

/// Writes a new file; one that exists is never changed.
fn create(path: &Path, bytes: &[u8]) -> Result<(), String> {
    std::fs::File::create_new(path).and_then(|mut f| f.write_all(bytes)).map_err(|e| format!("write {}: {e}", path.display()))
}
