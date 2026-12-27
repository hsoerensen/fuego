//! Fish Audio Drama 3: a 40-layer routed-expert backbone that emits one main token per audio
//! frame, and a 13-layer tower that turns it into the ten codes of that frame.

pub mod codec;
mod config;
mod engine;
mod ffi;
pub mod files;
#[cfg(no_cuda)]
mod no_cuda;
mod once;
mod packed;
mod prompt;
pub mod record;
mod sampling;
mod spark;

pub use codec::Codec;
pub use config::Drama3Config;
pub use engine::batch::{BatchError, Drama3Batch, LineId, StepOut, MAX_LINES, PROMPT_TIME};
pub use engine::{Drama3Runner, JoinedPrompts, RowCheck, Sampled, Snapshot};
pub use prompt::{build_prompt, Prompt, SpokenPart};
pub use sampling::{ras_window, SamplerParams, CODE_TOP_K, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P, RAS_WINDOW};
pub use spark::DEFAULT_MAX_SEQ;

pub const NUM_CODEBOOKS: usize = 10;
pub const CODEBOOK_SIZE: usize = 4096;
/// One model row: the main token, then the ten codes (zero for text).
pub type Frame = [i32; NUM_CODEBOOKS + 1];
