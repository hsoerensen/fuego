//! Values chosen for the DGX Spark (GB10): on another chip these are the ones to measure again. Those of the
//! kernels are in `csrc/spark.h`; what both sides need is in both, and the test compares it.

/// Lines of one pass, of the model and of the codec.
pub(crate) const MAX_LINES: usize = 12;
/// Weights that share a base exponent in the 12-bit form.
pub(crate) const PACK_GROUP: usize = 128;
/// Outputs that the weights of a float32 convolution are grouped by.
pub(crate) const CONV_COLS: usize = 64;
/// The same for FP16.
pub(crate) const CONV_PANEL: usize = 32;
/// Input channels a convolution reads at a time, in bytes.
pub(crate) const SLICE_BYTES: usize = 32;

/// Frames the convolution stack of the codec handles at once; bounds its memory.
pub(crate) const CODEC_FRAMES: usize = 128;

/// About how long a layer of a prompt pass takes, in microseconds: in any case, for each of the first
/// `LAYER_ROWS` rows, for each later one, and for each piece after the first. Fitted to the medians of 16 passes of
/// 1 to 24 pieces and 25 to 2328 rows, which it meets within 6%; one layer in ten took up to 1.25 times its median.
pub(crate) const LAYER_US: usize = 1240;
pub(crate) const LAYER_ROW_US: usize = 15;
pub(crate) const LAYER_ROWS: usize = 180;
pub(crate) const LAYER_LATER_ROW_US: usize = 5;
pub(crate) const LAYER_PIECE_US: usize = 216;
/// The same for the tower of one piece of a pass: in any case, and for each row.
pub(crate) const TOWER_US: usize = 10_300;
pub(crate) const TOWER_ROW_US: usize = 26;
/// The usual time for prompts in a step in which lines speak, in milliseconds.
pub(crate) const PROMPT_MS: u64 = 34;
/// The most voices one pass reads while lines wait for their first sound. 1, 2, 4 and 12 were tried.
pub(crate) const VOICES_AT_ONCE: usize = 4;

/// Rows of one prompt in one pass. Not a setting: another cut changes the results of longer prompts.
pub(crate) const PROMPT_ROWS: usize = 1024;
/// Rows of all prompts in one pass while nobody speaks, and what the scratch memory of prompts is made for, about 63 KB
/// each. A pass reads nearly every expert, so fewer passes read less; 12 lines with new voices have about 2400 rows.
pub(crate) const PASS_ROWS: usize = 2560;
/// Rows a line can have in the caches unless the caller says otherwise.
pub const DEFAULT_MAX_SEQ: usize = 16384;
/// CPU threads that pack the weights while they are loaded.
pub(crate) const PACK_THREADS: usize = 8;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernels_and_rust_have_the_same_values() {
        let header = include_str!("../csrc/spark.h");
        let shared = [("MAX_LINES", MAX_LINES), ("PACK_GROUP", PACK_GROUP), ("CONV_COLS", CONV_COLS), ("CONV_PANEL", CONV_PANEL), ("SLICE_BYTES", SLICE_BYTES)];
        for (name, here) in shared {
            let there = header.split_once(&format!("constexpr int {name} = ")).and_then(|(_, v)| v.split_once(';')).map(|(v, _)| v);
            assert_eq!(there, Some(here.to_string().as_str()), "{name}");
        }
    }
}
