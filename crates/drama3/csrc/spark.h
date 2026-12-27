// Values chosen for the GPU of the DGX Spark (GB10). On another chip these are the ones to measure again: build
// each candidate and compare time and results. None of them changes a result. Sizes of the model are not here.
#pragma once

// ---- The chip ----
constexpr int GPU_CORES = 48;
constexpr int CORE_THREADS = 2048;      // threads a core holds at once

// Blocks of `threads` threads that fill the GPU.
constexpr int full_gpu(int threads) { return GPU_CORES * (CORE_THREADS / threads); }

// ---- Dense products of one row per line ----
// Weight rows per block for `lines` lines. With four, 9 to 12 lines need over 128 registers per thread, and then a core
// holds one block, too few to keep the memory busy. For 1 and 2 lines four are 1% faster.
__host__ __device__ constexpr int line_rows(int lines) { return lines <= 2 ? 4 : 2; }
// Blocks a core must have room for, which limits the registers of a thread.
__host__ __device__ constexpr int line_blocks(int lines) { return lines <= 2 ? 2 : 3; }
constexpr int LINE_SINGLE_SUMS = 6;     // up to here every sum over a warp is added separately

// ---- Shared with src/spark.rs, which a test compares ----
constexpr int MAX_LINES = 12;           // lines of one pass
constexpr int PACK_GROUP = 128;         // weights that share a base exponent in the 12-bit form
constexpr int PACK_SHIFT = 7;
static_assert(1 << PACK_SHIFT == PACK_GROUP, "PACK_SHIFT follows PACK_GROUP");
constexpr int CONV_COLS = 64;           // outputs of a weight panel, and of a block, of the float32 convolution; the encoder's widths are multiples of it
constexpr int CONV_PANEL = 32;          // outputs of a weight panel of the FP16 convolution
constexpr int SLICE_BYTES = 32;         // input channels a convolution reads at a time, in bytes

// ---- Experts, attention and sampler ----
constexpr int D3_ITEM = 32;             // activation rows that share one read of an expert; fp8_strip is written for 32
constexpr int D3_STRIP = 128;           // weight rows of an expert block, 16 per warp
constexpr int ATTENTION_AHEAD = 8;      // cache rows a warp loads at once
constexpr int D3_SHORT = 512;           // most candidates the short sort takes; at most the 512 threads of its block
constexpr int WANT_MAIN = 256;          // candidates of the main token that are sorted at least

// ---- Codec ----
constexpr int CODEC_GROUP = 32;         // rows of a head that share one read of their keys and values
constexpr int CONV_ROWS = 128;          // output rows of a block of the float32 convolution
constexpr int CONV_THREADS = 128;
constexpr int CONV_R = 8, CONV_V = 2;   // a thread sums R rows of V x 4 float32 outputs; more would leave a core too few blocks
// FP16 convolution: a warp sums 16 * [0] rows of 8 * [1] outputs, a block has [2] x [3] warps.
constexpr int CONV_LARGE[4] = {2, 12, 8, 1};  // 256 rows, 96 outputs
constexpr int CONV_SMALL[4] = {1, 2, 2, 2};   // 32 rows, 32 outputs
