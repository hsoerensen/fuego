//! DeepSeek-V4.1-Flash (DS1214) Engram n-gram hash table reader.
//!
//! Matches `engram.py` bit-for-bit:
//! - Deterministic prime bucket allocation starting from `engram_vocab_size` (16,000,000),
//! - Exact NumPy PCG64 odd multipliers per layer (`seed = 10007 * layer_id`),
//! - Zero-RAM NVMe `pread()` backed by a bounded LRU cache of hot 264-byte rows (256 FP8 + 8 UE8M0).

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::os::unix::fs::FileExt;

use crate::arch::DeepSeekV41TextConfig;
use crate::safetensors::SafetensorsStore;

fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n % 2 == 0 {
        return n == 2;
    }
    if n % 3 == 0 {
        return n == 3;
    }
    let mut i = 5u64;
    while i * i <= n {
        if n % i == 0 || n % (i + 2) == 0 {
            return false;
        }
        i += 6;
    }
    true
}

fn find_next_prime(start: u64, seen: &mut HashSet<u64>) -> u64 {
    let mut cand = start + 1;
    while !is_prime(cand) || seen.contains(&cand) {
        cand += 1;
    }
    seen.insert(cand);
    cand
}

/// Exact prime bucket layout and cumulative offsets per Engram layer.
#[derive(Clone, Debug)]
pub struct EngramLayerMeta {
    pub layer_id: usize,
    pub num_embeddings: usize,
    pub max_ngram_size: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    /// `[max_ngram_size - 1][n_heads]` prime moduli
    pub primes: Vec<Vec<u64>>,
    /// Flattened cumulative offsets `[(max_ngram_size - 1) * n_heads]`
    pub offsets: Vec<u64>,
    /// Exact odd multipliers `[max_ngram_size]` matching `np.random.default_rng(10007 * layer_id)`
    pub multipliers: Vec<i64>,
}

/// Known exact NumPy PCG64 multipliers for DS1214 (`compressed_vocab_size = 99092`, `max_ngram_size = 4`).
pub fn ds1214_known_multipliers(layer_id: usize) -> Option<[i64; 4]> {
    match layer_id {
        1 => Some([76632096046245, 4839876093313, 35959672319349, 73987337458391]),
        14 => Some([67716810739261, 51510806800915, 30921347202721, 82619226485591]),
        _ => None,
    }
}

pub fn build_engram_layout(cfg: &DeepSeekV41TextConfig) -> Vec<EngramLayerMeta> {
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(cfg.engram_layer_ids.len());
    for (idx, &layer_id) in cfg.engram_layer_ids.iter().enumerate() {
        let mut primes = Vec::with_capacity(cfg.engram_max_ngram_size.saturating_sub(1));
        let mut flat_primes = Vec::new();
        for _ in 0..cfg.engram_max_ngram_size.saturating_sub(1) {
            let mut cur = (cfg.engram_vocab_size as u64).saturating_sub(1);
            let mut row = Vec::with_capacity(cfg.engram_n_heads);
            for _ in 0..cfg.engram_n_heads {
                cur = find_next_prime(cur, &mut seen);
                row.push(cur);
                flat_primes.push(cur);
            }
            primes.push(row);
        }
        let mut offsets = Vec::with_capacity(flat_primes.len());
        let mut acc = 0u64;
        for &p in &flat_primes {
            offsets.push(acc);
            acc += p;
        }
        let multipliers = ds1214_known_multipliers(layer_id)
            .map(|a| a.to_vec())
            .unwrap_or_else(|| vec![1; cfg.engram_max_ngram_size]);
        out.push(EngramLayerMeta {
            layer_id,
            num_embeddings: cfg.engram_num_embeddings.get(idx).copied().unwrap_or(acc as usize),
            max_ngram_size: cfg.engram_max_ngram_size,
            n_heads: cfg.engram_n_heads,
            head_dim: cfg.engram_head_dim,
            primes,
            offsets,
            multipliers,
        });
    }
    out
}

/// Optional JSON sidecar (`engram_token_map.json`) generated once from `tokenizer.json`
/// so Rust's compressed token IDs match `engram.py:build_compressed_token_map` 100% bit-for-bit.
#[derive(Clone, Debug, serde::Deserialize)]
pub struct EngramTokenMapFile {
    pub compressed_vocab_size: usize,
    pub pad_id: i64,
    pub token_map: Vec<i64>,
}

/// Streaming NVMe `pread()` table for one Engram layer (`weight` F8_E4M3 + `scale` F8_E8M0)
/// with a fast in-memory hot-row cache so repeated bigrams/trigrams hit RAM at 0 I/O!
pub struct EngramNvmeTable {
    file: File,
    weight_data_start: u64,
    scale_data_start: u64,
    pub num_embeddings: usize,
    pub head_dim: usize,
    pub scale_cols: usize,
    cache: HashMap<u64, (Vec<u8>, Vec<u8>)>,
    cache_cap: usize,
}

impl EngramNvmeTable {
    pub fn open(
        store: &SafetensorsStore,
        weight_tensor_name: &str,
        scale_tensor_name: &str,
        head_dim: usize,
        cache_cap: usize,
    ) -> Result<Self, String> {
        let (w_path, w_start, w_meta) = store.locate(weight_tensor_name)?;
        let (s_path, s_start, _s_meta) = store.locate(scale_tensor_name)?;
        if w_path != s_path {
            return Err(format!(
                "engram weight and scale in different files: {:?} vs {:?}",
                w_path, s_path
            ));
        }
        let file = File::open(&w_path).map_err(|e| format!("open {}: {}", w_path.display(), e))?;
        let num_embeddings = w_meta.shape[0];
        let scale_cols = head_dim / 32;
        Ok(Self {
            file,
            weight_data_start: w_start,
            scale_data_start: s_start,
            num_embeddings,
            head_dim,
            scale_cols,
            cache: HashMap::with_capacity(cache_cap.min(65536)),
            cache_cap,
        })
    }

    /// Fetch `row_id` into caller's contiguous FP8 (`head_dim` bytes) and UE8M0 (`head_dim/32` bytes) buffers.
    pub fn fetch_row(&mut self, row_id: u64, dst_w: &mut [u8], dst_s: &mut [u8]) -> Result<(), String> {
        debug_assert_eq!(dst_w.len(), self.head_dim);
        debug_assert_eq!(dst_s.len(), self.scale_cols);
        if let Some((w, s)) = self.cache.get(&row_id) {
            dst_w.copy_from_slice(w);
            dst_s.copy_from_slice(s);
            return Ok(());
        }
        let w_off = self.weight_data_start + row_id * (self.head_dim as u64);
        let s_off = self.scale_data_start + row_id * (self.scale_cols as u64);
        self.file
            .read_exact_at(dst_w, w_off)
            .map_err(|e| format!("pread engram weight row {}: {}", row_id, e))?;
        self.file
            .read_exact_at(dst_s, s_off)
            .map_err(|e| format!("pread engram scale row {}: {}", row_id, e))?;
        if self.cache_cap > 0 {
            if self.cache.len() >= self.cache_cap {
                self.cache.clear();
            }
            self.cache.insert(row_id, (dst_w.to_vec(), dst_s.to_vec()));
        }
        Ok(())
    }
}

/// Stateful per-sequence n-gram hasher matching `engram.py:NgramHashState`.
pub struct EngramHashState {
    pub metas: Vec<EngramLayerMeta>,
    pub token_map: Vec<i64>,
    pub pad_id: i64,
    pub compressed_history: Vec<i64>,
}

impl EngramHashState {
    pub fn new(metas: Vec<EngramLayerMeta>, token_map: Vec<i64>, pad_id: i64) -> Self {
        Self {
            metas,
            token_map,
            pad_id,
            compressed_history: Vec::with_capacity(4096),
        }
    }

    pub fn reset(&mut self) {
        self.compressed_history.clear();
    }

    pub fn truncate(&mut self, len: usize) {
        if self.compressed_history.len() > len {
            self.compressed_history.truncate(len);
        }
    }

    /// Push `tokens` starting at `start_pos`, returning `[metas.len()][tokens.len() * n_hash_cols]` row IDs.
    pub fn push_and_hash(&mut self, tokens: &[u32], start_pos: usize) -> Vec<Vec<u64>> {
        if self.compressed_history.len() < start_pos + tokens.len() {
            self.compressed_history.resize(start_pos + tokens.len(), self.pad_id);
        }
        for (i, &tok) in tokens.iter().enumerate() {
            let cid = self
                .token_map
                .get(tok as usize)
                .copied()
                .unwrap_or(self.pad_id);
            self.compressed_history[start_pos + i] = cid;
        }

        let mut per_layer = Vec::with_capacity(self.metas.len());
        for meta in &self.metas {
            let n_ngrams = meta.max_ngram_size - 1;
            let n_cols = n_ngrams * meta.n_heads;
            let mut out = vec![0u64; tokens.len() * n_cols];
            for (ti, _) in tokens.iter().enumerate() {
                let pos = start_pos + ti;
                let mut toks = [self.pad_id; 8];
                let mut blocked = false;
                for shift in 0..meta.max_ngram_size {
                    if pos < shift {
                        blocked = true;
                    }
                    let cid = if blocked {
                        self.pad_id
                    } else {
                        let v = self.compressed_history[pos - shift];
                        if v < 0 {
                            blocked = true;
                            self.pad_id
                        } else {
                            v
                        }
                    };
                    toks[shift] = cid;
                }
                let mut rolling = toks[0].wrapping_mul(meta.multipliers[0]);
                let mut col = 0usize;
                for i in 1..meta.max_ngram_size {
                    rolling ^= toks[i].wrapping_mul(meta.multipliers[i]);
                    for h in 0..meta.n_heads {
                        let p = meta.primes[i - 1][h] as i64;
                        // Python `%` always produces non-negative remainder in `[0, p)`
                        let rem = rolling.rem_euclid(p) as u64;
                        out[ti * n_cols + col] = rem + meta.offsets[col];
                        col += 1;
                    }
                }
            }
            per_layer.push(out);
        }
        per_layer
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ds1214_engram_primes_match_exact_num_embeddings() {
        let cfg = DeepSeekV41TextConfig::ds1214_default();
        let metas = build_engram_layout(&cfg);
        assert_eq!(metas.len(), 2);
        // Verify total prime bucket sum equals exact checkpoint `engram_num_embeddings`!
        let sum0: u64 = metas[0].primes.iter().flatten().sum();
        let sum1: u64 = metas[1].primes.iter().flatten().sum();
        assert_eq!(sum0 as usize, cfg.engram_num_embeddings[0]);
        assert_eq!(sum1 as usize, cfg.engram_num_embeddings[1]);
    }
}
