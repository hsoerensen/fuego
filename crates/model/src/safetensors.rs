use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Deserialize, Debug)]
struct IndexFile {
    weight_map: HashMap<String, String>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

pub struct SafetensorsStore {
    dir: PathBuf,
    entries: HashMap<String, (String, u64, TensorMeta)>,
}

impl SafetensorsStore {
    pub fn open<P: AsRef<Path>>(dir: P) -> Result<Self, String> {
        let dir = dir.as_ref().to_path_buf();
        let idx_path = dir.join("model.safetensors.index.json");
        let files: Vec<String> = if idx_path.exists() {
            let txt = std::fs::read_to_string(&idx_path).map_err(|e| e.to_string())?;
            let idx: IndexFile = serde_json::from_str(&txt).map_err(|e| e.to_string())?;
            let mut uniq: Vec<String> = idx.weight_map.into_values().collect();
            uniq.sort();
            uniq.dedup();
            uniq
        } else {
            vec!["model.safetensors".to_string()]
        };

        let mut entries = HashMap::new();
        for fname in files {
            let fpath = dir.join(&fname);
            if !fpath.exists() {
                // Allow partial shard directories (e.g. saguaro-worker Saguaro drafter holding only embed/lm_head shards)
                continue;
            }
            let mut f = File::open(&fpath).map_err(|e| format!("open {:?}: {}", fpath, e))?;
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
            let hlen = u64::from_le_bytes(len_buf);
            let mut hbuf = vec![0u8; hlen as usize];
            f.read_exact(&mut hbuf).map_err(|e| e.to_string())?;
            let raw: HashMap<String, serde_json::Value> =
                serde_json::from_slice(&hbuf).map_err(|e| e.to_string())?;
            let base = 8 + hlen;
            for (k, v) in raw {
                if k == "__metadata__" {
                    continue;
                }
                let meta: TensorMeta = serde_json::from_value(v).map_err(|e| e.to_string())?;
                entries.insert(k, (fname.clone(), base, meta));
            }
        }
        Ok(Self { dir, entries })
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn meta(&self, name: &str) -> Result<&TensorMeta, String> {
        self.entries
            .get(name)
            .map(|(_, _, m)| m)
            .ok_or_else(|| format!("missing tensor: {}", name))
    }

    pub fn read_bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let (fname, base, meta) = self
            .entries
            .get(name)
            .ok_or_else(|| format!("missing tensor: {}", name))?;
        let nbytes = meta.data_offsets[1] - meta.data_offsets[0];
        let mut f = File::open(self.dir.join(fname)).map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(base + meta.data_offsets[0] as u64))
            .map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; nbytes];
        f.read_exact(&mut buf).map_err(|e| e.to_string())?;
        Ok(buf)
    }

    pub fn read_f32_scalar(&self, name: &str) -> Result<f32, String> {
        let b = self.read_bytes(name)?;
        if b.len() != 4 {
            return Err(format!("expected 4-byte f32 for {}, got {}", name, b.len()));
        }
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Return `(full_file_path, byte_offset_in_file, TensorMeta)` for zero-RAM `pread()` access (e.g. Engram tables).
    pub fn locate(&self, name: &str) -> Result<(PathBuf, u64, TensorMeta), String> {
        let (fname, base, meta) = self
            .entries
            .get(name)
            .ok_or_else(|| format!("missing tensor: {}", name))?;
        Ok((self.dir.join(fname), base + meta.data_offsets[0] as u64, meta.clone()))
    }
}
