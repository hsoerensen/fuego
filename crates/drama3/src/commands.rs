//! Command-line entries for Drama 3: text and reference codes in, audio codes out.

use fuego_drama3::{
    build_prompt, Drama3Config, Drama3Runner, Frame, Prompt, SamplerParams, Sampled, SpokenPart, CODEBOOK_SIZE, NUM_CODEBOOKS,
};
use fuego_drama3::codec::{read_wav, wav_pcm16, Clip, Codec, FRAME_SAMPLES, MAX_CLIP_BYTES, MAX_FRAMES, SAMPLE_RATE, SHA256, SOURCE_SHA256};
use fuego_drama3::files::read_model_file;
use fuego_drama3::record::{engine, sha256, Heard, Made, Take, VoiceState};
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::Tokenizer;

const MAX_NEW_FRAMES: usize = 2048;
/// Both sides add the same exact products in FP32, in a different order.
const MAX_PRODUCT_DIFFERENCE: f64 = 1e-5;
/// A block rounds to BF16 (up to 3.9e-3 per value), so the order of a sum can flip a last bit. Every
/// block may differ by the first number. One that amplifies last bits may differ by what a few last bits
/// of its input change, up to the second, which still refuses a block whose scale is wrong by 2%.
const MAX_BLOCK_DIFFERENCE: (f64, f64) = (1e-3, 1e-2);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SpokenFile {
    text: String,
    /// JSON file relative to the request file: ten lists of codes, or an earlier take from `drama3`.
    codes: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    text: String,
    #[serde(default)]
    references: Vec<SpokenFile>,
    #[serde(default)]
    earlier_takes: Vec<SpokenFile>,
    #[serde(default)]
    seed: u64,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<i32>,
    #[serde(default)]
    greedy: bool,
    max_new_frames: Option<usize>,
}

impl Request {
    fn sampler(&self) -> SamplerParams {
        let d = SamplerParams::with_seed(self.seed);
        SamplerParams {
            seed: self.seed,
            temperature: self.temperature.unwrap_or(d.temperature),
            top_p: self.top_p.unwrap_or(d.top_p),
            top_k: self.top_k.unwrap_or(d.top_k),
            greedy: self.greedy as i32,
        }
    }

    /// The prompt, and what its references and its earlier takes were read from.
    fn prompt(&self, base: &Path, cfg: &Drama3Config, tokenizer: &Tokenizer) -> Result<(Prompt, Vec<Heard>, Vec<Heard>), String> {
        let (references, clips) = read_spoken(base, &self.references)?;
        let (earlier_takes, takes) = read_spoken(base, &self.earlier_takes)?;
        let prompt = build_prompt(&self.text, &references, &earlier_takes, cfg.semantic_begin, &|s| {
            Ok(tokenizer.encode(s, true).map_err(|e| format!("tokenize: {e}"))?.get_ids().to_vec())
        })?;
        Ok((prompt, clips, takes))
    }
}

fn read_spoken(base: &Path, parts: &[SpokenFile]) -> Result<(Vec<SpokenPart>, Vec<Heard>), String> {
    let mut spoken = Vec::new();
    let mut heard = Vec::new();
    for p in parts {
        let path = base.join(&p.codes);
        let fail = |e: String| format!("{}: {e}", path.display());
        let bytes = std::fs::read(&path).map_err(|e| fail(e.to_string()))?;
        let mut value: Value = serde_json::from_slice(&bytes).map_err(|e| fail(e.to_string()))?;
        if value.is_object() {
            value = value["codes"].take();
        }
        let codes = serde_json::from_value(value).map_err(|e| fail(format!("no lists of codes: {e}")))?;
        spoken.push(SpokenPart { transcript: p.text.clone(), codes });
        heard.push(Heard { text: p.text.clone(), codes: p.codes.clone(), sha256: sha256(&bytes) });
    }
    Ok((spoken, heard))
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    std::fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))
}

/// Removes an earlier output before the work begins, so that nobody takes it for the new one. An input
/// that is a directory stands for every file in it.
fn clear_output(out: &Path, inputs: &[impl AsRef<Path>]) -> Result<(), String> {
    let Ok(real) = out.canonicalize() else { return Ok(()) };
    let folder = out.parent().map(|p| if p.as_os_str().is_empty() { Path::new(".") } else { p }).and_then(|p| p.canonicalize().ok());
    if inputs.iter().filter_map(|p| p.as_ref().canonicalize().ok()).any(|p| p == real || p.is_dir() && Some(&p) == folder.as_ref()) {
        return Err(format!("{} is an input of this command; choose another --out", out.display()));
    }
    if real.is_file() {
        std::fs::remove_file(out).map_err(|e| format!("remove {}: {e}", out.display()))?;
    }
    Ok(())
}

/// What a command reads for a list of requests: the model directory, the request file and the codes files it names.
fn inputs_of(model_dir: &str, request: &str, requests: &[Request]) -> Vec<PathBuf> {
    let codes = requests.iter().flat_map(|r| r.references.iter().chain(&r.earlier_takes)).map(|p| base_of(request).join(&p.codes));
    [model_dir, request].map(PathBuf::from).into_iter().chain(codes).collect()
}

fn load_tokenizer(model_dir: &str) -> Result<Tokenizer, String> {
    Tokenizer::from_bytes(read_model_file(model_dir, "tokenizer.json")?).map_err(|e| format!("tokenizer.json: {e}"))
}

fn base_of(path: &str) -> &Path {
    Path::new(path).parent().unwrap_or(Path::new("."))
}

/// Frames a request may generate. An explicit limit that does not fit is an error, not a cut.
fn frame_limit(requested: Option<usize>, prompt_rows: usize, max_seq: usize) -> Result<usize, String> {
    let room = max_seq.saturating_sub(prompt_rows);
    match requested {
        _ if room == 0 => Err(format!("a prompt of {prompt_rows} rows leaves no room for frames; --max-seq is {max_seq}")),
        None => Ok(room.min(MAX_NEW_FRAMES)),
        Some(n) if n == 0 || n > MAX_NEW_FRAMES => Err(format!("max_new_frames must be 1 to {MAX_NEW_FRAMES}; got {n}")),
        Some(n) if n > room => Err(format!("{prompt_rows} prompt rows and {n} new frames do not fit --max-seq {max_seq}")),
        Some(n) => Ok(n),
    }
}

/// The prompt rows a reference run used. Its system turn ends with "<|im_end|>\n", two tokens, and
/// <|im_end|> is also the end-of-speech id.
fn dumped_prompt(dir: &Path, eos: i32) -> Result<Prompt, String> {
    let rows: Vec<Frame> = read_json(&dir.join("prompt.json"))?;
    let end = rows.iter().position(|r| r[0] == eos).ok_or("prompt.json has no system turn")?;
    Ok(Prompt { reference_rows: (end + 2).min(rows.len()), rows })
}

/// Draws and appends frames until end of speech or `limit`.
fn generate(runner: &mut Drama3Runner, params: &SamplerParams, limit: usize) -> Result<(Vec<Frame>, bool), String> {
    let mut frames = Vec::with_capacity(limit);
    while frames.len() < limit {
        let frame = runner.sample(params, frames.len() as u32, None)?.frame;
        if frame[0] == runner.cfg.eos {
            return Ok((frames, true));
        }
        frames.push(frame);
        runner.advance(&[frame])?;
    }
    Ok((frames, false))
}

/// `drama3 --model-dir DIR --request request.json --out take.json`
pub fn run(model_dir: &str, request: &str, out: &str, max_seq: usize) -> Result<(), String> {
    let r: Request = read_json(Path::new(request))?;
    clear_output(Path::new(out), &inputs_of(model_dir, request, std::slice::from_ref(&r)))?;
    let params = r.sampler();
    params.validate()?;
    let (prompt, references, earlier_takes) = r.prompt(base_of(request), &Drama3Config::load(model_dir)?, &load_tokenizer(model_dir)?)?;
    let n = prompt.rows.len();
    let limit = frame_limit(r.max_new_frames, n, max_seq)?;
    let t = Instant::now();
    let mut runner = Drama3Runner::load(model_dir, max_seq)?;
    let load_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    runner.prefill(&prompt)?;
    let prefill_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let (frames, ended) = generate(&mut runner, &params, limit)?;
    let decode_s = t.elapsed().as_secs_f64();
    let finish = if ended { "stop" } else { "length" };
    let take = Take {
        text: &r.text, references: &references, earlier_takes: &earlier_takes, prompt: &prompt, params: &params, frame_limit: limit, max_seq,
        made: Made::alone_or_redone(&r.text, &earlier_takes), voice_state: VoiceState::Fresh, frames: &frames, ended,
    };
    write(Path::new(out), take.record().to_string().as_bytes())?;
    println!(
        "drama3: load {load_s:.1} s, prefill {n} rows {:.1} ms, {} frames {:.2} ms/frame, finish {finish}",
        prefill_s * 1e3, frames.len(), decode_s * 1e3 / frames.len().max(1) as f64
    );
    Ok(())
}

/// `drama3-prompt --request cases.json --out rows.json`: prompt rows of a list of requests,
/// without a GPU, for comparison with the reference's prompt builder.
pub fn run_prompt(model_dir: &str, request: &str, out: &str) -> Result<(), String> {
    let cases: Vec<Request> = read_json(Path::new(request))?;
    clear_output(Path::new(out), &inputs_of(model_dir, request, &cases))?;
    let (cfg, tokenizer) = (Drama3Config::load(model_dir)?, load_tokenizer(model_dir)?);
    let rows: Vec<_> = cases.iter().map(|c| match c.prompt(base_of(request), &cfg, &tokenizer) {
        Ok((p, _, _)) => json!({"rows": p.rows}),
        Err(e) => json!({"error": e}),
    }).collect();
    write(Path::new(out), json!(rows).to_string().as_bytes())
}

/// `drama3-parity --request DIR --out DIR`: reads prompt.json (rows) and frames.json (the
/// reference's greedy frames), writes every intermediate result of the prefill and all
/// teacher-forced logits, then checks snapshots and measures the frame time.
pub fn run_parity(model_dir: &str, input: &str, out: &str, max_seq: usize) -> Result<(), String> {
    let (input, out) = (Path::new(input), Path::new(out));
    let frames: Vec<Frame> = read_json(&input.join("frames.json"))?;
    let greedy = SamplerParams::greedy();
    let t = Instant::now();
    let mut runner = Drama3Runner::load(model_dir, max_seq)?;
    println!("load {:.1} s", t.elapsed().as_secs_f64());
    let prompt = dumped_prompt(input, runner.cfg.eos)?;

    // The packed one-row products against the plain ones, on the real weights and state.
    runner.prefill(&prompt)?;
    let check = runner.check_row_products(model_dir)?;
    write(&out.join("rows.txt"), format!("{check:#?}").as_bytes())?;
    let product = check.products.iter().map(|p| p.1).fold(0.0, f64::max);
    let block = check.blocks.iter().map(|p| p.1).fold(0.0, f64::max);
    println!(
        "packed one-row products against plain ones: {} matrices, largest relative difference {product:.1e}; {} blocks, {block:.1e}",
        check.products.len(), check.blocks.len()
    );
    let mut bad: Vec<String> = check.products.iter().filter(|p| !(p.1 <= MAX_PRODUCT_DIFFERENCE)).map(|p| format!("{} {:.1e}", p.0, p.1)).collect();
    let (low, high) = MAX_BLOCK_DIFFERENCE;
    bad.extend(check.blocks.iter().filter(|p| !(p.1 <= p.2.clamp(low, high))).map(|p| format!("{} {:.1e}, last bits {:.1e}", p.0, p.1, p.2)));
    bad.extend(check.misplaced.iter().map(|name| format!("{name} is not added exactly")));
    if !bad.is_empty() {
        return Err(format!("the packed one-row products are wrong: {}", bad.join("; ")));
    }

    runner.trace = Some(Default::default());
    runner.prefill(&prompt)?;
    for (name, bytes) in runner.trace.take().unwrap() {
        write(&out.join(format!("prefill.{name}.bin")), &bytes)?;
    }
    runner.trace = Some(Default::default());
    let mut forced: Vec<Sampled> = Vec::new();
    for (i, f) in frames.iter().enumerate() {
        forced.push(runner.sample(&greedy, i as u32, Some(f))?);
        runner.advance(&[*f])?;
    }
    for (name, bytes) in runner.trace.take().unwrap() {
        write(&out.join(format!("forced.{name}.bin")), &bytes)?;
    }
    let forced: Vec<_> = forced.iter().map(|s| json!({"frame": s.frame, "top2": s.top2})).collect();
    write(&out.join("forced.json"), json!(forced).to_string().as_bytes())?;
    // Free running: every frame follows the engine's own codes.
    runner.prefill(&prompt)?;
    let (free, _) = generate(&mut runner, &greedy, frames.len())?;
    write(&out.join("free.json"), json!(free).to_string().as_bytes())?;

    // Tracing runs every kernel directly; without it the one-row passes replay captured graphs.
    let mut runs = Vec::new();
    for trace in [None, Some(Default::default())] {
        runner.prefill(&prompt)?;
        runner.trace = trace;
        let mut drawn = Vec::new();
        for i in 0..frames.len().min(16) {
            drawn.push(runner.sample(&greedy, i as u32, None)?);
            runner.advance(&[drawn[i].frame])?;
        }
        runner.trace = None;
        runs.push(drawn);
    }
    if runs[0] != runs[1] {
        return Err("captured graphs gave other codes or logits than direct launches".into());
    }
    println!("captured graphs equal direct launches: {} frames with their top logits", runs[0].len());

    // Sampled, because greedy output could hide a state that is slightly off.
    let limit = frames.len();
    let same = |a: &[Frame], b: &[Frame]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let mut saved = None;
    for seed in 1..=3 {
        let params = SamplerParams::with_seed(seed);
        runner.prefill(&prompt)?;
        let (fresh, _) = generate(&mut runner, &params, limit)?;
        if saved.is_none() {
            let voice = runner.voice(&prompt)?;
            runner.resume(&voice, &prompt)?;
            saved = Some((voice, runner.snapshot()));
        }
        let (voice, after_prompt) = saved.as_ref().unwrap();
        runner.resume(voice, &prompt)?;
        let (a, _) = generate(&mut runner, &params, limit)?;
        runner.restore(after_prompt)?;
        let half = limit / 2;
        let (mut b, _) = generate(&mut runner, &params, half)?;
        let in_speech = runner.snapshot();
        runner.reset();
        runner.restore(&in_speech)?;
        for i in half..limit {
            let f = runner.sample(&params, i as u32, None)?.frame;
            if f[0] == runner.cfg.eos { break; }
            b.push(f);
            runner.advance(&[f])?;
        }
        println!(
            "seed {seed}: {} fresh frames; equal after restoring at row {} ({} MB): {}, at row {} and again in mid-speech: {}",
            fresh.len(), prompt.reference_rows, voice.device_bytes() >> 20, same(&fresh, &a), prompt.rows.len(), same(&fresh, &b)
        );
        if a != fresh || b != fresh {
            return Err("a restored state did not continue like a fresh run".into());
        }
    }
    drop(saved);
    Ok(())
}

/// `drama3-bench --request DIR --out FILE`: prefill and frame times on prompt.json. Hold the GPU alone.
pub fn run_bench(model_dir: &str, input: &str, out: &str, max_seq: usize) -> Result<(), String> {
    clear_output(Path::new(out), &[PathBuf::from(model_dir), Path::new(input).join("prompt.json")])?;
    const FRAMES: usize = 128;
    let t = Instant::now();
    let mut runner = Drama3Runner::load(model_dir, max_seq)?;
    let load_s = t.elapsed().as_secs_f64();
    let prompt = dumped_prompt(Path::new(input), runner.cfg.eos)?;
    let params = SamplerParams::with_seed(1);
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let median = |mut v: Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
    let (mut prefills, mut samples, mut advances) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..5 {
        let t = Instant::now();
        runner.prefill(&prompt)?;
        prefills.push(ms(t));
    }
    for i in 0..FRAMES {
        let t = Instant::now();
        let f = runner.sample(&params, i as u32, None)?.frame;
        samples.push(ms(t));
        let t = Instant::now();
        runner.advance(&[f])?;
        advances.push(ms(t));
    }
    let frame = samples.iter().zip(&advances).map(|(a, b)| a + b).collect();
    let result = json!({
        "load_s": load_s, "prompt_rows": prompt.rows.len(), "prefill_ms": median(prefills),
        "frame_ms": median(frame), "tower_and_sampling_ms": median(samples), "backbone_ms": median(advances),
    });
    println!("{result}");
    write(Path::new(out), result.to_string().as_bytes())
}

#[derive(Deserialize)]
struct CodesFile {
    /// Ten lists of codes, as written by `drama3`.
    codes: Vec<Vec<u16>>,
}

fn read_codes(path: &Path) -> Result<Vec<[u16; NUM_CODEBOOKS]>, String> {
    codec_frames(&read_json::<CodesFile>(path)?.codes).map_err(|e| format!("{}: {e}", path.display()))
}

fn codec_frames(books: &[Vec<u16>]) -> Result<Vec<[u16; NUM_CODEBOOKS]>, String> {
    if books.len() != NUM_CODEBOOKS || books.iter().any(|b| b.len() != books[0].len()) {
        return Err(format!("expected {NUM_CODEBOOKS} lists of codes of equal length"));
    }
    if books[0].is_empty() {
        return Err("no frames".into());
    }
    if let Some(code) = books.iter().flatten().find(|&&c| c as usize >= CODEBOOK_SIZE) {
        return Err(format!("code {code} is not one the model can draw; codes are below {CODEBOOK_SIZE}"));
    }
    Ok((0..books[0].len()).map(|t| std::array::from_fn(|c| books[c][t])).collect())
}

/// `drama3-wav --model-dir CODEC_DIR --request codes.json --out x.wav`: sound of the codes that
/// `drama3` wrote. x.wav.json records what the sound was made from. CODEC_DIR is written by
/// crates/drama3/scripts/drama3_codec_to_safetensors.py.
pub fn run_wav(codec_dir: &str, request: &str, out: &str) -> Result<(), String> {
    let record = format!("{out}.json");
    for path in [out, &record] {
        clear_output(Path::new(path), &[request, codec_dir])?;
    }
    let bytes = std::fs::read(request).map_err(|e| format!("read {request}: {e}"))?;
    let codes: CodesFile = serde_json::from_slice(&bytes).map_err(|e| format!("{request}: {e}"))?;
    let frames = codec_frames(&codes.codes).map_err(|e| format!("{request}: {e}"))?;
    let t = Instant::now();
    let mut codec = Codec::load(codec_dir)?;
    let load_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let samples = codec.decode(&frames)?;
    let decode_ms = t.elapsed().as_secs_f64() * 1e3;
    let wav = wav_pcm16(&samples, SAMPLE_RATE);
    write(Path::new(out), &wav)?;
    write(Path::new(&record), json!({
        "format": "fuego-drama3-wav", "format_version": 1, "engine": engine(),
        "codes": Path::new(request).file_name().map(|n| n.to_string_lossy()), "codes_sha256": sha256(&bytes), "codec_sha256": SHA256, "codec_source_sha256": SOURCE_SHA256,
        "sample_rate": SAMPLE_RATE, "samples": samples.len(), "wav_sha256": sha256(&wav),
    }).to_string().as_bytes())?;
    println!(
        "drama3-wav: load {load_s:.1} s, {} frames, {:.2} s of sound decoded in {decode_ms:.1} ms",
        frames.len(), samples.len() as f64 / SAMPLE_RATE as f64
    );
    Ok(())
}

type Codes = Vec<[u16; NUM_CODEBOOKS]>;

/// Name and codes of every NAME.json in a directory, shortest first.
fn read_cases(input: &str) -> Result<Vec<(String, Codes)>, String> {
    let mut cases = Vec::new();
    for entry in std::fs::read_dir(input).map_err(|e| format!("read {input}: {e}"))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.extension().is_some_and(|e| e == "json") {
            cases.push((path.file_stem().unwrap().to_string_lossy().into_owned(), read_codes(&path)?));
        }
    }
    cases.sort_by_key(|(_, f)| f.len());
    Ok(cases)
}

/// `frames` cut into pieces of these sizes, over and over.
fn pieces<'a>(frames: &'a [[u16; NUM_CODEBOOKS]], sizes: &'a [usize]) -> impl Iterator<Item = &'a [[u16; NUM_CODEBOOKS]]> {
    let (mut rest, mut sizes) = (frames, sizes.iter().cycle());
    std::iter::from_fn(move || {
        let (piece, after) = rest.split_at((*sizes.next()?).min(rest.len()));
        rest = after;
        (!piece.is_empty()).then_some(piece)
    })
}

fn joined(codec: &mut Codec, frames: &[[u16; NUM_CODEBOOKS]], sizes: &[usize]) -> Result<Vec<f32>, String> {
    let (mut stream, mut samples) = (codec.stream(), Vec::new());
    for piece in pieces(frames, sizes) {
        samples.extend(codec.decode_next(&mut stream, piece)?);
    }
    Ok(samples)
}

/// `drama3-stream-check[-f32] --model-dir CODEC_DIR --request DIR --out DIR`: decodes every NAME.json with
/// codes in DIR as a whole and in pieces. Writes the samples (NAME.whole.bin and NAME.PIECES.bin,
/// float32) and per block the relative RMS of the joined pieces against the whole (blocks.json). Then
/// checks that streams do not touch each other, and measures. Hold the GPU alone for the times.
pub fn run_stream_check(codec_dir: &str, input: &str, out: &str, float32: bool) -> Result<(), String> {
    clear_output(&Path::new(out).join("blocks.json"), &[Path::new(input).join("blocks.json")])?;
    const PIECES: [(&str, &[usize]); 5] = [("1", &[1]), ("4", &[4]), ("5", &[5]), ("17", &[17]), ("mixed", &[3, 1, 130, 17, 2, 64, 5])];
    let cases = read_cases(input)?;
    let raw = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let mut codec = if float32 { Codec::load_float32(codec_dir)? } else { Codec::load(codec_dir)? };
    let mut blocks = serde_json::Map::new();
    for (name, frames) in &cases {
        codec.trace = Some(Default::default());
        let samples = codec.decode(frames)?;
        let whole = codec.trace.take().unwrap();
        write(&Path::new(out).join(format!("{name}.whole.bin")), &raw(&samples))?;
        for (label, sizes) in PIECES {
            codec.trace = Some(Default::default());
            let samples = joined(&mut codec, frames, sizes)?;
            let trace = codec.trace.take().unwrap();
            write(&Path::new(out).join(format!("{name}.{label}.bin")), &raw(&samples))?;
            let mut errors = serde_json::Map::new();
            for (block, w) in &whole {
                let v = trace.get(block).filter(|v| v.len() == w.len()).ok_or(format!("{name} in pieces of {label}: {block} has another size"))?;
                let square = |x: f32| x as f64 * x as f64;
                let (error, size) = v.iter().zip(w).fold((0.0, 0.0), |(e, s), (&v, &w)| (e + square(v - w), s + square(w)));
                errors.insert(block.clone(), json!((error / size).sqrt()));
            }
            blocks.insert(format!("{name}.{label}"), errors.into());
        }
    }
    write(&Path::new(out).join("blocks.json"), json!(blocks).to_string().as_bytes())?;

    let [.., (_, second), (_, first)] = &cases[..] else { return Err("at least two cases are needed".into()) };
    let (mixed, fives): (&[usize], &[usize]) = (PIECES[4].1, PIECES[2].1);
    let alone = [joined(&mut codec, first, mixed)?, joined(&mut codec, second, fives)?];
    let mut failed = Vec::new();
    let mut verdict = |what: &str, good: bool| {
        println!("{what}: {}", if good { "PASS" } else { "FAIL" });
        if !good {
            failed.push(what.to_string());
        }
    };
    let (mut a, mut b) = (pieces(first, mixed), pieces(second, fives));
    let (mut streams, mut samples) = ([codec.stream(), codec.stream()], [Vec::new(), Vec::new()]);
    loop {
        let next = [a.next(), b.next()];
        for (i, piece) in next.iter().enumerate() {
            if let Some(piece) = piece {
                samples[i].extend(codec.decode_next(&mut streams[i], piece)?);
            }
        }
        if next == [None, None] {
            break;
        }
        // Whole lines use the same buffers.
        codec.decode(&second[..3])?;
    }
    verdict("two streams in turn give the bytes of each alone", (0..2).all(|i| raw(&samples[i]) == raw(&alone[i])));
    let bytes = streams[0].bytes();
    drop(streams);
    let mut cut = codec.stream();
    codec.decode_next(&mut cut, &first[..first.len().min(150)])?;
    drop(cut);
    verdict("a stream after a dropped one gives the bytes of the stream alone", raw(&joined(&mut codec, second, fives)?) == raw(&alone[1]));
    let mut full = codec.stream();
    let last = vec![first[0]; MAX_FRAMES];
    codec.decode_next(&mut full, &last)?;
    verdict("a stream ends at the last position", codec.decode_next(&mut full, &last[..1]).is_err() && full.frames() == MAX_FRAMES);
    drop(full);

    println!("state of a stream: {bytes} bytes");
    let median = |v: &mut Vec<f64>| { v.sort_by(f64::total_cmp); (v[v.len() / 2], v[v.len() * 95 / 100], v[v.len() - 1]) };
    for size in [1, 4, 5, 17] {
        let (mut starts, mut ms) = (Vec::new(), Vec::new());
        for _ in 0..3 {
            let mut stream = codec.stream();
            for piece in first.chunks_exact(size) {
                let t = Instant::now();
                codec.decode_next(&mut stream, piece)?;
                if stream.frames() == size { starts.push(t.elapsed().as_secs_f64() * 1e3) } else { ms.push(t.elapsed().as_secs_f64() * 1e3) }
            }
        }
        let seconds = (size * FRAME_SAMPLES) as f64 / SAMPLE_RATE as f64;
        let ((mid, high, max), calls) = (median(&mut ms), ms.len());
        println!(
            "{size} frames a call: median {mid:.2} ms, 95% within {high:.2}, longest {max:.2} ({calls} calls), {:.2} ms per second of speech; first call with its memory {:.2} ms",
            mid / seconds, median(&mut starts).0
        );
    }
    if failed.is_empty() { Ok(()) } else { Err(failed.join("; ")) }
}

/// `drama3-codec-check[-f32] --model-dir CODEC_DIR --request DIR --out DIR`: for every NAME.json with
/// codes in DIR writes NAME.BLOCK.bin (float32) after each block, checks that the samples do not
/// depend on earlier calls, and measures decoding. Hold the GPU alone for the times.
pub fn run_codec_check(codec_dir: &str, input: &str, out: &str, float32: bool) -> Result<(), String> {
    let cases = read_cases(input)?;
    let raw = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let t = Instant::now();
    let mut codec = if float32 { Codec::load_float32(codec_dir)? } else { Codec::load(codec_dir)? };
    println!("load {:.2} s", t.elapsed().as_secs_f64());
    let mut first = Vec::new();
    for (name, frames) in &cases {
        codec.trace = Some(Default::default());
        let samples = codec.decode(frames)?;
        for (block, values) in codec.trace.take().unwrap() {
            write(&Path::new(out).join(format!("{name}.{block}.bin")), &raw(&values))?;
        }
        write(&Path::new(out).join(format!("{name}.audio.bin")), &raw(&samples))?;
        first.push(samples);
    }
    // Longest first now, so every call follows a different one than before.
    for ((name, frames), samples) in cases.iter().zip(&first).rev() {
        let mut ms = Vec::new();
        for _ in 0..5 {
            let t = Instant::now();
            let again = codec.decode(frames)?;
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            if raw(&again) != raw(samples) {
                return Err(format!("{name}: the samples depend on earlier calls"));
            }
        }
        ms.sort_by(f64::total_cmp);
        let seconds = samples.len() as f64 / SAMPLE_RATE as f64;
        println!(
            "{name}: {} frames, repeats identical, median {:.2} ms ({:.2} to {:.2}), {:.2} ms per second of speech",
            frames.len(), ms[2], ms[0], ms[4], ms[2] / seconds
        );
    }
    Ok(())
}

/// Ten lists of codes, one entry per frame: the form `drama3` reads references in.
fn code_lists(frames: &[[u16; NUM_CODEBOOKS]]) -> Vec<Vec<u16>> {
    (0..NUM_CODEBOOKS).map(|c| frames.iter().map(|f| f[c]).collect()).collect()
}

fn read_clip(path: &Path) -> Result<Clip, String> {
    let fail = |e: String| format!("{}: {e}", path.display());
    let size = std::fs::metadata(path).map_err(|e| fail(e.to_string()))?.len();
    if size > MAX_CLIP_BYTES as u64 {
        return Err(fail(format!("{size} bytes; at most {MAX_CLIP_BYTES} are accepted")));
    }
    read_wav(&std::fs::read(path).map_err(|e| fail(e.to_string()))?).map_err(fail)
}

/// `drama3-encode --model-dir CODEC_DIR --request clip.wav --out codes.json`: codes of a voice clip,
/// for the `references` of a `drama3` request.
pub fn run_encode(codec_dir: &str, request: &str, out: &str) -> Result<(), String> {
    clear_output(Path::new(out), &[request, codec_dir])?;
    let samples = read_clip(Path::new(request))?.to_mono_44k();
    let mut codec = Codec::load(codec_dir)?;
    let t = Instant::now();
    let frames = codec.encode(&samples)?;
    write(Path::new(out), json!(code_lists(&frames)).to_string().as_bytes())?;
    println!(
        "drama3-encode: {:.2} s of sound, {} frames, loaded and encoded in {:.1} ms",
        samples.len() as f64 / SAMPLE_RATE as f64, frames.len(), t.elapsed().as_secs_f64() * 1e3
    );
    Ok(())
}

/// `drama3-encode-check --model-dir CODEC_DIR --request DIR --out DIR`: for every NAME.wav in DIR
/// writes the 44.1 kHz samples (NAME.samples.bin, float32) and NAME.json, checks that the codes do not
/// depend on earlier calls, and measures `Codec::encode` alone, from samples in memory to codes: reading
/// and resampling the file are not in the times. If the output directory has a directory `blocks`,
/// NAME.BLOCK.bin (float32) goes there after each block. Hold the GPU alone for the times.
pub fn run_encode_check(codec_dir: &str, input: &str, out: &str) -> Result<(), String> {
    let mut cases = Vec::new();
    for entry in std::fs::read_dir(input).map_err(|e| format!("read {input}: {e}"))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.extension().is_some_and(|e| e == "wav") {
            cases.push((path.file_stem().unwrap().to_string_lossy().into_owned(), read_clip(&path)?.to_mono_44k()));
        }
    }
    cases.sort_by_key(|(_, s)| s.len());
    let raw = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let blocks = Path::new(out).join("blocks");
    let mut codec = Codec::load(codec_dir)?;
    let mut first = Vec::new();
    for (name, samples) in &cases {
        codec.trace = blocks.is_dir().then(Default::default);
        let frames = codec.encode(samples)?;
        for (block, values) in codec.trace.take().unwrap_or_default() {
            write(&blocks.join(format!("{name}.{block}.bin")), &raw(&values))?;
        }
        write(&Path::new(out).join(format!("{name}.samples.bin")), &raw(samples))?;
        write(&Path::new(out).join(format!("{name}.json")), json!(code_lists(&frames)).to_string().as_bytes())?;
        first.push(frames);
    }
    // Longest first now, so every call follows a different one than before.
    for ((name, samples), frames) in cases.iter().zip(&first).rev() {
        let mut ms = Vec::new();
        for _ in 0..3 {
            let t = Instant::now();
            let again = codec.encode(samples)?;
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            if again != *frames {
                return Err(format!("{name}: the codes depend on earlier calls"));
            }
        }
        ms.sort_by(f64::total_cmp);
        println!(
            "{name}: {:.2} s, {} frames, repeats identical, median {:.2} ms ({:.2} to {:.2})",
            samples.len() as f64 / SAMPLE_RATE as f64, frames.len(), ms[1], ms[0], ms[2]
        );
    }
    Ok(())
}

#[cfg(test)]
mod codec_tests {
    use super::{code_lists, codec_frames};

    #[test]
    fn code_lists_become_frames() {
        let books: Vec<Vec<u16>> = (0..10).map(|c| vec![c, 100 + c]).collect();
        let frames = codec_frames(&books).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[1], [100, 101, 102, 103, 104, 105, 106, 107, 108, 109]);
        assert_eq!(code_lists(&frames), books);
    }

    #[test]
    fn uneven_missing_or_empty_lists_are_rejected() {
        assert!(codec_frames(&vec![vec![1]; 9]).is_err());
        let mut books = vec![vec![1, 2]; 10];
        books[4].pop();
        assert!(codec_frames(&books).is_err());
        assert!(codec_frames(&vec![vec![]; 10]).is_err());
    }

    #[test]
    fn only_codes_the_model_can_draw_are_taken() {
        let mut books = vec![vec![4095]; 10];
        assert_eq!(codec_frames(&books).unwrap(), [[4095; 10]]);
        books[9][0] = 4096;
        assert!(codec_frames(&books).unwrap_err().contains("code 4096"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A new directory, removed at the end.
    struct Dir(std::path::PathBuf);

    impl Dir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("fuego-drama3-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Dir(dir)
        }

        fn file(&self, name: &str, text: &str) -> String {
            std::fs::write(self.0.join(name), text).unwrap();
            self.0.join(name).to_str().unwrap().into()
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_failing_run_leaves_no_earlier_output() {
        let dir = Dir::new("stale");
        let none = dir.0.join("no-model").to_str().unwrap().to_string();
        let request = dir.file("request.json", r#"{"text":"Hi."}"#);
        let cases = dir.file("cases.json", r#"[{"text":"Hi."}]"#);
        let codes = dir.file("codes.json", &json!({"codes": vec![vec![1]; 10]}).to_string());
        let clip = dir.file("clip.wav", "");
        type Command = fn(&str, &str, &str) -> Result<(), String>;
        let commands: [(&str, Command, &str); 5] = [
            ("drama3", |m, r, o| run(m, r, o, 16384), &request), ("drama3-prompt", run_prompt, &cases),
            ("drama3-bench", |m, r, o| run_bench(m, r, o, 16384), &request),
            ("drama3-wav", run_wav, &codes), ("drama3-encode", run_encode, &clip),
        ];
        for (name, command, input) in commands {
            let (out, record) = (dir.file("out", "an earlier take"), dir.file("out.json", "its record"));
            assert!(command(&none, input, &out).is_err(), "{name}");
            assert!(!Path::new(&out).exists(), "{name} left the earlier output behind");
            assert_eq!(Path::new(&record).exists(), name != "drama3-wav", "{name}: only drama3-wav owns OUT.json");
        }
    }

    #[test]
    fn files_that_a_request_names_are_not_deleted() {
        let dir = Dir::new("named");
        let part = r#"{"text":"Hi.","earlier_takes":[{"text":"Hi.","codes":"take.json"}]"#;
        let (plain, misspelled) = (dir.file("plain.json", r#"{"text":"Hi."}"#), dir.file("misspelled.json", &format!(r#"{part},"sed":1}}"#)));
        let cases = dir.file("cases.json", &format!("[{part}}}]"));
        std::fs::create_dir(dir.0.join("model")).unwrap();
        let (here, model) = (dir.0.to_str().unwrap(), dir.0.join("model"));
        type Command<'a> = Box<dyn Fn(&str) -> Result<(), String> + 'a>;
        let commands: Vec<(&str, &str, Command)> = vec![
            ("drama3, a misspelled field", "take.json", Box::new(|out| run("none", &misspelled, out, 16384))),
            ("drama3, the model", "model/config.json", Box::new(|out| run(model.to_str().unwrap(), &plain, out, 16384))),
            ("drama3-prompt", "take.json", Box::new(|out| run_prompt("none", &cases, out))),
            ("drama3-bench", "prompt.json", Box::new(|out| run_bench("none", here, out, 16384))),
        ];
        let mut deleted = Vec::new();
        for (name, input, command) in &commands {
            let out = dir.file(input, "[]");
            assert!(command(&out).is_err(), "{name}");
            if !Path::new(&out).exists() {
                deleted.push(name);
            }
        }
        assert!(deleted.is_empty(), "{deleted:?}");
    }

    #[test]
    fn an_input_is_never_replaced_by_the_output() {
        let dir = Dir::new("inputs");
        let take = dir.file("take.json", &json!({"codes": vec![vec![1]; 10]}).to_string());
        let request = dir.file("request.json", r#"{"text":"Hi.","earlier_takes":[{"text":"Hi.","codes":"take.json"}]}"#);
        let results = [
            run("none", &request, &take, 16384), run("none", &request, &request, 16384), run_wav("none", &take, &take),
            run_wav("none", &take, take.strip_suffix(".json").unwrap()), // its record would be take.json
        ];
        for result in results {
            assert!(result.unwrap_err().contains("is an input"));
        }
        assert!(Path::new(&take).exists() && Path::new(&request).exists());
    }

    #[test]
    fn a_take_can_be_heard_again() {
        let dir = Dir::new("again");
        let lists = json!(vec![vec![1, 2]; 10]);
        let take = json!({"format": "fuego-drama3-take", "codes": lists.clone()}).to_string();
        dir.file("clip.json", &lists.to_string());
        dir.file("line01.json", &take);
        dir.file("other.json", r#"{"frames":[]}"#);
        let part = |codes: &str| SpokenFile { text: "Hi.".into(), codes: codes.into() };
        let (spoken, heard) = read_spoken(&dir.0, &[part("clip.json"), part("line01.json")]).unwrap();
        assert_eq!(spoken[0], spoken[1]);
        assert_eq!(spoken[1].codes, vec![vec![1, 2]; 10]);
        assert_eq!((heard[1].codes.as_str(), &heard[1].sha256), ("line01.json", &sha256(take.as_bytes())));
        assert!(read_spoken(&dir.0, &[part("other.json")]).is_err());
    }

    #[test]
    fn frame_limits_are_refused_instead_of_cut() {
        assert_eq!(frame_limit(None, 100, 16384), Ok(MAX_NEW_FRAMES));
        assert_eq!(frame_limit(None, 100, 150), Ok(50));
        assert_eq!(frame_limit(Some(50), 100, 150), Ok(50));
        assert_eq!(frame_limit(Some(MAX_NEW_FRAMES), 100, 16384), Ok(MAX_NEW_FRAMES));
        for (n, prompt, max_seq) in [(Some(0), 100, 16384), (Some(MAX_NEW_FRAMES + 1), 100, 16384), (Some(51), 100, 150), (None, 150, 150), (Some(1), 200, 150)] {
            assert!(frame_limit(n, prompt, max_seq).is_err(), "{n:?} {prompt} {max_seq}");
        }
    }
}
