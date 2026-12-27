mod commands;

fn main() {
    // Before any CUDA context exists, as in the `fuego` binary.
    unsafe { let _ = fuego_kernels::spark_cuda_init_spin(); }
    let args: Vec<String> = std::env::args().collect();
    let Some(mode) = args.get(1).map(String::as_str) else { fail("fuego-drama3", "needs a command; see crates/drama3/README.md") };
    let mut model_dir = std::env::var("FUEGO_MODEL_DIR").unwrap_or_default();
    let (mut request, mut out, mut max_seq) = (None, None, 16384usize);
    let mut i = 2;
    while i < args.len() {
        let value = args.get(i + 1).cloned().unwrap_or_else(|| fail(mode, &format!("{} needs a value", args[i])));
        match args[i].as_str() {
            "--model-dir" => model_dir = value,
            "--request" => request = Some(value),
            "--out" => out = Some(value),
            "--max-seq" => max_seq = value.parse().unwrap_or_else(|_| fail(mode, "--max-seq needs a number")),
            other => fail(mode, &format!("unknown option {other}")),
        }
        i += 2;
    }
    let (Some(request), Some(out)) = (request, out) else { fail(mode, "needs --request and --out") };
    if model_dir.is_empty() {
        fail(mode, "needs --model-dir");
    }
    let result = match mode {
        "drama3" => commands::run(&model_dir, &request, &out, max_seq),
        "drama3-prompt" => commands::run_prompt(&model_dir, &request, &out),
        "drama3-parity" => commands::run_parity(&model_dir, &request, &out, max_seq),
        "drama3-bench" => commands::run_bench(&model_dir, &request, &out, max_seq),
        "drama3-wav" => commands::run_wav(&model_dir, &request, &out),
        "drama3-encode" => commands::run_encode(&model_dir, &request, &out),
        "drama3-encode-check" => commands::run_encode_check(&model_dir, &request, &out),
        "drama3-codec-check" | "drama3-codec-check-f32" => commands::run_codec_check(&model_dir, &request, &out, mode.ends_with("-f32")),
        "drama3-stream-check" | "drama3-stream-check-f32" => commands::run_stream_check(&model_dir, &request, &out, mode.ends_with("-f32")),
        _ => Err("unknown command; see crates/drama3/README.md".into()),
    };
    if let Err(e) = result {
        fail(mode, &e);
    }
}

fn fail(mode: &str, message: &str) -> ! {
    eprintln!("{mode}: {message}");
    std::process::exit(1);
}
