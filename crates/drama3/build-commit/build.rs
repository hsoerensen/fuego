use std::process::Command;

const SOURCES: [&str; 3] = ["../..", "../../../Cargo.toml", "../../../Cargo.lock"];

fn main() {
    for path in SOURCES {
        println!("cargo:rerun-if-changed={path}");
    }
    // Every commit and checkout adds a line here.
    if let Some(log) = git(&["rev-parse", "--git-path", "logs/HEAD"]) {
        println!("cargo:rerun-if-changed={log}");
    }
    let commit = match (git(&["rev-parse", "HEAD"]), git(&[&["status", "--porcelain", "--"][..], &SOURCES].concat())) {
        (Some(commit), Some(changes)) if changes.is_empty() => commit,
        (Some(commit), _) => commit + "-dirty",
        (None, _) => "unknown".into(),
    };
    println!("cargo:rustc-env=FUEGO_BUILD_COMMIT={commit}");
}

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok().filter(|o| o.status.success())?;
    Some(String::from_utf8(out.stdout).ok()?.trim().to_string())
}
