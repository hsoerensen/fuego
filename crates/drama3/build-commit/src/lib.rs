//! The commit a program was built from, for the files it writes. A crate of its own, because a build
//! script that watches all sources would otherwise compile the CUDA kernels again after every edit.

/// The Git commit, with "-dirty" when the crates or the workspace files differed from it, or "unknown"
/// when Git could not tell.
pub const COMMIT: &str = env!("FUEGO_BUILD_COMMIT");
