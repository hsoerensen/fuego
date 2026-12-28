fn main() {
    // Without CUDA, src/no_cuda.rs stands in for the kernels, so that the tests can start.
    println!("cargo:rustc-check-cfg=cfg(no_cuda)");
    if std::env::var("FUEGO_SKIP_CUDA").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=no_cuda");
    }
    let srcs = ["csrc/drama3_kernels.cu", "csrc/drama3_codec.cu", "csrc/drama3_encoder.cu", "csrc/drama3_join.cu", "csrc/drama3_once.cu"];
    println!("cargo:rerun-if-changed=csrc/spark.h");
    fuego_cuda_build::build("fuego_drama3_cu", &srcs);
}
