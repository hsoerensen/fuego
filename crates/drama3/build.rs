fn main() {
    let srcs = ["csrc/drama3_kernels.cu"];
    fuego_cuda_build::build("fuego_drama3_cu", &srcs);
}
