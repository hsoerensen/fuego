#!/usr/bin/env bash
# build_bf16_encoder.sh OUT_DIR: builds the library of the BF16 clip encoder, which `serve --bf16-encoder OUT_DIR` opens.
# Not part of the normal build. OUT_DIR also needs cudnn/ (the libraries of cuDNN 9.24.0) and folded/ (drama3_fold_bf16.py). Sources, by variable:
#   CUDNN_INCLUDE   headers of cuDNN 9.24.0
#   CUDNN_FRONTEND  include folder of github.com/NVIDIA/cudnn-frontend at 35fd7b0d
#   PYTORCH_ATEN    a folder with ATen/native/transformers/cuda/mem_eff_attention of PyTorch v2.14.1
#   CUTLASS         include folder of github.com/NVIDIA/cutlass at e05f953a
set -euo pipefail
: "${1:?OUT_DIR}" "${CUDNN_INCLUDE:?}" "${CUDNN_FRONTEND:?}" "${PYTORCH_ATEN:?}" "${CUTLASS:?}"
cd "$(dirname "$0")/../csrc/bf16"
# The program refuses a library made from other sources than its own: src/codec/bf16.rs hashes the same files in the same order.
BUILD=$(cat encoder.cu bf16_lib.h stub/ATen/cuda/PhiloxUtils.cuh stub/c10/util/Exception.h ../../scripts/build_bf16_encoder.sh | sha256sum | cut -d' ' -f1)
/usr/local/cuda/bin/nvcc -O3 -std=c++20 --expt-relaxed-constexpr --expt-extended-lambda -gencode arch=compute_121,code=sm_121 -Xcompiler -fPIC -shared -cudart shared -DFUEGO_BF16_BUILD="\"$BUILD\"" \
  -Istub -I. -I"$CUDNN_FRONTEND" -I"$CUDNN_INCLUDE" -I"$PYTORCH_ATEN" -I"$CUTLASS" -o "$1/libfuego_drama3_bf16.so" encoder.cu -lcublas -lcublasLt -ldl
