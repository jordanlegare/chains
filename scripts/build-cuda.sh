#!/usr/bin/env bash
# Build Chains on Linux without editing the installed CUDA or libc headers.
set -euo pipefail
cd "$(dirname "$0")/.."

root=${CHAINS_CUDA_ROOT:-/usr/local/cuda-12.9}
if [[ ! -x "$root/bin/nvcc" || ! -f "$root/include/cuda.h" ]]; then
    echo "Missing CUDA toolkit at $root. Set CHAINS_CUDA_ROOT to your CUDA 12.9 directory." >&2
    exit 1
fi
export CUDA_ROOT="$root" CUDA_HOME="$root" CUDA_PATH="$root" CUDA_TOOLKIT_ROOT_DIR="$root"
export PATH="$root/bin:$PATH"
export LD_LIBRARY_PATH="$root/lib64:$root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset CUDARC_CUDA_VERSION
nvcc --version

work=$(mktemp -d /tmp/chains-nvcc.XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
printf '#include <cmath>\n__global__ void probe() {}\n' > "$work/probe.cu"
probe() {
    nvcc -std=c++17 -c "$work/probe.cu" -o "$work/probe.o"
}

if ! probe >"$work/probe.log" 2>&1; then
    if ! grep -Eq 'exception specification is incompatible.*"(cospi|sinpi)f?"' "$work/probe.log"; then
        cat "$work/probe.log" >&2
        exit 1
    fi
    echo "CUDA/glibc math declaration conflict detected. Using temporary CUDA headers." >&2
    mkdir "$work/include"
    cp -RL "$root/include/." "$work/include/"
    header="$work/include/crt/math_functions.h"
    # Only the four affected, unqualified C++ declarations in this copy.
    sed -E -i '/^extern .* (cospi|sinpi)f?\((double|float) x\);$/s/;$/ noexcept(true);/' "$header"
    export NVCC_PREPEND_FLAGS="-I$work/include${NVCC_PREPEND_FLAGS:+ $NVCC_PREPEND_FLAGS}"
    probe
fi
cargo build --release --locked --features cuda "$@"
