#!/usr/bin/env bash
# Run from the checkout, with K1 GCC or a native compiler for the CPU reference.
set -euo pipefail
cd "$(dirname "$0")/../.."
flags=(-O3 -ffp-contract=off -std=gnu11 -fPIC -shared -D_GNU_SOURCE)
link=(-lm -lpthread)
if [[ $(uname -m) == riscv64 ]]; then
    flags+=(-march=rv64gcv -mabi=lp64d -fopenmp)
fi
if [[ $(uname -s) == Linux ]]; then
    link+=(-Wl,-z,defs)
fi
mkdir -p build-depth
"${CC:-cc}" "${flags[@]}" -Iinclude -Iinclude/model -Iinclude/common -Iinclude/core -Iinclude/media -Iinclude/serve -Isrc \
    src/model/vllm_yolo.c -o build-depth/libkestrel_depth.tmp.so "${link[@]}"
mv build-depth/libkestrel_depth.{tmp.,}so
