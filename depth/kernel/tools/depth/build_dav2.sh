#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
flags=(-O3 -ffp-contract=off -std=gnu11 -fPIC -shared -D_GNU_SOURCE -DKESTREL_DAV2)
link=(-lm -lpthread)
case "$(uname -m)" in
  riscv64) flags+=(-march=rv64gcv -mabi=lp64d -fopenmp) ;;
esac
case "$(uname -s)" in
  Linux) link+=(-Wl,-z,defs) ;;
  Darwin) flags+=(-DACCELERATE_NEW_LAPACK); link+=(-framework Accelerate) ;;
esac
mkdir -p build-depth
tmp=build-depth/libkestrel_dav2.$$.so
trap 'rm -f "$tmp"' EXIT
"${CC:-cc}" "${flags[@]}" -Iinclude -Iinclude/model -Iinclude/common -Iinclude/core -Iinclude/media -Iinclude/serve -Isrc \
    src/model/vllm_yolo.c -o "$tmp" "${link[@]}"
mv "$tmp" build-depth/libkestrel_dav2.so
