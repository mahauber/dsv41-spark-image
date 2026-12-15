#!/usr/bin/env bash
# Usage: hack/build-wheel.sh vllm|exllamav3
set -euo pipefail
cd "$(dirname "$0")/.."

toolchain=vllm/vllm-openai@sha256:c1c9f6fd5c109ba7f0546a59f5b2f15fb87f64c77782e90a27b648b42a8e67c3
case "${1:?vllm or exllamav3}" in
  vllm)
    url=https://github.com/vllm-project/vllm
    commit=6e517b15c1833cf72a7f557ee32524d98682e617
    target=/src/vllm
    script=build_vllm_in_container.sh
    ;;
  exllamav3)
    url=https://github.com/turboderp-org/exllamav3
    commit=da68d57de61781e5b74ad68698ac4caf36408d7a
    target=/src/x3
    script=build_exllamav3_in_container.sh
    ;;
  *) echo "unknown wheel: $1" >&2; exit 1 ;;
esac

mkdir -p "src/$1" wheels logs
git -C "src/$1" init -q
git -C "src/$1" fetch -q --depth 1 "$url" "$commit"
git -C "src/$1" checkout -q --force FETCH_HEAD
[ "$(git -C "src/$1" rev-parse HEAD)" = "$commit" ]

docker run --rm \
  -e MAX_JOBS="${MAX_JOBS:-4}" -e NVCC_THREADS=1 \
  -e VLLM_VERSION=0.31.1.dev0+g6e517b15.dsv41gb10 \
  -v "$PWD/src/$1:$target" -v "$PWD/wheels:/out" -v "$PWD/logs:/logs" \
  -v "$PWD/third_party/dgx-spark-deepseek-v41/scripts/build:/build:ro" \
  --entrypoint bash "$toolchain" "/build/$script"
