#!/usr/bin/env bash
# Usage: hack/test-image.sh <image>
set -euo pipefail
cd "$(dirname "$0")/.."
image=${1:?image}

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
repo=https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/8108c1f477ea07125394e8be834696f6f9b13cfe
for file in config.json tokenizer.json tokenizer_config.json; do
  curl -fsSL -o "$work/$file" "$repo/$file"
done
(cd "$work" && sha256sum -c -) <<'SUMS'
8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879  config.json
c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b  tokenizer.json
6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547  tokenizer_config.json
SUMS
chmod 755 "$work"

docker run --rm -v "$PWD/tests:/tests:ro" -v "$work:/model:ro" -w /tests \
  -e DSV41_MODEL_DIR=/model -e PYTHONPATH=/tests -e PYTHONDONTWRITEBYTECODE=1 -e VLLM_TARGET_DEVICE=cpu \
  --entrypoint bash "$image" \
  -c 'python3 -m pip install -q pytest==9.0.2 && python3 -m pytest -q -p no:cacheprovider test_dsv41_backports.py'
