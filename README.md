# dsv41-spark-image

A container image that serves DeepSeek-V4.1-Flash in EXL3 format on two NVIDIA DGX Sparks
(GB10, `sm_121`, tensor parallel 2), compiled from source in GitHub Actions.

It rebuilds `ghcr.io/henryous/deepseek-v41-1017-dgx-spark:v32`, so nobody has to run a
binary image they cannot trace. The image contains no model weights.

## What goes in

| Part | Source | Pin |
|---|---|---|
| Base image and toolchain | `vllm/vllm-openai` v0.31.0, arm64 | `sha256:c1c9f6fd…` |
| vLLM, compiled for `sm_121` | [vllm-project/vllm](https://github.com/vllm-project/vllm) | `6e517b15` |
| exllamav3 1.6.4, compiled for `sm_121` | [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) | `da68d57d` |
| GB10 patch series and `vllm_exl3_moe` plugin | [sudoingX/dgx-spark-deepseek-v41](https://github.com/sudoingX/dgx-spark-deepseek-v41) | `cc59c36`, vendored |
| Tuning patches | [HeNryous/deepseek-v41-1017-dgx-spark](https://github.com/HeNryous/deepseek-v41-1017-dgx-spark) | `3820717`, vendored |

## How it is checked

`manifest/v32-sources.sha256` lists the Python, CUDA, header and JSON files of the
published v32 image. The build fails when one of them differs. Compiled libraries are not
compared, because compilers do not produce identical bytes on different machines.

On top of v32, `patches/` adds fixes from newer vLLM releases, one loader change and a faster prompt path:

| Patch | Effect |
|---|---|
| `0001` | V4.1 prompt encoder of vLLM v0.35.0: control tokens in client text stay plain text, as in DeepSeek's 1214 reference encoder; tool search, `continue_final_message` and empty content lists work |
| `0002` | The `<｜DSML｜ tool_calls>` opener is parsed as a tool call (vLLM #62517) |
| `0003` | The output lexer runs in linear time (vLLM #69500) |
| `0004` | The server hands the encoder's token IDs to the engine; without it `0001` does not protect requests |
| `0005` | Routed experts stored as two rank halves load, as in [Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) |
| `0006` | Long tool loops render in linear time and only new prompt parts are tokenized, after patch 0096 of [HeNryous/deepseek-v41-1017-dgx-spark](https://github.com/HeNryous/deepseek-v41-1017-dgx-spark). `VLLM_DSV41_SEGMENT_CACHE_MB` sets the cache size (default 64, 0 = off) |

`hack/test-image.sh` starts vLLM's render server in the image and checks that HTTP requests
produce the same token IDs as DeepSeek's reference in `tests/reference/` (MIT). Known gap: with thinking on, a reply that continues
a final assistant message is still reported as reasoning.

Each pushed image carries a build provenance attestation:

```bash
gh attestation verify oci://ghcr.io/mahauber/dsv41-spark-image@<digest> --repo mahauber/dsv41-spark-image
```

The GPU kernels are not tested in CI, the runners have no GPU. Test on real hardware
before you rely on a build.

## Building

A push to `main` compiles both wheels, builds the image and pushes it to
`ghcr.io/mahauber/dsv41-spark-image:<commit>`. When only the `Dockerfile` changed, start
the workflow by hand and pass `wheels_run_id` to reuse the wheels of an earlier run.

On any arm64 Linux machine with Docker:

```bash
hack/build-wheel.sh vllm
hack/build-wheel.sh exllamav3
docker build -t dsv41-spark-image .
```

## License

Apache-2.0. The vendored parts keep their own `LICENSE` and `NOTICE` under `third_party/`.
Not affiliated with NVIDIA, DeepSeek, the vLLM project or the authors named above.
