FROM vllm/vllm-openai@sha256:c1c9f6fd5c109ba7f0546a59f5b2f15fb87f64c77782e90a27b648b42a8e67c3

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
ENV SITE=/usr/local/lib/python3.12/dist-packages

RUN apt-get update -qq \
 && apt-get install -y -qq --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/* \
 && python3 -m pip install --no-deps marisa-trie==1.4.1

COPY wheels/ /tmp/wheels/
RUN python3 -m pip install --no-deps --force-reinstall /tmp/wheels/vllm-*.whl /tmp/wheels/exllamav3-*.whl \
 && rm -rf /tmp/wheels

COPY third_party/dgx-spark-deepseek-v41/patches/ /opt/dsv41/recipe/
RUN cd "$SITE" \
 && for p in /opt/dsv41/recipe/0*.patch; do git apply --include='vllm/*' -p1 "$p"; done \
 && cp -r /opt/dsv41/recipe/exl3_moe /tmp/exl3_moe \
 && python3 -m pip install --no-deps --no-build-isolation /tmp/exl3_moe \
 && rm -rf /tmp/exl3_moe

COPY third_party/deepseek-v41-1017-dgx-spark/docker/files/ ${SITE}/
COPY third_party/deepseek-v41-1017-dgx-spark/patches/ /opt/dsv41/overlay/
RUN cd "$SITE" \
 && git apply --include='vllm/tokenizers/*' -p1 /opt/dsv41/overlay/0030-*.patch \
 && for n in 0074b 0084 0085b 0090 0091; do git apply -p1 /opt/dsv41/overlay/$n-*.patch; done

COPY manifest/v32-sources.sha256 /opt/dsv41/
RUN cd "$SITE" && sha256sum --quiet -c /opt/dsv41/v32-sources.sha256

COPY patches/ /opt/dsv41/backports/
RUN cd "$SITE" && for p in /opt/dsv41/backports/*.patch; do git apply -p1 "$p"; done

ENV TORCH_EXTENSIONS_DIR=/opt/torch_extensions
RUN python3 -c "from vllm.models.deepseek_v41.common.engram import _load_engram_disk_ext as load; print(load().EngramDiskTable)" \
 && python3 -c "import torch, exllamav3_ext, importlib.metadata as m; assert m.version('exllamav3') == '1.6.4'; assert 'exl3_moe' in [e.name for e in m.entry_points(group='vllm.general_plugins')]"

LABEL org.opencontainers.image.title="dsv41-spark-image" \
      org.opencontainers.image.description="vLLM for DeepSeek-V4.1-Flash EXL3 on two DGX Sparks, built from source" \
      org.opencontainers.image.source="https://github.com/mahauber/dsv41-spark-image" \
      org.opencontainers.image.licenses="Apache-2.0"
