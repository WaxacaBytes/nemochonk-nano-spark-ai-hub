# syntax=docker/dockerfile:1
# Mia's AI Lab's nemochonk-engine (NemoChonk Nano / Mistral 5 Nano) for the
# Spark AI Hub (DGX Spark: aarch64, GB10 sm_121).
#
# Mia publishes the engine as source with a Docker wrapper and no image:
#   https://github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark
# This repo builds exactly their docker/Dockerfile, at their commit 771f331
# (v1.03, 2026-12-23), once, in CI, so the Hub's recipe pulls it instead of
# compiling it on the user's Spark. Changes from their Dockerfile, none to
# what is built:
#   - the source is fetched from their repo at the pinned commit;
#   - TARGET=spark (sm_121a only, as their docker/start.sh picks on aarch64);
#   - both CUDA 13.3.1 base images are pinned by digest, and the Python
#     packages by version (the versions their unpinned lines resolved to on
#     2026-12-22, mistral-common 2.0.0rc1 as their --pre line picks);
#   - their LICENSE is copied into the image;
#   - one script of ours is added, /opt/nemochonk/scripts/nc_weight_edit.py:
#     it applies a published low-rank weight edit (OpenUncensored's
#     abliteration_edit.safetensors) to the stock checkpoint, as an overlay
#     folder the engine then loads. Unused unless a recipe runs it.
#
# No weights here: the Hub's recipe mounts mistralai/NemoChonk-Nano-95B-A7B-Preview.
ARG MIA_REPO=https://github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark.git
ARG MIA_COMMIT=771f3318552337db2d72003996c1f6b4ac14e70e
ARG CUDA_DEVEL=nvidia/cuda:13.3.1-devel-ubuntu24.04@sha256:4ff859525f99de5782aa73607ce24219b07dddd48d12b97c1c301d7e1cfb0a87
ARG CUDA_RUNTIME=nvidia/cuda:13.3.1-runtime-ubuntu24.04@sha256:63da350831208559df18c7b8f3e0d5d1c984eaa815cdde690aacd6606cd0cb11

FROM scratch AS mia
ARG MIA_REPO
ARG MIA_COMMIT
ADD ${MIA_REPO}#${MIA_COMMIT} /

FROM ${CUDA_DEVEL} AS build
ARG TARGET=spark
ARG MAKE_JOBS=8
RUN apt-get update \
 && apt-get install -y --no-install-recommends make g++ gcc \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY --from=mia /Makefile ./
COPY --from=mia /include ./include
COPY --from=mia /src ./src
RUN make -j"${MAKE_JOBS}" TARGET="${TARGET}" build/nemochonk_engine build/libnc_shm.so

FROM ${CUDA_RUNTIME}
ARG MIA_COMMIT
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH=/opt/venv/bin:${PATH} \
    PY_BIN=/opt/venv/bin/python \
    ROOT=/opt/nemochonk \
    DEFAULT_MODEL_DIR=/models/NemoChonk-Nano-95B-A7B-Preview \
    HOME=/home/nemochonk \
    XDG_CACHE_HOME=/home/nemochonk/.cache \
    HF_HOME=/home/nemochonk/.cache/huggingface \
    PYTHONDONTWRITEBYTECODE=1 \
    RUN_DIR=/tmp/nemochonk-run \
    NC_NO_LOCAL=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install numpy==2.5.5 pillow==13.0.0 huggingface_hub==2.8.0 opencv-python-headless==5.1.0.95 \
 && /opt/venv/bin/pip install "mistral-common[opencv]==2.0.0rc1" \
 && /opt/venv/bin/python -c "import numpy, PIL, cv2, mistral_common, huggingface_hub" \
 && chmod -R a+rX /opt/venv
WORKDIR /opt/nemochonk
COPY --from=build /src/build/nemochonk_engine /src/build/libnc_shm.so ./build/
COPY --from=mia /server ./server
COPY --from=mia /scripts/config.sh /scripts/download_model.sh /scripts/build_pca_head.py ./scripts/
COPY nc_weight_edit.py ./scripts/
COPY --from=mia /docker/entrypoint.sh /usr/local/bin/nemochonk-entrypoint
COPY --from=mia /LICENSE /CHANGELOG.md /README.md /usr/share/doc/nemochonk-engine/
EXPOSE 8888
RUN chmod -R a+rX /opt/nemochonk && mkdir -m 1777 /home/nemochonk && echo "${MIA_COMMIT}" > /opt/nemochonk/MIA_COMMIT
LABEL org.opencontainers.image.licenses=Apache-2.0
ENTRYPOINT ["/usr/local/bin/nemochonk-entrypoint"]
CMD ["serve"]
