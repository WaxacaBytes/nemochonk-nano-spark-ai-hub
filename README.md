# nemochonk-engine for Spark AI Hub

[Mia's AI Lab](https://github.com/MiaAI-Lab)'s **nemochonk-engine**, a C++/CUDA engine built for
[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral 5
Nano), as a pre-built image for the NVIDIA DGX Spark (aarch64, GB10 sm_121) and
[Spark AI Hub](https://github.com/WaxacaBytes/spark-ai-hub).

Mia publishes the engine as source with a Docker wrapper
([NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark](https://github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark))
and no image. This repo builds exactly her `docker/Dockerfile`, at her commit `771f331` (v1.03, 2026-12-23), with
`TARGET=spark`, once, in CI. The only changes are pins: the source commit, the two CUDA 13.3.1 base images by digest, and
the Python packages by version.

| Tag | |
|---|---|
| `v1.03-771f331` | Mia's v1.03 at commit `771f331`, plus `nc_weight_edit.py` |
| `latest` | the newest build from `main` |

`/opt/nemochonk/scripts/nc_weight_edit.py MODEL_DIR EDIT_FILE OUT_DIR` (ours) applies a published low-rank weight edit such
as OpenUncensored's [`abliteration_edit.safetensors`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored)
(W' = W - B diag(s) B^T W on the residual writers of blocks 8-35) to the stock checkpoint: OUT_DIR links every file of
MODEL_DIR plus a ~1 GB `0-weight-edit.safetensors` with the edited writers, which the engine loads first. Point the engine's
`MODEL_DIR` at OUT_DIR.

**No weights in this image.** Mount Mistral's checkpoint and run it as her `docker/README.md` describes (`MODEL_DIR`,
`GDP_QUANT`, `TRUNK_QUANT`, `MAX_SEQ_LEN`, `MAX_SLOTS`, `NC_*` knobs).

## Credits and licenses

Engine, kernels, server and launcher: **MiaAI-Lab**, Apache-2.0 (her LICENSE is in this repo and in the image at
`/usr/share/doc/nemochonk-engine/`). Model and tokenizer: **Mistral AI**, under their own license. Base images: NVIDIA CUDA,
under NVIDIA's container license.
