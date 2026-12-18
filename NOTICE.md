# NOTICE

**llmodem-spark-stack**
Copyright 2026 Florian Dewes

This repository bundles orchestration scripts, configuration generators, and git submodules for deploying **llmodem** together with **DeepSeek-V4.1-Flash**, **GLM-5.3-Flash**, and **Qwen4-35B-A3B-FP8** on NVIDIA DGX Spark (GB10, `sm_121`) systems.

The installer, CLI, and orchestration scripts in this repository (`install.sh`, `start.sh`, `stop.sh`, `status.sh`, `spark-stack`, `stack/`) are licensed under the **Apache License, Version 2.0** (see [LICENSE](LICENSE)).

Each bundled submodule, upstream engine, base container, and model checkpoint retains its own license and notices:

---

## Bundled Submodules

### 1. `llmodem/`
- Source: https://github.com/floriandewes/llmodem
- Copyright 2026 Florian Dewes. See `llmodem/LICENSE` (if present) or the author's licensing terms.

### 2. `recipes/deepseek/` (`DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`)
- Source: https://github.com/floriandewes/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks
- Upstream: https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks
- License: **Apache License, Version 2.0**
- Preserve `recipes/deepseek/LICENSE`, `recipes/deepseek/NOTICE`, and `recipes/deepseek/CREDITS.md` when redistributing.
- **Modifications over upstream MiaAI-Lab**: Added pre-sharded `.tfrank` GPU slab loader (`0111-rank-pack-loader.patch`), GLM-compatible rank-park with `/v1/metrics` `tensorfold:parked` propagation (`0112-rank-park.patch`), parallel AOT needs (`0113-parallel-aot-needs.patch`), and auto-generated default `TF_PARK_TOKEN`.

### 3. `recipes/glm/` (`GLM-5.3-Flash-DGX-Sparks-1104`)
- Source: https://github.com/floriandewes/GLM-5.3-Flash-DGX-Sparks-1104
- Upstream: https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104
- License: **Apache License, Version 2.0**
- Preserve `recipes/glm/LICENSE`, `recipes/glm/NOTICE.md`, `recipes/glm/CREDITS.md`, and the `From:` author headers inside `recipes/glm/patches/engine/*.patch` when redistributing.
- **Modifications over upstream MiaAI-Lab**: Added pre-sharded `.tfrank` GPU slab loader (`0018-glm-rank-pack.patch`) and `/v1/metrics` `tensorfold:parked` / clean `resident_mask` propagation (`0019-rank-park-metrics.patch`).

### 4. `recipes/qwen4/` (`Qwen4-35B-FP8-DGX-Spark`)
- Source: https://github.com/floriandewes/Qwen4-35B-FP8-DGX-Spark
- Upstream: https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark
- License: **Apache License, Version 2.0**
- Preserve `recipes/qwen4/LICENSE`, `recipes/qwen4/NOTICE`, `recipes/qwen4/TensorFold/LICENSE`, `recipes/qwen4/TensorFold/NOTICE`, `recipes/qwen4/TensorFold/THIRD_PARTY_NOTICES.md`, and `recipes/qwen4/TensorFold/LICENSES/` when redistributing.
- **Modifications over upstream MiaAI-Lab**: Fixed DFlash2 post-unpark weight pointer refresh (`cuda_dflash.zig`, `cuda_lanes.zig`), added `.tfrank` GPU slab loader (`cuda_rank_pack.zig`), set `--restart no`, and exposed `tensorfold:parked` / `tensorfold:resident_mask` on `/v1/metrics`.

---

## Upstream Inference Engine

- **TensorFold** (https://github.com/ashhart/TensorFold) by Ash Hart and the TensorFold contributors:
  - Licensed under **Apache License, Version 2.0** (from 0.6.0; pre-0.6.0 code remains **MIT**).
  - Third-party components (ExLlamaV3, xgrammar, libjpeg-turbo, libwebp, Zig, etc.) are documented in TensorFold's `THIRD_PARTY_NOTICES.md` and `LICENSES/`.

---

## Third-Party Runtime Assets Downloaded on the Target Machine (Not Redistributed Here)

This repository does **not** redistribute NVIDIA container images or model weights. They are downloaded directly onto the target host during installation under their own licenses:

| Asset | License | Commercial Use Notes |
| :--- | :--- | :--- |
| NVIDIA NGC PyTorch / CUDA base containers (`nvcr.io/nvidia/pytorch:*`, `nvidia/cuda:*`) | NVIDIA Deep Learning Container / CUDA License | Pulled directly from NGC / Docker Hub during local image build. Do not redistribute built images containing NVIDIA layers without verifying NVIDIA redistribution terms. |
| `Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw` (+ Engram shards from `deepseek-ai/DeepSeek-V4.1-Flash-1017`) | **MIT** | Permitted commercially. |
| `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold` (from `zai-org/GLM-5.3-Flash`) | **Apache-2.0** (quant) / **MIT** (base model & MTP head) | Permitted commercially. Default in this stack uses `DRAFTER=mtp` (MIT). |
| Optional GLM DFlash2 drafter (`--glm-drafter dflash2`, Inco AI) | **CC BY-NC-ND 4.0** | **Non-commercial / research only.** Disabled by default in `llmodem-spark-stack`; requires a separate license from Inco AI for commercial use. |
| `Qwen/Qwen4-35B-A3B-FP8` | **Apache-2.0** | Permitted commercially. |
| `RadixArk/Qwen4-35B-A3B-Dflash2` | **Apache-2.0** | Permitted commercially. |

---

## Trademark Notice

This project is an independent integration bundle and is not affiliated with or endorsed by NVIDIA Corporation, DeepSeek AI, Z.AI, Alibaba / Qwen, Ash Hart / TensorFold, or Mia's AI Lab. All product names and trademarks are the property of their respective owners.
