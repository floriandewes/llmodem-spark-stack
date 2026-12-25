# llmodem-spark-stack

One-click installer and lifecycle manager bundling **[llmodem](https://github.com/floriandewes/llmodem)** with three high-performance DGX Spark (GB10, `sm_121`) TensorFold model recipes:

| Model | Default Port | Topology | Fast `.tfrank` Loader | Default Commercial-Safe Weights |
| :--- | :---: | :---: | :---: | :--- |
| **GLM-5.3-Flash** (`recipes/glm`) | `8888` | 2× DGX Spark (TP2) | Yes (~15–25 s unpark) | Apache-2.0 quant / MIT base & MTP (`DRAFTER=mtp`) |
| **DeepSeek-V4.1-Flash-1214** (`recipes/deepseek`) | `8890` | 2× DGX Spark (TP2) | Yes (~25–30 s unpark) | MIT (EXL3 2.9 bpw + Engram shards) |
| **Qwen4-35B-A3B-FP8** (`recipes/qwen4`) | `8891` | 1× DGX Spark | Yes (~14–16 s unpark) | Apache-2.0 + RadixArk DFlash2 (Apache-2.0) |
| **llmodem** (`llmodem`) | `8000` (API) / `8080` (Web) | Unified router | — | Your unified OpenAI endpoint + TUI + Web UI |

All selected Spark models share one automatically minted 24-byte random `TF_PARK_TOKEN` (`0600`) and automatically park each other when a client requests a different model through `llmodem`, keeping GPU/CUDA/RoCE/NCCL initialized so model switching takes ~15–30 seconds instead of an hour.

---

## Architecture

```text
OpenAI Clients ──▶ llmodem (:8000 /v1, Web :8080, TUI)
                      │  polls active/parked every 3s + instant wake refresh
                      ├──▶ :8888  GLM-5.3-Flash             (2x Spark TP2, auto-parks peers)
                      ├──▶ :8890  DeepSeek-V4.1-Flash-1214  (2x Spark TP2, auto-parks peers)
                      └──▶ :8891  Qwen4-35B-FP8             (1x Spark,     auto-parks peers)
```

---

## Quick Start

### 1. Clone with submodules

```bash
git clone --recurse-submodules https://github.com/floriandewes/llmodem-spark-stack.git
cd llmodem-spark-stack
```

### 2. One-click install

**Interactive wizard (recommended):**
```bash
./install.sh
```

**Non-interactive 2× DGX Spark (all 3 models + llmodem):**
```bash
./install.sh \
  --worker fd@10.100.1.102 \
  --head-node spark-sgta \
  --worker-node spark-s0 \
  --active-model qwen4 \
  --cache-dir '$HOME/.cache/llmodem-spark-stack'
```

**Non-interactive 1× DGX Spark (Qwen4 + llmodem):**
```bash
./install.sh --yes
```

**Preview everything without writing files or launching containers:**
```bash
./install.sh --worker fd@10.100.1.102 --dry-run
```

### 3. Daily operations

```bash
./status.sh                     # live table: active/parked state per model + llmodem URLs
./spark-stack tui               # launch llmodem Textual TUI (press 'p' to park any model)
./spark-stack park all          # shed weights from all Spark models
./spark-stack unpark glm        # park active peers and wake GLM-5.3-Flash
./stop.sh                       # stop llmodem + all model containers cleanly
./start.sh                      # start active model resident, sibling models parked, + llmodem
./spark-stack doctor            # verify Docker, GPU, SSH to worker, disk space, and venv
```

### 4. Auto-start on reboot (systemd)

All three containers use `--restart no` so they never race for unified memory on reboot. Generate and install a single sequential systemd unit instead:

```bash
./spark-stack systemd                  # inspect unit file
sudo ./spark-stack systemd --install   # install /etc/systemd/system/llmodem-spark-stack.service
sudo systemctl daemon-reload
sudo systemctl enable --now llmodem-spark-stack.service
```

---

## What `./install.sh` Configures Automatically

1. **Shared Park Token**: Mints a single random 24-byte hex secret at `.stack/park.token` (`chmod 600`) unless `--park-token` or `--park-token-file` is provided.
2. **Peer Mesh**: Wires `TF_PARK_PEERS`, `TF_PARK_NODES`, `TF_PARK_RANK_NODES`, and `TF_PARK_TOKEN` across `recipes/deepseek/scripts/local.sh`, `recipes/glm/scripts/local.sh`, and `recipes/qwen4/.env`.
3. **OOM-Safe Boot Order**: Starts `--active-model` first with `TF_PARK_BOOT=0` (resident) and all remaining models with `TF_PARK_BOOT=1` (parked in seconds).
4. **Non-Destructive `llmodem/config.json` Merge**: Adds/updates the enabled Spark endpoints with the shared `park_token`, `service: "chat"`, and `park_check_interval_s: 3.0` while preserving any existing custom endpoints (such as local `llama.cpp` or Whisper servers).
5. **Fast `.tfrank` Slabs**: Enables `RANK_PACK=1` across all three models. Leave `--cache-dir` empty to store `.tfrank` beside model weights, or set `--cache-dir '$HOME/.cache/llmodem-spark-stack'` to place packs on fast internal NVMe.

---

## Benchmarks (2× DGX Spark)

Measured live on a 2× NVIDIA DGX Spark (`GB10`, `sm_121`, 128 GB unified memory per node, ConnectX-7 RoCE) cluster across **two full round-robin passes** (`GLM → DeepSeek → Qwen4 × 2`, total wall time `817.2 s`) with all three containers running concurrently (1 resident, 2 parked) and `.tfrank` packs on local NVMe. Every pass triggered a live peer-park + `.tfrank` auto-unpark switch (**6/6 succeeded**). See [`docs/benchmarks.md`](docs/benchmarks.md) for methodology, config details, and full per-round numbers.

### Model Switching & Memory Headroom

| Model | Port | Topology | R1 Switch | R2 Switch | Hot TTFT (R1 / R2) | Free RAM After Load (Head / Worker) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GLM-5.3-Flash** | `8888` | 2× Spark (TP2) | **22.92 s** | **22.98 s** | 107 ms / 106 ms | 5.74 / 6.97 GiB (R1), 4.60 / 6.44 GiB (R2) |
| **DeepSeek-V4.1-Flash-1214-DERISKED** | `8890` | 2× Spark (TP2) | **27.11 s** | **26.83 s** | 230 ms / 208 ms | 6.49 / 7.99 GiB (R1), 5.70 / 7.42 GiB (R2) |
| **Qwen4-35B-FP8** | `8891` | 1× Spark | **16.73 s** | **15.39 s** | 72 ms / 67 ms | 65.24 / 108.64 GiB (R1), 64.91 / 108.62 GiB (R2) |

### Decode Concurrency Sweep (`max_tokens=256`, Round 1 / Round 2)

| Model | C=1 Per-Stream (tok/s) | C=1 Total (tok/s) | C=2 Total (tok/s) | C=4 Total (tok/s) | C=8 Total (tok/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GLM-5.3-Flash** (`ABLIT=1`, `DRAFTER=dflash2`) | 44.9 / 42.1 | 42.9 / 40.6 | 30.7 / 31.3\* | 503\* | 503\* |
| **DeepSeek-V4.1-Flash-1214-DERISKED** | **105.2 / 114.8** | **89.9 / 99.4** | 135.0 / 125.1 | **172.0 / 161.6** | 161.6 / 170.9 |
| **Qwen4-35B-FP8** (`DFLASH=1`) | 62.2 / 71.7 | 60.4 / 69.3 | 92.5 / 101.1 | 144.7 / 147.4 | **197.9 / 203.2** |

*\*GLM's current `rank_park` + `dflash2` serving path accepts 1 in-flight completion at a time and returns `HTTP 503` while busy (so `C=2` serialized across retry backoff and `C=4`/`C=8` returned `503`).*

### Uncached Prefill & Needle-in-a-Haystack Recall (`4K..128K`, Round 1 / Round 2)

| Model | 4K tok/s | 8K tok/s | 16K tok/s | 32K tok/s | 64K tok/s | 128K tok/s (TTFT) | Needle Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GLM-5.3-Flash** | 1,195 / 1,228 | 1,224 / 1,228 | 1,289 / 1,289 | 1,343 / 1,344 | 1,372 / 1,375 | 1,383 / 1,385 (~62.4 s) | **12/12 PASS** |
| **DeepSeek-V4.1-Flash-1214** | 2,279 / 2,347 | 2,704 / 2,678 | 2,861 / 2,840 | 2,945 / 2,935 | 2,926 / 2,915 | 2,798 / 2,792 (~34.5 s) | **12/12 PASS** |
| **Qwen4-35B-FP8** | 3,927 / 3,819 | 4,574 / 4,549 | 5,090 / 5,086 | 5,213 / 5,198 | 5,234 / 5,252 | **5,228 / 5,250** (~16.5 s) | **12/12 PASS** |

---

## Commercial & Licensing Notes

See [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md) for full third-party attribution and license details.

- **Commercial-safe defaults out of the box**:
  - Orchestration scripts & all 3 recipe submodules: **Apache-2.0**
  - Upstream TensorFold engine: **Apache-2.0** (pre-0.6.0 code **MIT**)
  - Default weights: **MIT** (DeepSeek-V4.1-Flash, GLM-5.3-Flash base & MTP head) and **Apache-2.0** (GLM EXL3 quant, Qwen4-35B-A3B-FP8, RadixArk Qwen4 DFlash2)
  - **`--glm-drafter` defaults to `mtp` (MIT)** because Inco AI's optional GLM DFlash2 drafter (`--glm-drafter dflash2`) is licensed **CC BY-NC-ND 4.0** (non-commercial/research only).
- **Local builds & downloads**: NVIDIA NGC/CUDA base containers and Hugging Face weights are pulled/built directly on the target host rather than redistributed in this repository.
