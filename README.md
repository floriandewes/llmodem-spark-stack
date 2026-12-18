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

## Commercial & Licensing Notes

See [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md) for full third-party attribution and license details.

- **Commercial-safe defaults out of the box**:
  - Orchestration scripts & all 3 recipe submodules: **Apache-2.0**
  - Upstream TensorFold engine: **Apache-2.0** (pre-0.6.0 code **MIT**)
  - Default weights: **MIT** (DeepSeek-V4.1-Flash, GLM-5.3-Flash base & MTP head) and **Apache-2.0** (GLM EXL3 quant, Qwen4-35B-A3B-FP8, RadixArk Qwen4 DFlash2)
  - **`--glm-drafter` defaults to `mtp` (MIT)** because Inco AI's optional GLM DFlash2 drafter (`--glm-drafter dflash2`) is licensed **CC BY-NC-ND 4.0** (non-commercial/research only).
- **Local builds & downloads**: NVIDIA NGC/CUDA base containers and Hugging Face weights are pulled/built directly on the target host rather than redistributed in this repository.
