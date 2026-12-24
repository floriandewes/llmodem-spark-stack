---
name: spark-recipe-patcher
description: >-
  Automates forking, adding TensorFold/llmodem-compatible park/unpark and peer-parking,
  adding pre-sharded .tfrank GPU slab loaders, deploying to NVIDIA DGX Spark (GB10 sm_121)
  clusters, verifying live park/unpark round-trips, and running decode/prefill/needle
  benchmarks. Use this skill whenever the user points to a DGX Spark / RTX Spark LLM
  serving recipe (GitHub URL or local path) and asks to add park support, add .tfrank
  fast loading, port upstream changes, deploy on the Sparks, or benchmark a Spark model.
---

# Spark Recipe Patcher (Park + `.tfrank` + Live Benchmark)

Standard runbook for turning any NVIDIA DGX Spark (`GB10`, `sm_121`) LLM serving recipe into a cluster-friendly, `llmodem`-compatible endpoint with fast model switching.

## Non-Negotiable Rules

1. **Fork on GitHub first**: If given an upstream GitHub URL (e.g. `MiaAI-Lab/...`), fork it under the user's GitHub account (`gh repo fork <owner>/<repo> --clone=false`) before cloning or editing. Keep `origin` = user's fork and `upstream` = original repo.
2. **Never leak `TF_PARK_TOKEN`**: Never echo, log, or print `~/projects/.park-token` or `TF_PARK_TOKEN` in stdout or replies. When transferring or piping tokens, pass over stdin and redact `park token:` output.
3. **`--restart no` always**: Containers must never auto-boot on reboot and race sibling recipes for unified memory.
4. **Verify real memory release**: After `POST /admin/park`, always verify `MemAvailable` rises by the full model footprint and GPU process memory drops to ~0 (or minimal TensorFold idle footprint).
5. **Verify post-unpark correctness**: Always run a completion (and needle recall for long-context models) *after* an unpark cycle to catch stale draft/prefill GPU pointers.
6. **Respect licenses**: Keep `LICENSE`, `NOTICE`, `CREDITS.md`, and upstream patch `From:` lines intact; flag non-commercial drafters/checkpoints (e.g. CC BY-NC-ND).

---

## Step 1: Fork, Clone, and Classify Engine Archetype

1. Fork & clone locally (and later to `spark-sgta:~/projects/<repo>`):
   ```bash
   gh repo fork <upstream_owner>/<repo> --clone=false || true
   git clone git@github.com:<user>/<repo>.git
   git -C <repo> remote add upstream https://github.com/<upstream_owner>/<repo>.git
   ```
2. Inspect the repo (`README.md`, `Dockerfile`, `start.sh`, `scripts/config.sh`, engine source) and classify into one of three archetypes:

| Archetype | Signals | Park Strategy | `.tfrank` Strategy |
| :--- | :--- | :--- | :--- |
| **A. TensorFold TP2 (patch series)** | `patches/` or `zig/patches-upstream/*.patch`, Zig 0.17, `LaneHost`, `cuda_model.zig` | In-process weight shed (`rank_park.zig` + `status_routes.zig`). Read [tensorfold-patterns.md](./references/tensorfold-patterns.md). | Add pre-sharded `rank{r}of{w}.tfrank` parallel `O_DIRECT` + 128 MiB pinned-ring loader. Read [tfrank-spec.md](./references/tfrank-spec.md). |
| **B. TensorFold single-GPU (vendored)** | Vendored `TensorFold/zig/`, single rank (`flash_park.zig`) | In-process weight shed (`flash_park.zig` + `status_routes.zig`). Read [tensorfold-patterns.md](./references/tensorfold-patterns.md). | Add single-rank `rank0of1.tfrank` (+ optional `mtp.tfrank`) loader. Read [tfrank-spec.md](./references/tfrank-spec.md). |
| **C. Standalone C++/CUDA or Python HTTP+Engine** | Separate HTTP frontend (`http_server.py`, FastAPI, etc.) + engine binary/process (e.g. NemoChonk, vLLM, llama.cpp) | **Drop-in process-supervisor park** using [park_manager.py](./resources/park_manager.py). Frees 100% GPU RAM in ~1s with zero CUDA pointer risks. | Evaluate ROI first: skip if cold load is already <60–120s or uses on-the-fly quantization across few shards; only add if safetensors I/O or repacking dominates boot. |

3. Pick an unused port on `spark-sgta` for `scripts/local.sh` (check `ss -tlnp`; keep upstream default port in `scripts/config.sh` unless asked otherwise):
   - Existing Spark ports: `:8888` GLM, `:8890` DeepSeek, `:8891` Qwen4, `:8892` NemoChonk.

---

## Step 2: Apply Park + Peer-Parking + `/v1/metrics`

Read [park-protocol.md](./references/park-protocol.md) for the exact contract. Every patched recipe MUST satisfy:

- **Shared token & auto-mint**: Add [park_config_snippet.sh](./resources/park_config_snippet.sh) to `scripts/config.sh` so an explicit `TF_PARK_TOKEN` (env / `scripts/local.sh` / `.env`) is preserved and an unset token auto-mints a fresh 24-byte random hex secret (`od -An -N24 -tx1 /dev/urandom`).
- **Startup peer-parking**: Copy [park-peers.sh](./resources/park-peers.sh) into `scripts/park-peers.sh` and invoke `park_peers` before starting the engine when `TF_PARK_BOOT=0`.
- **Admin HTTP routes** (Bearer `TF_PARK_TOKEN` required when set; `401` on bad/missing token):
  - `GET /admin/resident` → `{"resident_mask": 0|1|3, "parked": true|false, "generating": N, "lock": true|false}`
  - `POST /admin/park` → `503` + `Retry-After: 5` if busy; otherwise sheds weights and returns `200` `{"ok": true, "mask": ..., "resident_mask": 0, "parked": true, "mem_available": <bytes>}`
  - `POST /admin/unpark` (and auto-unpark on `/v1/chat/completions` & `/v1/completions` when `TF_PARK_AUTO=1`) → parks active peers in `TF_PARK_PEERS`, reloads weights, serves request.
- **Unauthenticated `/v1/metrics` (and `/metrics`)**: Always returns `200 OK` (even while parked!) with:
  ```prometheus
  # HELP tensorfold:parked 1 when model weights are parked (shed from GPU), 0 when resident.
  # TYPE tensorfold:parked gauge
  tensorfold:parked 0
  # HELP tensorfold:resident_mask Bitmask of resident TP ranks (0 when parked).
  # TYPE tensorfold:resident_mask gauge
  tensorfold:resident_mask 1
  ```
- **Container policy**: Set `--restart no` in `docker run` and forward all `TF_PARK_*` env vars.
- **Unit test**: Adapt [test_park_template.py](./resources/test_park_template.py) (for Python frontends) or run Zig `compile-*-server` / `ast-check` + clean-room `git apply` (for TensorFold recipes).

---

## Step 3: Evaluate & Apply `.tfrank` Fast Loader (When Applicable)

Read [tfrank-spec.md](./references/tfrank-spec.md). Apply when the recipe is TensorFold (Archetypes A & B) or suffers multi-minute safetensors load/repack times:

- Default output path: `${MODEL_DIR%/}.tfrank` (or `${SNAPSHOT_DIR%/}.tfrank`) beside the original weights.
- Overridable via `RANK_PACK_DIR` (and `WORKER_RANK_PACK_DIR` for TP2) in `scripts/local.sh` / `.env` to place packs on fast internal NVMe (`~/.cache/...`).
- Parallel `O_DIRECT` + 128 MiB pinned host ring + async `cuMemcpyHtoDAsync` (`RANK_PACK_THREADS=8`, `RANK_PACK_VERIFY=0`).
- Ensure `unpark` / `restore` reloads directly from `.tfrank` (not raw safetensors!).

---

## Step 4: Deploy on Spark Cluster & Verify Live Park Round-Trip

1. Push changes to the user's fork, then clone/pull on `spark-sgta` (`10.10.1.101`).
2. Create gitignored `scripts/local.sh` (or `.env`) with mode `0600`, reading `~/projects/.park-token`, setting the assigned `PORT`, `TF_PARK_PEERS` (other Spark endpoints), and `TF_PARK_NODES=spark-sgta,spark-s0`.
3. Park active sibling recipes (verify free RAM via `free -h`) before downloading large weights or starting the container.
4. Build the `sm_121` Docker image and start the recipe; record cold-boot time and resident GPU memory (`nvidia-smi`).
5. Run [verify_live_park.sh](./scripts/verify_live_park.sh) on `spark-sgta`:
   ```bash
   bash verify_live_park.sh --port <PORT> --model "<SERVED_NAME>" --peer-port 8888 --peer-model "GLM-5.3-Flash"
   ```
   Confirm: `401` unauth → `park` in ~1–5s with full RAM reclaim → parked `200` on `/health` + `/v1/metrics` (`tensorfold:parked 1`) → peer wakes cleanly → request to parked target auto-parks peer, unparks target, and returns a valid answer.

---

## Step 5: Benchmark, Commit, and Push

1. Run [bench_endpoint.py](./scripts/bench_endpoint.py) on `spark-sgta` (ensure no competing live traffic if measuring peak throughput):
   ```bash
   python3 bench_endpoint.py --url http://127.0.0.1:<PORT>/v1/chat/completions --model "<SERVED_NAME>"
   ```
   Measures: `C=1, 2, 4, 8` decode throughput + TTFT + `4K..128K` uncached prefill tok/s + needle-in-a-haystack recall.
2. Commit and push all verified changes to the user's GitHub fork (`origin/main`), sync `spark-sgta`, and (if requested) add/bump the recipe in `llmodem-spark-stack` and `llmodem`.
