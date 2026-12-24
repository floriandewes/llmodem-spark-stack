# Spark Park Protocol & `llmodem` Integration Contract

All DGX Spark recipes (`GLM-5.3-Flash`, `DeepSeek-V4.1-Flash`, `Qwen4-35B-FP8`, `NemoChonk-Nano`, and future additions) share one symmetric park protocol so any model can safely evict any other model on demand and `llmodem` can display live `active` / `parked` status every 3 seconds.

## 1. Environment Variables

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `TF_PARK_TOKEN` | Auto-minted 48-char hex (24 random bytes) | Shared Bearer secret for `/admin/*`. Explicit env / `scripts/local.sh` / `.env` value always wins. |
| `TF_PARK_BOOT` | `0` | `0`: boot resident (parking active `TF_PARK_PEERS` first). `1`: boot parked (~1–5s, minimal/0 GPU RAM). |
| `TF_PARK_HOLDER` | `<short model name>` | Identifier sent in `{"holder": "..."}` when calling peers (e.g. `glm`, `deepseek`, `qwen`, `nemochonk`). |
| `TF_PARK_NODES` | `spark-sgta,spark-s0` | Comma-separated cluster node names included in `{"nodes": [...]}` peer park payloads. |
| `TF_PARK_RANK_NODES` | `0=spark-sgta,1=spark-s0` | TP2 only: maps rank index to node name. |
| `TF_PARK_PEERS` | `""` | Comma-separated base URLs of sibling recipes (e.g. `http://10.10.1.101:8888,http://10.10.1.101:8890,...`). |
| `TF_PARK_AUTO` | `1` | `1`: auto-park peers and auto-unpark on incoming `/v1/chat/completions` or `/v1/completions`. `0`: return `503` while parked. |

## 2. HTTP Endpoints

### `GET /admin/resident`
- **Auth**: Requires `Authorization: Bearer <TF_PARK_TOKEN>` when `TF_PARK_TOKEN` is non-empty (`401 Unauthorized` otherwise).
- **Response (`200 OK`)**:
  ```json
  {"resident_mask": 1, "parked": false, "generating": 0, "lock": false}
  ```
  - `resident_mask`: bitmask of resident ranks (`0` when parked; `1` for single-GPU active; `3` for TP2 active). Always mask unused high bits (older GLM builds emitted `4294967292 = 0xfffffffc` when parked; new patches mask with `raw & active_need`).
  - `parked`: explicit boolean (`true` when weights are shed, `false` when resident).

### `POST /admin/park`
- **Auth**: Same Bearer check.
- **Request body**: `{"nodes": ["spark-sgta", "spark-s0"], "holder": "<caller>"}` (optional/ignored by single-GPU process parkers).
- **Busy handling**: If any generation is in-flight (`generating > 0`), return `503 Service Unavailable` with header `Retry-After: 5` and `{"ok": false}`. Callers retry every 3 seconds (up to 100 attempts).
- **Success (`200 OK`)**:
  ```json
  {"ok": true, "mask": 0, "resident_mask": 0, "parked": true, "mem_available": 121749737472}
  ```

### `POST /admin/unpark`
- **Auth**: Same Bearer check.
- **Behavior**: Serialized under a single lock; parks all active `TF_PARK_PEERS` first, reloads weights (from `.tfrank` or engine restart), and returns `200 OK` with `"parked": false`.

### `GET /v1/metrics` (and `/metrics`)
- **Auth**: **Unauthenticated** (so `llmodem` and Prometheus always get live park state even without a token).
- **Availability**: MUST return **`200 OK` even when parked** (never `503` when parked!).
- **Required gauges**:
  ```prometheus
  # HELP tensorfold:parked 1 when model weights are parked (shed from GPU), 0 when resident.
  # TYPE tensorfold:parked gauge
  tensorfold:parked 0
  # HELP tensorfold:resident_mask Bitmask of resident TP ranks (0 when parked).
  # TYPE tensorfold:resident_mask gauge
  tensorfold:resident_mask 1
  ```

### `GET /health` & `GET /v1/models`
- MUST continue returning **`200 OK` while parked** so `llmodem` keeps the endpoint `UP` and lists its models (ready to trigger auto-unpark on request).

## 3. Common Gotchas Checklist

1. **Boot memory arena leak (`ARENA=pack`)**: Engines that pack weight allocations into a single persistent CUDA arena (like DeepSeek v1.5.2+ `TF_DSV41_ARENA=pack`) will NOT release unified RAM on per-buffer `cuMemFree` unless `ARENA=0` or `shed()` explicitly frees the boot arena. Always verify `MemAvailable` after `POST /admin/park`!
2. **Stale GPU pointers after unpark**: Draft models (e.g. Qwen4 DFlash2 `table_w`), prefill pointer tables (DeepSeek `x3gm` ready flag), or POSIX SHM rings (NemoChonk `ShmImageRingClient`) can cache pre-park addresses/FDs. Always rebind/reopen after restore and verify with a post-unpark generation.
3. **Request gate deadlock**: If an HTTP request enters a global `generating` counter *before* `park.prepare()` runs, checking `generating != 0` inside `prepare()` will falsely report `Busy` on its own wake request! Either call `park.prepare()` before incrementing `generating`, or compare against `> 1`.
4. **Bash `RETURN` trap + `local` vars**: Never put `trap 'rm -f "$local_var"' RETURN` inside a bash helper function under `set -u` — the trap fires in the caller scope where `local_var` is unbound.
5. **High bits in `resident_mask`**: Always check `(( (mask & 3) == 0 ))` when inspecting peer `resident_mask` so legacy GLM builds (`4294967292`) are recognized as parked.
