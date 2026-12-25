# DGX Spark 2× Round-Robin Benchmarks

Full live benchmark results for **`llmodem-spark-stack`** running all three TensorFold models concurrently (1 resident + 2 parked) with automatic peer-parking and pre-sharded `.tfrank` GPU slab loaders on local NVMe.

## Test Environment

| Component | Configuration |
| :--- | :--- |
| **Cluster** | 2× NVIDIA DGX Spark (`GB10`, `sm_121`), 128 GB unified memory per node (`~121 GiB` usable), ConnectX-7 RoCE interconnect |
| **Driver / CUDA** | NVIDIA Driver `580.196.07` / CUDA `13.0` |
| **Recipes** | `recipes/glm` @ `89449ec` (`ABLIT=1`, `DRAFTER=dflash2`, `KV=fp8`, `DENSE=q8`, `PARALLEL=4`), `recipes/deepseek` @ `70e5b44` (`DERISKED=1`, `VISION_ON_WORKER=1`, `POOL_TOKENS=1048576`, `FLOOR_HARD_GIB=1.5`, `SLOTS=4`), `recipes/qwen4` @ `14946a0` (`DFLASH=1`, `KV=fp8`, `CONTEXT=524288`, `PARALLEL=16`) |
| **Storage** | Pre-packed `.tfrank` slabs on local NVMe (`~/.cache/llmodem-spark-stack/*.tfrank`) |
| **Schedule** | 2 full round-robin passes (`GLM → DeepSeek → Qwen4 → GLM → DeepSeek → Qwen4`), total wall time **817.2 s** (`13m 37s`) |
| **Parked GPU Memory** | GLM: ~1.6 GiB (head) / ~0.5 GiB (worker); DeepSeek: ~5.6 GiB / ~5.6 GiB; Qwen4: ~1.0 GiB (head) |

## Methodology

1. **Auto-unpark switch**: Send a streaming chat completion (`"Reply with OK."`, `max_tokens=32`) to the currently parked model. Measures full wall time to park the active sibling, reload `.tfrank` weights across TP ranks, and return the completion. Followed by a short hot warmup (`"Say READY."`) and verification of `/v1/metrics` (`tensorfold:parked`, `tensorfold:resident_mask`) and `MemAvailable` on both Sparks.
2. **Decode concurrency sweep**: Concurrent streaming completions (`C = 1, 2, 4, 8`, `max_tokens=256`, `temperature=0.0`, unique prompt salt per stream to avoid prefix cache hits). Reports average TTFT, per-stream decode tok/s (from first token to last token), and aggregate throughput (`total_tokens / wall_s`).
3. **Uncached prefill + Needle-in-a-Haystack recall**: Unique salted prompts targeting `4K, 8K, 16K, 32K, 64K, 128K` characters/tokens (`target_k * 4096` chars) with a freshly generated `SPARK-XXXXXXXX` passkey buried at 50% depth (`max_tokens=256`, `temperature=0.0`). Measures uncached prefill tok/s (`prompt_tokens / ttft_s`) and exact verbatim passkey recovery.

---

## Summary: Switch Times & Memory Headroom

| Model | Port | Round 1 Switch | Round 2 Switch | Hot TTFT (R1 / R2) | Head `MemAvailable` (R1 / R2) | Worker `MemAvailable` (R1 / R2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GLM-5.3-Flash** | `8888` | 22.92 s | 22.98 s | 106.6 ms / 106.0 ms | 5.74 GiB / 4.60 GiB | 6.97 GiB / 6.44 GiB |
| **DeepSeek-V4.1-Flash-1214-DERISKED** | `8890` | 27.11 s | 26.83 s | 230.1 ms / 208.4 ms | 6.49 GiB / 5.70 GiB | 7.99 GiB / 7.42 GiB |
| **Qwen4-35B-FP8** | `8891` | 16.73 s | 15.39 s | 71.8 ms / 67.1 ms | 65.24 GiB / 64.91 GiB | 108.64 GiB / 108.62 GiB |

All **6/6** switches verified `tensorfold:parked 0` on the active model and `tensorfold:parked 1` on both sibling models immediately after switch.

---

## Per-Model Detailed Results

### 1. GLM-5.3-Flash (`:8888`, 2× DGX Spark TP2)

#### Decode Concurrency (`max_tokens=256`)

| Conc | R1 Avg TTFT (ms) | R1 Per-Stream (tok/s) | R1 Total (tok/s) | R1 Wall (s) | R2 Avg TTFT (ms) | R2 Per-Stream (tok/s) | R2 Total (tok/s) | R2 Wall (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 257.4 | 44.9 | 42.9 | 5.96 | 227.6 | 42.1 | 40.6 | 6.31 |
| 2\* | 239.5 | 43.3 | 30.7 | 16.66 | 224.3 | 43.4 | 31.3 | 16.36 |
| 4\* | — | — | HTTP 503 | — | — | — | HTTP 503 | — |
| 8\* | — | — | HTTP 503 | — | — | — | HTTP 503 | — |

*\*With `rank_park` + `DRAFTER=dflash2`, GLM accepts 1 in-flight completion at a time and returns `HTTP 503` while busy; at `C=2`, the second request completed after a 5 s retry backoff (`~6 s + 5 s + 6 s ≈ 16.5 s`), and at `C=4`/`C=8` excess concurrent requests exhausted retries.*

#### Uncached Prefill & Needle Recall

| Target | Prompt Tokens (R1 / R2) | R1 TTFT (s) | R1 Prefill (tok/s) | R2 TTFT (s) | R2 Prefill (tok/s) | Needle (R1 / R2) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4K | 2,747 / 2,748 | 2.30 | 1,194.7 | 2.24 | 1,228.3 | PASS / PASS |
| 8K | 5,447 / 5,451 | 4.45 | 1,224.2 | 4.44 | 1,228.3 | PASS / PASS |
| 16K | 10,856 / 10,858 | 8.42 | 1,289.4 | 8.43 | 1,288.6 | PASS / PASS |
| 32K | 21,621 / 21,626 | 16.10 | 1,342.9 | 16.10 | 1,343.5 | PASS / PASS |
| 64K | 43,204 / 43,203 | 31.48 | 1,372.4 | 31.41 | 1,375.2 | PASS / PASS |
| 128K | 86,361 / 86,364 | 62.43 | 1,383.4 | 62.37 | 1,384.7 | PASS / PASS |

---

### 2. DeepSeek-V4.1-Flash-1214-DERISKED (`:8890`, 2× DGX Spark TP2)

#### Decode Concurrency (`max_tokens=256`)

| Conc | R1 Avg TTFT (ms) | R1 Per-Stream (tok/s) | R1 Total (tok/s) | R1 Wall (s) | R2 Avg TTFT (ms) | R2 Per-Stream (tok/s) | R2 Total (tok/s) | R2 Wall (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 413.6 | 105.2 | 89.9 | 2.85 | 344.0 | 114.8 | 99.4 | 2.57 |
| 2 | 681.0 | 84.2 | 135.0 | 3.79 | 597.2 | 74.7 | 125.1 | 4.09 |
| 4 | 1,240.8 | 55.0 | 172.0 | 5.95 | 1,249.0 | 50.8 | 161.6 | 6.34 |
| 8 | 4,227.9 | 48.6 | 161.6 | 12.68 | 4,069.9 | 52.2 | 170.9 | 11.98 |

#### Uncached Prefill & Needle Recall

| Target | Prompt Tokens (R1 / R2) | R1 TTFT (s) | R1 Prefill (tok/s) | R2 TTFT (s) | R2 Prefill (tok/s) | Needle (R1 / R2) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4K | 3,078 / 3,078 | 1.35 | 2,279.0 | 1.31 | 2,346.9 | PASS / PASS |
| 8K | 6,091 / 6,093 | 2.25 | 2,703.9 | 2.28 | 2,677.6 | PASS / PASS |
| 16K | 12,126 / 12,126 | 4.24 | 2,861.0 | 4.27 | 2,840.1 | PASS / PASS |
| 32K | 24,134 / 24,130 | 8.20 | 2,944.5 | 8.22 | 2,934.8 | PASS / PASS |
| 64K | 48,206 / 48,201 | 16.48 | 2,925.8 | 16.54 | 2,914.6 | PASS / PASS |
| 128K | 96,340 / 96,339 | 34.43 | 2,798.1 | 34.51 | 2,791.9 | PASS / PASS |

---

### 3. Qwen4-35B-FP8 (`:8891`, 1× DGX Spark)

#### Decode Concurrency (`max_tokens=256`)

| Conc | R1 Avg TTFT (ms) | R1 Per-Stream (tok/s) | R1 Total (tok/s) | R1 Wall (s) | R2 Avg TTFT (ms) | R2 Per-Stream (tok/s) | R2 Total (tok/s) | R2 Wall (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 122.6 | 62.2 | 60.4 | 4.24 | 121.7 | 71.7 | 69.3 | 3.69 |
| 2 | 147.5 | 47.6 | 92.5 | 5.54 | 146.1 | 53.5 | 101.1 | 5.06 |
| 4 | 249.4 | 40.5 | 144.7 | 7.08 | 241.8 | 40.4 | 147.4 | 6.95 |
| 8 | 444.4 | 29.1 | 197.9 | 10.35 | 439.3 | 28.7 | 203.2 | 10.08 |

#### Uncached Prefill & Needle Recall

| Target | Prompt Tokens (R1 / R2) | R1 TTFT (s) | R1 Prefill (tok/s) | R2 TTFT (s) | R2 Prefill (tok/s) | Needle (R1 / R2) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4K | 2,779 / 2,769 | 0.71 | 3,926.5 | 0.72 | 3,819.4 | PASS / PASS |
| 8K | 5,479 / 5,477 | 1.20 | 4,573.6 | 1.20 | 4,548.9 | PASS / PASS |
| 16K | 10,887 / 10,887 | 2.14 | 5,089.5 | 2.14 | 5,085.9 | PASS / PASS |
| 32K | 21,649 / 21,649 | 4.15 | 5,212.6 | 4.17 | 5,197.5 | PASS / PASS |
| 64K | 43,229 / 43,231 | 8.26 | 5,233.8 | 8.23 | 5,252.0 | PASS / PASS |
| 128K | 86,391 / 86,392 | 16.53 | 5,227.6 | 16.45 | 5,250.2 | PASS / PASS |
