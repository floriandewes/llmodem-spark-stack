# `.tfrank` Pre-Sharded GPU Slab Pack Specification

## When to Add `.tfrank` vs. Skip

- **Add `.tfrank`** when:
  - Cold boot or unpark takes >90–120s due to thousands of small safetensors tensor reads, per-layer host repacking, or cross-shard TP slicing (e.g. DeepSeek EXL3 `mul1`: ~60 min → ~25–30s; GLM EXL3: ~6 min → ~15–25s; Qwen4 FP8: ~98s → ~15–21s).
  - The engine is TensorFold (Zig/CUDA), where `cuda_rank_pack.zig` / `rank_pack.zig` drops cleanly in front of `cuda_weights` upload.
- **Skip `.tfrank`** when:
  - The engine already loads in <60–120s from a handful of contiguous shards and performs fast on-the-fly quantization where a pre-packed format would require invasive C++/CUDA loader rewrites with low ROI (e.g. NemoChonk-Nano's 4 safetensors shards, ~80–140s cold load).

## Design Principles

1. **Pre-sharded per rank**: One file per TP rank (`rank0of2.tfrank`, `rank1of2.tfrank`, or `rank0of1.tfrank` for single-GPU) containing exact post-transform, post-TP-slice, GPU-ready tensor bytes laid out in contiguous slabs.
2. **Exact alignment for `O_DIRECT` + GPU kernels**:
   - File header + slab starts aligned to `4096` bytes (`O_DIRECT` page boundary).
   - Independent tensors inside slabs aligned to `256` bytes.
   - Paired `ex_stacks` routed+shared tensors (`suh`/`svh`) placed back-to-back with zero padding so `ex_stacks.bind` works in place.
3. **Config hash & integrity**:
   - Store a 32-byte `config_hash` covering `rank`, `world`, quantization/draft/vision/sharding knobs, and model format so stale packs fail fast with a clear message.
   - Store optional per-slab `BLAKE3` digests (`RANK_PACK_VERIFY=1` checks on load; `0` by default for maximum ~4–6 GiB/s speed).
   - Store `checkpoint_digest` matching the engine's session/prepared digest (e.g. `"TensorFold dsv41 pack v3"` per-shard SHA-256 for DeepSeek v1.6.x).
4. **Parallel `O_DIRECT` + 128 MiB Pinned Ring Loader**:
   - Allocate 1 contiguous `DeviceBuffer` per slab (~40–50 allocations total instead of thousands).
   - Slice slabs into 16 MiB aligned read jobs.
   - Run `N` reader threads (`RANK_PACK_THREADS=8`) doing `pread` with `O_DIRECT` (auto-falling back to buffered `pread` + `POSIX_FADV_DONTNEED` on filesystems without `O_DIRECT`) into an 8-slot × 16 MiB (128 MiB) pinned host ring overlapped with `cuMemcpyHtoDAsync`.
   - Zero OS page-cache bloat on unified-memory DGX Sparks!
5. **Default Path & NVMe Override Convention**:
   - **Default**: `${MODEL_DIR%/}.tfrank` (or `${SNAPSHOT_DIR%/}.tfrank`) right beside the original checkpoint so everything stays organized under `~/models/...`.
   - **Override**: `RANK_PACK_DIR` (and `WORKER_RANK_PACK_DIR` for TP2) in `scripts/local.sh` / `.env` so users with USB/NAS model storage can place `.tfrank` slabs on fast internal NVMe (`$HOME/.cache/<recipe>/...tfrank`).
   - **Single-pass conversion**: Read each source safetensors shard **once** sequentially, drop its page cache immediately, emit rank 0 + rank 1 + optional `vision.safetensors` sidecar in one pass, and `rsync` only `rank1of2.tfrank` + lightweight metadata (no raw safetensors) to the worker Spark.

## Reference Implementations

| Model | Reference Repo | Key Files |
| :--- | :--- | :--- |
| DeepSeek-V4.1-Flash (TP2 EXL3) | `floriandewes/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` | `zig/patches-upstream/0136-rank-pack-loader.patch` (`rank_pack.zig`, `rank_pack_cuda.zig`, `weight_pack.zig`, `dsv41_weight_pack.zig`) |
| GLM-5.3-Flash (TP2 EXL3) | `floriandewes/GLM-5.3-Flash-DGX-Sparks-1104` | `patches/engine/0018-glm-rank-pack.patch` (`cuda_rank_pack.zig`, `rank_pack_format.zig`) |
| Qwen4-35B-FP8 (1× GPU FP8 + DFlash2) | `floriandewes/Qwen4-35B-FP8-DGX-Spark` | `TensorFold/zig/src/families/flashnext/cuda_rank_pack.zig` (`rank0of1.tfrank` + `mtp.tfrank`) |
