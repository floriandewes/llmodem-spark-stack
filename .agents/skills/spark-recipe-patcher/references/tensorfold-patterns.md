# TensorFold (Zig 0.17 + CUDA) Patching Playbook

Use this reference for Archetype A (patch-series TP2 recipes like DeepSeek & GLM) and Archetype B (vendored single-GPU recipes like Qwen4 / FlashNext).

## 1. Local Zig 0.17 Verification Before Touching the Sparks

Always verify Zig syntax and cross-compilation locally before rebuilding Docker on the Sparks:
- Check clean-room patch application from the recipe's pinned `TF_REF`:
  ```bash
  git reset --hard <TF_REF> && git clean -fdx
  for p in patches/*.patch; do git apply "$p"; done
  ```
- Run Zig syntax/compile checks:
  - DeepSeek: `zig build compile-dsv41-server dsv41-weight-pack test-dsv41-rank-pack-host`
  - GLM: `zig build check-native-cuda-host`
  - Single-file sanity: `zig ast-check <file>.zig`
- Remember `env_validate_test.zig` (DeepSeek): adding any `TF_DSV41_*` env rule increments the expected `[4]usize` group counts in `env_validate_test.zig`.

## 2. Exposing `/v1/metrics` Parked Gauges in TensorFold

In `zig/src/server/rank_park.zig` (TP2) or `zig/src/server/flash_park.zig` (single-GPU):

```zig
pub fn writeMetrics(srv: *Server, w: *std.Io.Writer) !void {
    // Guard against fake/mock engines in CPU unit tests (e.g. check TF_PARK_RANK_NODES or park.current())
    const raw: u32 = srv.engine.residentRanks(); // or hostOf(srv).residentBits() & need
    const parked: u32 = if ((raw & 3) == 0) 1 else 0;
    const mask: u32 = if (parked == 1) 0 else (raw & 3);
    try w.print(
        "# HELP tensorfold:parked 1 when model weights are parked (shed from GPU), 0 when resident.\n" ++
        "# TYPE tensorfold:parked gauge\ntensorfold:parked {d}\n" ++
        "# HELP tensorfold:resident_mask Bitmask of resident TP ranks (0 when parked).\n" ++
        "# TYPE tensorfold:resident_mask gauge\ntensorfold:resident_mask {d}\n",
        .{ parked, mask },
    );
}
```

Then call it at the end of `metrics()` / `scrape()` in `zig/src/server/status_routes.zig`:
```zig
@import("rank_park.zig").writeMetrics(srv, &out.writer) catch return;
```
Also include `"parked": true|false` and the masked `resident_mask` (`0` when parked, never `4294967292`) in `GET /admin/resident` and `POST /admin/park`.

## 3. Critical TensorFold Unpark Gotchas

1. **Boot Arena (`TF_DSV41_ARENA=pack`)**: If the recipe enables a packed boot arena, `cuda.DeviceBuffer.alloc` sub-allocates from a single GPU mapping during boot. Calling `buf.free()` on shed will NOT free RAM unless either `TF_DSV41_ARENA=0` when parking is enabled, OR `shed()` explicitly tears down and frees the boot arena and restores without it.
2. **Stale GPU Pointers Across Shed/Restore**:
   - **DeepSeek**: Reset `x3gm` prefill pointer-table ready flag on unpark so tables rebuild against new `m.weights` pointers.
   - **Qwen4 / DFlash2**: Read `e.engine.model().table_w` dynamically instead of caching the embedding pointer at init, and preserve `self.parts.on` across shed/restore.
3. **Mixed Quant / Upload Transforms vs. `.tfrank`**:
   - If upstream adds an opt-in upload-time quantization flag (e.g. `TF_DSV41_ENGRAM_WKV_FP8`), guard it off when loading BF16 `.tfrank` slabs (`const engram_wkv_fp8 = rp_env == null and ...`) unless `.tfrank` also stores FP8 slabs.
4. **Docker Build Speed**:
   - Use BuildKit (`DOCKER_BUILDKIT=1`) with `--mount=type=cache` for `/root/.cache/zig` and `.zig-cache`, and `-j$(nproc)` (`ARG BUILD_JOBS=0`).
   - Place `COPY patches-upstream` *after* fetching `xgrammar` / building codecs so patch edits rebuild in ~30–60s instead of 15+ minutes.

## 4. Rebasing When Merging Upstream Commits

1. Back up custom patches (`rank-pack`, `rank-park`, `parallel-aot`) before `git merge --no-commit upstream/main`.
2. Let upstream claim lower patch numbers (`0001..0NNN`), renumber custom patches to `0(NNN+1)..` (e.g. `0136`–`0138`).
3. Reapply custom patches onto a clean TensorFold tree with upstream `0001..0NNN` applied, fix any rejects, re-export diffs, verify clean-room apply + Zig compile + Linux script unit tests.
