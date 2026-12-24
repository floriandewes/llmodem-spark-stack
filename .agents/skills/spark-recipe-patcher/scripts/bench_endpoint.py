#!/usr/bin/env python3
"""Standard OpenAI-compatible decode, concurrency, prefill, and needle recall benchmark for DGX Spark endpoints.

Uses Python 3.9+ stdlib only. Supports SSE streaming to measure accurate TTFT and
decode tok/s separately, plus uncached long-context prefill + needle-in-a-haystack
verification across configurable prompt sizes.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from typing import Any


DECODE_PROMPT = (
    "Write a self-contained Python module implementing an LRU cache with TTL expiry, "
    "thread safety, hit/miss statistics, and a short usage example. Output clean code."
)

HAYSTACK_SENTENCE = (
    "The telemetry daemon periodically inspects thermal zones, PCIe link widths, "
    "memory bandwidth counters, and scheduler queue depths across the compute cluster. "
)


def _post_stream(
    url: str,
    payload: dict[str, Any],
    api_key: str | None,
    timeout: float,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")

    t0 = time.monotonic()
    first_token_t: float | None = None
    chunks = 0
    text_parts: list[str] = []
    usage: dict[str, Any] | None = None
    timings: dict[str, Any] | None = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                evt = json.loads(body)
            except ValueError:
                continue
            if isinstance(evt.get("usage"), dict):
                usage = evt["usage"]
            if isinstance(evt.get("timings"), dict):
                timings = evt["timings"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if first_token_t is None:
                        first_token_t = time.monotonic()
                    chunks += 1
                    text_parts.append(piece)

    t_end = time.monotonic()
    total_s = max(t_end - t0, 1e-6)
    ttft_s = max((first_token_t - t0) if first_token_t is not None else total_s, 1e-6)
    gen_s = max(t_end - (first_token_t if first_token_t is not None else t0), 1e-6)

    prompt_tokens = int((usage or {}).get("prompt_tokens") or 0)
    completion_tokens = int((usage or {}).get("completion_tokens") or chunks)
    decode_tps = completion_tokens / gen_s if completion_tokens > 0 else 0.0
    prefill_tps = prompt_tokens / ttft_s if prompt_tokens > 0 else 0.0

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": ttft_s,
        "gen_s": gen_s,
        "total_s": total_s,
        "decode_tps": decode_tps,
        "prefill_tps": prefill_tps,
        "text": "".join(text_parts),
        "timings": timings,
    }


def _make_payload(
    model: str,
    prompt: str,
    max_tokens: int,
    reasoning_effort: str | None,
    stream: bool = True,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    return payload


def run_decode_sweep(
    url: str,
    model: str,
    api_key: str | None,
    concurrencies: list[int],
    max_tokens: int,
    reasoning_effort: str | None,
    timeout: float,
) -> None:
    print(f"\n=== Decode Concurrency Sweep (max_tokens={max_tokens}) ===")
    print(f"{'Conc':>4} | {'Avg TTFT (ms)':>13} | {'Per-Stream tok/s':>16} | {'Total tok/s':>11} | {'Tokens':>7} | {'Wall (s)':>8}")
    print("-" * 74)

    for conc in concurrencies:
        run_id = uuid.uuid4().hex[:8]
        prompts = [f"[bench-{run_id}-s{i}] {DECODE_PROMPT}" for i in range(conc)]
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [
                pool.submit(
                    _post_stream,
                    url,
                    _make_payload(model, p, max_tokens, reasoning_effort, stream=True),
                    api_key,
                    timeout,
                )
                for p in prompts
            ]
            results = [f.result() for f in futs]
        wall_s = max(time.monotonic() - t0, 1e-6)
        avg_ttft_ms = 1000.0 * sum(r["ttft_s"] for r in results) / len(results)
        avg_stream_tps = sum(r["decode_tps"] for r in results) / len(results)
        total_tokens = sum(r["completion_tokens"] for r in results)
        agg_tps = total_tokens / wall_s
        print(
            f"{conc:>4} | {avg_ttft_ms:>13.1f} | {avg_stream_tps:>16.1f} | {agg_tps:>11.1f} | {total_tokens:>7} | {wall_s:>8.2f}"
        )


def _build_needle_prompt(target_k: int) -> tuple[str, str]:
    needle = f"SPARK-{uuid.uuid4().hex[:8].upper()}"
    salt = f"RUN-ID-{uuid.uuid4().hex}\n"
    # Approximate ~4.0 chars per token for English prose (calibrated slightly conservative)
    target_chars = target_k * 1024 * 4
    half_chars = max(target_chars // 2, 1024)
    reps = max(1, half_chars // len(HAYSTACK_SENTENCE))
    block_a = (HAYSTACK_SENTENCE * reps)[:half_chars]
    block_b = (HAYSTACK_SENTENCE * reps)[:half_chars]
    prompt = (
        f"{salt}"
        f"Read the following log archive carefully and locate the hidden verification code.\n\n"
        f"{block_a}\n"
        f"IMPORTANT VERIFICATION RECORD: The secret passkey for this session is {needle}. Remember it exactly.\n"
        f"{block_b}\n\n"
        f"Question: What is the exact secret passkey (format SPARK-XXXXXXXX)? Reply with ONLY the passkey."
    )
    return prompt, needle


def run_prefill_needle(
    url: str,
    model: str,
    api_key: str | None,
    prefill_ks: list[int],
    reasoning_effort: str | None,
    timeout: float,
) -> None:
    print("\n=== Uncached Prefill + Needle-in-a-Haystack Recall ===")
    print(f"{'Target':>6} | {'Prompt Toks':>11} | {'TTFT (s)':>8} | {'Prefill tok/s':>13} | {'Needle':>6}")
    print("-" * 58)

    for k in prefill_ks:
        prompt, needle = _build_needle_prompt(k)
        payload = _make_payload(model, prompt, max_tokens=64, reasoning_effort=reasoning_effort, stream=True)
        try:
            res = _post_stream(url, payload, api_key, timeout)
            passed = needle in res["text"]
            status = "PASS" if passed else "FAIL"
            ptoks = res["prompt_tokens"] or (k * 1024)
            ptps = ptoks / res["ttft_s"]
            print(f"{f'{k}K':>6} | {ptoks:>11} | {res['ttft_s']:>8.2f} | {ptps:>13.1f} | {status:>6}")
        except urllib.error.HTTPError as exc:
            err = exc.read().decode("utf-8", errors="replace")[:120].replace("\n", " ")
            print(f"{f'{k}K':>6} | {'ERR':>11} | {'-':>8} | {'-':>13} | HTTP {exc.code}: {err}")
        except Exception as exc:
            print(f"{f'{k}K':>6} | {'ERR':>11} | {'-':>8} | {'-':>13} | {exc}")


def _parse_int_csv(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark an OpenAI-compatible DGX Spark LLM endpoint.")
    ap.add_argument("--url", default="http://127.0.0.1:8892/v1/chat/completions", help="Chat completions endpoint URL")
    ap.add_argument("--model", required=True, help="Served model name")
    ap.add_argument("--api-key", default=None, help="Optional Bearer API key")
    ap.add_argument("--concurrencies", default="1,2,4,8", help="Comma-separated decode concurrencies (default: 1,2,4,8)")
    ap.add_argument("--decode-tokens", type=int, default=256, help="Max tokens per decode stream (default: 256)")
    ap.add_argument("--prefill-ks", default="4,8,16,32,64,128", help="Comma-separated prefill sizes in K tokens (default: 4,8,16,32,64,128)")
    ap.add_argument("--reasoning-effort", default=None, help="Optional reasoning_effort value (e.g. low, medium, high)")
    ap.add_argument("--timeout", type=float, default=900.0, help="Per-request HTTP timeout in seconds (default: 900)")
    ap.add_argument("--skip-decode", action="store_true", help="Skip decode concurrency sweep")
    ap.add_argument("--skip-prefill", action="store_true", help="Skip prefill + needle sweep")
    args = ap.parse_args()

    print(f"Endpoint: {args.url}")
    print(f"Model:    {args.model}")

    # Warmup (excluded from measurements)
    print("Warming up endpoint...", flush=True)
    warm = _post_stream(
        args.url,
        _make_payload(args.model, "Reply with OK.", max_tokens=16, reasoning_effort=args.reasoning_effort, stream=True),
        args.api_key,
        args.timeout,
    )
    print(f"Warmup OK (TTFT {warm['ttft_s']*1000:.0f} ms, {warm['completion_tokens']} tok)")

    if not args.skip_decode:
        concurrencies = _parse_int_csv(args.concurrencies)
        if concurrencies:
            run_decode_sweep(
                args.url,
                args.model,
                args.api_key,
                concurrencies,
                args.decode_tokens,
                args.reasoning_effort,
                args.timeout,
            )

    if not args.skip_prefill:
        prefill_ks = _parse_int_csv(args.prefill_ks)
        if prefill_ks:
            run_prefill_needle(
                args.url,
                args.model,
                args.api_key,
                prefill_ks,
                args.reasoning_effort,
                args.timeout,
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
