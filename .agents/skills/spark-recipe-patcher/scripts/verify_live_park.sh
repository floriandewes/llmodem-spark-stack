#!/usr/bin/env bash
# Live end-to-end park / unpark / peer-parking / memory-reclaim verifier for DGX Spark endpoints.
# Never echoes or prints TF_PARK_TOKEN.

set -euo pipefail

HOST="127.0.0.1"
PORT=""
MODEL=""
PEER_PORT=""
PEER_MODEL=""
TOKEN_FILE="${HOME}/projects/.park-token"
NODES="spark-sgta,spark-s0"
TIMEOUT_S="600"

usage() {
  cat <<'EOF'
Usage: verify_live_park.sh --port <PORT> --model <SERVED_NAME> [options]

Options:
  --host <HOST>           Target host (default: 127.0.0.1)
  --port <PORT>           Target recipe HTTP port (required)
  --model <NAME>          Target served model name for /v1/chat/completions (required)
  --peer-port <PORT>      Optional sibling Spark recipe port for peer-park round-trip
  --peer-model <NAME>     Sibling served model name (required when --peer-port is set)
  --token-file <PATH>     File holding shared park token (default: ~/projects/.park-token;
                          falls back to TF_PARK_TOKEN env var if set)
  --nodes <CSV>           Comma-separated cluster nodes (default: spark-sgta,spark-s0)
  --timeout <SECONDS>     Timeout for wake/inference requests (default: 600)
  -h, --help              Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)       HOST="$2"; shift 2 ;;
    --port)       PORT="$2"; shift 2 ;;
    --model)      MODEL="$2"; shift 2 ;;
    --peer-port)  PEER_PORT="$2"; shift 2 ;;
    --peer-model) PEER_MODEL="$2"; shift 2 ;;
    --token-file) TOKEN_FILE="$2"; shift 2 ;;
    --nodes)      NODES="$2"; shift 2 ;;
    --timeout)    TIMEOUT_S="$2"; shift 2 ;;
    -h|--help)    usage; exit 0 ;;
    *)            printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$PORT" && -n "$MODEL" ]] || { usage >&2; exit 2; }
if [[ -n "$PEER_PORT" && -z "$PEER_MODEL" ]]; then
  printf 'ERROR: --peer-model is required when --peer-port is set\n' >&2
  exit 2
fi

TOKEN="${TF_PARK_TOKEN:-}"
if [[ -z "$TOKEN" && -f "$TOKEN_FILE" ]]; then
  TOKEN=$(tr -d '[:space:]' < "$TOKEN_FILE")
fi
AUTH=()
[[ -n "$TOKEN" ]] && AUTH=(-H "Authorization: Bearer $TOKEN")

BASE="http://${HOST}:${PORT}"
PEER_BASE=""
[[ -n "$PEER_PORT" ]] && PEER_BASE="http://${HOST}:${PEER_PORT}"

NODES_JSON=$(python3 -c 'import json,sys; print(json.dumps([x.strip() for x in sys.argv[1].split(",") if x.strip()]))' "$NODES")

log()  { printf '[verify-park] %s\n' "$*"; }
pass() { printf '[verify-park] PASS: %s\n' "$*"; }
fail() { printf '[verify-park] FAIL: %s\n' "$*" >&2; exit 1; }

mem_avail_gib() {
  if [[ -r /proc/meminfo ]]; then
    awk '/^MemAvailable:/ {printf "%.2f", $2/1048576}' /proc/meminfo
  else
    printf '0.00'
  fi
}

gpu_mem_summary() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader 2>/dev/null \
      | tr '\n' ';' | sed 's/;$//' || true
  fi
}

mask_is_parked() {
  local raw="${1:-1}"
  [[ "$raw" =~ ^[0-9]+$ ]] && (( (raw & 3) == 0 ))
}

check_metrics() {
  local url="$1" expect_parked="$2" label="$3"
  local body code
  body=$(mktemp)
  code=$(curl -sS -m 10 -o "$body" -w '%{http_code}' "$url/v1/metrics" || true)
  [[ "$code" == "200" ]] || { rm -f "$body"; fail "$label /v1/metrics returned HTTP $code"; }
  if ! grep -Eq "^tensorfold:parked ${expect_parked}(\.0+)?$" "$body"; then
    local got
    got=$(grep -E '^tensorfold:(parked|resident_mask)' "$body" || true)
    rm -f "$body"
    fail "$label /v1/metrics expected tensorfold:parked ${expect_parked}, got: ${got:-<missing>}"
  fi
  rm -f "$body"
  pass "$label /v1/metrics reports tensorfold:parked ${expect_parked}"
}

send_chat() {
  local url="$1" model="$2" label="$3"
  local body code payload t0 t1 elapsed content
  body=$(mktemp)
  payload=$(python3 -c 'import json,sys; print(json.dumps({"model":sys.argv[1],"messages":[{"role":"user","content":"Reply with the single word: PONG"}],"max_tokens":32,"temperature":0}))' "$model")
  t0=$(python3 -c 'import time; print(time.monotonic())')
  code=$(curl -sS -m "$TIMEOUT_S" -o "$body" -w '%{http_code}' \
    -X POST -H 'Content-Type: application/json' -d "$payload" \
    "$url/v1/chat/completions" || true)
  t1=$(python3 -c 'import time; print(time.monotonic())')
  elapsed=$(python3 -c 'import sys; print(f"{float(sys.argv[2])-float(sys.argv[1]):.2f}")' "$t0" "$t1")
  if [[ "$code" != "200" ]]; then
    local snippet
    snippet=$(head -c 300 "$body" 2>/dev/null || true)
    rm -f "$body"
    fail "$label chat completion failed (HTTP $code in ${elapsed}s): $snippet"
  fi
  content=$(python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
msg = d["choices"][0]["message"]
txt = (msg.get("content") or msg.get("reasoning_content") or "").strip()
print(txt[:80].replace("\n", " "))
' "$body" 2>/dev/null || true)
  rm -f "$body"
  [[ -n "$content" ]] || fail "$label chat completion returned empty content"
  pass "$label replied in ${elapsed}s: ${content}"
}

log "Target: $BASE ($MODEL)${PEER_BASE:+ | Peer: $PEER_BASE ($PEER_MODEL)}"

# 1. Auth check (when token is configured)
if [[ -n "$TOKEN" ]]; then
  code=$(curl -sS -m 5 -o /dev/null -w '%{http_code}' "$BASE/admin/resident" || true)
  [[ "$code" == "401" ]] || fail "unauthenticated GET /admin/resident returned HTTP $code (expected 401)"
  pass "unauthenticated GET /admin/resident rejected with 401"
fi

# 2. Ensure target is initially resident
body=$(mktemp)
code=$(curl -sS -m 10 -o "$body" -w '%{http_code}' "${AUTH[@]}" "$BASE/admin/resident" || true)
[[ "$code" == "200" ]] || { rm -f "$body"; fail "authorized GET /admin/resident returned HTTP $code"; }
init_mask=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(0 if d.get("parked") is True else d.get("resident_mask", 1))' "$body")
rm -f "$body"
if mask_is_parked "$init_mask"; then
  log "Target started parked; waking it first..."
  send_chat "$BASE" "$MODEL" "initial target wake"
fi
check_metrics "$BASE" 0 "target (active)"

# 3. Park target & measure latency + memory reclaim
mem_before=$(mem_avail_gib)
gpu_before=$(gpu_mem_summary)
log "Before park: MemAvailable=${mem_before} GiB | GPU apps: ${gpu_before:-none}"

body=$(mktemp)
t0=$(python3 -c 'import time; print(time.monotonic())')
code=$(curl -sS -m 180 -o "$body" -w '%{http_code}' -X POST "${AUTH[@]}" \
  -H 'Content-Type: application/json' \
  -d "{\"nodes\":${NODES_JSON},\"holder\":\"verify-live-park\"}" \
  "$BASE/admin/park" || true)
t1=$(python3 -c 'import time; print(time.monotonic())')
park_s=$(python3 -c 'import sys; print(f"{float(sys.argv[2])-float(sys.argv[1]):.2f}")' "$t0" "$t1")
[[ "$code" == "200" ]] || { err=$(cat "$body"); rm -f "$body"; fail "POST /admin/park returned HTTP $code: $err"; }
park_mask=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(0 if d.get("parked") is True else d.get("resident_mask", 1))' "$body")
rm -f "$body"
mask_is_parked "$park_mask" || fail "POST /admin/park left resident_mask=$park_mask"

sleep 1
mem_after=$(mem_avail_gib)
gpu_after=$(gpu_mem_summary)
mem_delta=$(python3 -c 'import sys; print(f"{float(sys.argv[2])-float(sys.argv[1]):+.2f}")' "$mem_before" "$mem_after")
pass "target parked in ${park_s}s (MemAvailable ${mem_before} -> ${mem_after} GiB, delta ${mem_delta} GiB)"
log "After park GPU apps: ${gpu_after:-none}"

# Verify parked HTTP surface
h_code=$(curl -sS -m 5 -o /dev/null -w '%{http_code}' "$BASE/health" || true)
[[ "$h_code" == "200" ]] || fail "parked GET /health returned HTTP $h_code (expected 200)"
pass "parked GET /health still returns 200"
check_metrics "$BASE" 1 "target (parked)"

# 4. Optional peer wake
if [[ -n "$PEER_BASE" ]]; then
  log "Waking peer $PEER_BASE ($PEER_MODEL)..."
  send_chat "$PEER_BASE" "$PEER_MODEL" "peer wake"
  check_metrics "$PEER_BASE" 0 "peer (active)"
fi

# 5. Request to parked target -> auto-parks peer & unparks target
log "Sending chat request to parked target $BASE ($MODEL)..."
send_chat "$BASE" "$MODEL" "target auto-unpark"
check_metrics "$BASE" 0 "target (post-unpark)"

if [[ -n "$PEER_BASE" ]]; then
  check_metrics "$PEER_BASE" 1 "peer (auto-parked by target)"
  body=$(mktemp)
  code=$(curl -sS -m 10 -o "$body" -w '%{http_code}' "${AUTH[@]}" "$PEER_BASE/admin/resident" || true)
  [[ "$code" == "200" ]] || { rm -f "$body"; fail "peer /admin/resident returned HTTP $code"; }
  pmask=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(0 if d.get("parked") is True else d.get("resident_mask", 1))' "$body")
  rm -f "$body"
  mask_is_parked "$pmask" || fail "peer was not parked after target wake (resident_mask=$pmask)"
  pass "peer confirmed parked via /admin/resident (mask=$pmask)"
fi

log "ALL CHECKS PASSED."
