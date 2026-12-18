#!/usr/bin/env bash
# One-click installer for llmodem-spark-stack (DeepSeek + GLM + Qwen4 + llmodem on DGX Spark).
# Examples:
#   ./install.sh                                          # interactive wizard
#   ./install.sh --worker fd@10.100.1.102                 # 2x DGX Spark (all 3 models + llmodem)
#   ./install.sh --yes                                    # 1x DGX Spark (Qwen4 + llmodem)
#   ./install.sh --worker fd@10.100.1.102 --dry-run       # preview actions without changing anything
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "$0" 2>/dev/null || python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$0")")" && pwd)"
cd "$ROOT"

if ! command -v python3 >/dev/null 2>&1; then
  echo "ERROR: python3 (>= 3.11) is required." >&2
  exit 1
fi

exec python3 "$ROOT/spark-stack" install "$@"
