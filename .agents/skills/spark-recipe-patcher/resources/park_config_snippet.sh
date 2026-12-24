# ---------------------------------------------------------------- park / peer-park defaults
# Copy into scripts/config.sh (after sourcing scripts/local.sh and ./.env).
# Replace <RECIPE_HOLDER> with the short lowercase recipe name (e.g. deepseek, glm, qwen4, nemochonk).
#
# - TF_PARK_BOOT=0 (default): load weights on boot; POST /admin/park sheds them while keeping HTTP up.
# - TF_PARK_BOOT=1: boot parked in seconds (0 GiB GPU); first request or POST /admin/unpark loads weights.
# - TF_PARK_TOKEN: Bearer secret for /admin/* routes. An explicit token (env, scripts/local.sh, or .env)
#   is preserved; otherwise a start mints a fresh random 24-byte hex token automatically.

export TF_PARK_BOOT="${TF_PARK_BOOT:-0}"
export TF_PARK_AUTO="${TF_PARK_AUTO:-1}"
export TF_PARK_HOLDER="${TF_PARK_HOLDER:-<RECIPE_HOLDER>}"
export TF_PARK_NODES="${TF_PARK_NODES:-spark-sgta,spark-s0}"
# For TP2 recipes only, also export:
# export TF_PARK_RANK_NODES="${TF_PARK_RANK_NODES:-0=spark-sgta,1=spark-s0}"
export TF_PARK_PEERS="${TF_PARK_PEERS:-}"
export TF_PARK_TOKEN="${TF_PARK_TOKEN:-}"
export TF_PARK_WAIT_S="${TF_PARK_WAIT_S:-3600}"

TF_PARK_TOKEN_AUTO=0
if [[ -z "${TF_PARK_TOKEN//[[:space:]]/}" ]]; then
  TF_PARK_TOKEN=$(od -An -N24 -tx1 /dev/urandom | tr -d '[:space:]')
  export TF_PARK_TOKEN
  TF_PARK_TOKEN_AUTO=1
fi

# Optional EXIT trap helper in start.sh so standalone users see an auto-minted token,
# while shared-cluster runs (with TF_PARK_TOKEN set via local.sh/.env) never print secrets.
show_park_token_if_auto() {
  if [[ "${TF_PARK_TOKEN_AUTO:-0}" == "1" && -n "${TF_PARK_TOKEN:-}" ]]; then
    printf '[start.sh] auto-minted TF_PARK_TOKEN=%s (set TF_PARK_TOKEN in scripts/local.sh to share with peers)\n' "$TF_PARK_TOKEN"
  fi
}
