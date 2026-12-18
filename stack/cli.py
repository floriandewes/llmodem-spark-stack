"""Command-line interface for llmodem-spark-stack."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from . import __version__
from .config import (
    MODEL_ORDER,
    MODEL_SPECS,
    VALID_GLM_DRAFTERS,
    StackConfig,
    detect_host_ip,
    load_config,
    save_config,
)
from .recipes import apply_configs
from .runner import (
    doctor,
    ensure_submodules,
    install_llmodem,
    prepare_models,
    render_systemd_unit,
    start_llmodem_daemon,
    start_models,
    stop_llmodem_daemon,
    stop_models,
)
from .status import park_model, probe_llmodem, probe_model, unpark_model


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _parse_models_csv(raw: str) -> list[str]:
    items = [part.strip().lower() for part in raw.split(",") if part.strip()]
    return items


def _prompt(question: str, default: str) -> str:
    suffix = f" [{default}]" if default else ""
    try:
        answer = input(f"{question}{suffix}: ").strip()
    except EOFError:
        return default
    return answer if answer else default


def _prompt_bool(question: str, default: bool) -> bool:
    hint = "Y/n" if default else "y/N"
    try:
        answer = input(f"{question} [{hint}]: ").strip().lower()
    except EOFError:
        return default
    if not answer:
        return default
    return answer in ("y", "yes", "1", "true")


def _build_config_from_args(
    args: argparse.Namespace,
    existing: StackConfig | None,
    *,
    interactive: bool,
) -> StackConfig:
    cfg = StackConfig.from_dict(existing.to_dict()) if existing else StackConfig()

    if interactive:
        print("\n=== llmodem-spark-stack setup ===\n")
        cfg.head_ip = _prompt("Head Spark LAN IP address", cfg.head_ip or detect_host_ip())
        cfg.head_node = _prompt("Head Spark node name", cfg.head_node)
        cfg.worker = _prompt(
            "Worker Spark SSH target for 2x Spark (e.g. fd@10.100.1.102, empty for 1x Spark)",
            cfg.worker,
        )
        if cfg.worker:
            cfg.worker_node = _prompt("Worker Spark node name", cfg.worker_node)
            default_models = ",".join(cfg.models if existing else MODEL_ORDER)
        else:
            default_models = "qwen4"

        raw_models = _prompt(
            f"Models to install ({','.join(MODEL_ORDER)})",
            default_models,
        )
        cfg.models = _parse_models_csv(raw_models)

        default_active = cfg.active_model if cfg.active_model in cfg.models else (
            "qwen4" if "qwen4" in cfg.models else cfg.models[0]
        )
        cfg.active_model = _prompt(
            f"Model to boot resident (others boot parked; options: {','.join(cfg.models)})",
            default_active,
        )
        cfg.hf_cache = _prompt("Hugging Face cache directory", cfg.hf_cache)
        cfg.cache_dir = _prompt(
            "Optional fast NVMe directory for .tfrank packs (empty = beside model weights)",
            cfg.cache_dir,
        )
        if "glm" in cfg.models:
            cfg.glm_drafter = _prompt(
                "GLM drafter (mtp=commercial-safe MIT, dflash2=non-commercial CC BY-NC-ND, none)",
                cfg.glm_drafter,
            )
        cfg.llmodem_enabled = _prompt_bool("Install and configure llmodem unified router?", cfg.llmodem_enabled)
        return cfg

    # Non-interactive / explicit flags
    if getattr(args, "head_ip", None):
        cfg.head_ip = args.head_ip
    if getattr(args, "head_node", None):
        cfg.head_node = args.head_node
    if getattr(args, "worker", None) is not None:
        cfg.worker = args.worker
    if getattr(args, "worker_node", None):
        cfg.worker_node = args.worker_node

    if getattr(args, "models", None):
        cfg.models = _parse_models_csv(args.models)
    elif not existing:
        cfg.models = list(MODEL_ORDER) if cfg.worker else ["qwen4"]

    if getattr(args, "active_model", None):
        cfg.active_model = args.active_model.strip().lower()
    elif cfg.active_model not in cfg.models and cfg.models:
        cfg.active_model = "qwen4" if "qwen4" in cfg.models else cfg.models[0]

    if getattr(args, "hf_cache", None):
        cfg.hf_cache = args.hf_cache
    if getattr(args, "cache_dir", None) is not None:
        cfg.cache_dir = args.cache_dir
    if getattr(args, "no_rank_pack", False):
        cfg.rank_pack = False
    if getattr(args, "glm_drafter", None):
        cfg.glm_drafter = args.glm_drafter
    if getattr(args, "glm_ablit", False):
        cfg.glm_ablit = True
    if getattr(args, "no_qwen_dflash", False):
        cfg.qwen_dflash = False
    if getattr(args, "no_llmodem", False):
        cfg.llmodem_enabled = False
    if getattr(args, "proxy_port", None):
        cfg.llmodem_proxy_port = int(args.proxy_port)
    if getattr(args, "web_port", None):
        cfg.llmodem_web_port = int(args.web_port)
    if getattr(args, "mgmt_port", None):
        cfg.llmodem_mgmt_port = int(args.mgmt_port)
    if getattr(args, "extra_peers", None):
        cfg.extra_peers = [p.strip() for p in args.extra_peers.split(",") if p.strip()]
    if getattr(args, "park_token_file", None):
        cfg.park_token_path = args.park_token_file

    return cfg


def _validate_or_die(cfg: StackConfig) -> None:
    errors, warnings = cfg.validate()
    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)


def _require_config(repo_root: Path) -> StackConfig:
    cfg = load_config(repo_root)
    if cfg is None:
        print(
            "ERROR: Stack is not configured yet. Run `./install.sh` or `./spark-stack configure` first.",
            file=sys.stderr,
        )
        sys.exit(1)
    return cfg


def _read_token(repo_root: Path, cfg: StackConfig) -> str:
    tok_path = cfg.resolved_token_path(repo_root)
    if tok_path.is_file():
        return tok_path.read_text(encoding="utf-8").strip()
    return os.environ.get("TF_PARK_TOKEN", "").strip()


def cmd_configure(args: argparse.Namespace) -> int:
    repo_root = _repo_root()
    existing = load_config(repo_root)
    has_flags = any(
        getattr(args, attr, None) not in (None, False)
        for attr in ("worker", "models", "head_ip", "active_model", "cache_dir", "yes")
    )
    interactive = sys.stdin.isatty() and not has_flags
    cfg = _build_config_from_args(args, existing, interactive=interactive)
    _validate_or_die(cfg)

    dry_run = bool(getattr(args, "dry_run", False))
    written = apply_configs(
        repo_root,
        cfg,
        explicit_token=getattr(args, "park_token", None),
        dry_run=dry_run,
    )
    if not dry_run:
        cfg_path = save_config(repo_root, cfg)
        print(f"Saved stack config: {cfg_path}")
    else:
        print("[dry-run] Would save stack config to .stack/stack.json")

    print("\nConfigured stack:")
    print(f"  Head Spark:   {cfg.head_node} ({cfg.head_ip})")
    print(f"  Worker Spark: {cfg.worker or '(single-Spark mode)'}")
    print(f"  Models:       {', '.join(cfg.models)} (resident at boot: {cfg.active_model})")
    print(f"  Park token:   {written['park_token']} (mode 0600; shared across all endpoints)")
    for k, path in written.items():
        if k == "park_token":
            continue
        print(f"  Config [{k}]: {path}")
    return 0


def cmd_install(args: argparse.Namespace) -> int:
    repo_root = _repo_root()
    dry_run = bool(args.dry_run)
    ensure_submodules(repo_root, dry_run=dry_run)

    rc = cmd_configure(args)
    if rc != 0:
        return rc

    cfg = load_config(repo_root)
    if cfg is None:
        # In dry-run before stack.json exists, reconstruct in-memory config
        cfg = _build_config_from_args(args, None, interactive=False)
        _validate_or_die(cfg)

    if cfg.llmodem_enabled:
        print("\n==> Installing llmodem into llmodem/.venv...")
        install_llmodem(repo_root, dry_run=dry_run)

    if not args.skip_prepare:
        prepare_models(repo_root, cfg, dry_run=dry_run)

    if not args.no_start:
        start_models(repo_root, cfg, dry_run=dry_run)
        start_llmodem_daemon(repo_root, cfg, dry_run=dry_run)

    print("\nInstallation complete!")
    if cfg.llmodem_enabled:
        print(f"  Unified OpenAI API: http://{cfg.head_ip}:{cfg.llmodem_proxy_port}/v1")
        print(f"  llmodem Web UI:     http://{cfg.head_ip}:{cfg.llmodem_web_port}/")
        print("  llmodem TUI:        ./spark-stack tui")
    print("  Live status:        ./status.sh")
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    repo_root = _repo_root()
    cfg = _require_config(repo_root)
    models = _parse_models_csv(args.models) if args.models else None
    prepare_models(repo_root, cfg, models=models, dry_run=bool(args.dry_run))
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    repo_root = _repo_root()
    cfg = _require_config(repo_root)
    models = _parse_models_csv(args.models) if args.models else None
    if not args.llmodem_only:
        start_models(
            repo_root,
            cfg,
            models=models,
            restart=bool(args.restart),
            dry_run=bool(args.dry_run),
        )
    if not args.models_only:
        start_llmodem_daemon(repo_root, cfg, dry_run=bool(args.dry_run))
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    repo_root = _repo_root()
    cfg = _require_config(repo_root)
    models = _parse_models_csv(args.models) if args.models else None
    if not args.models_only:
        stop_llmodem_daemon(repo_root, dry_run=bool(args.dry_run))
    if not args.llmodem_only:
        stop_models(repo_root, cfg, models=models, dry_run=bool(args.dry_run))
    return 0


def cmd_restart(args: argparse.Namespace) -> int:
    args.restart = True
    cmd_stop(args)
    return cmd_start(args)


def cmd_status(_args: argparse.Namespace) -> int:
    repo_root = _repo_root()
    cfg = _require_config(repo_root)
    token = _read_token(repo_root, cfg)

    print(f"llmodem-spark-stack v{__version__}  (head={cfg.head_node} {cfg.head_ip}, worker={cfg.worker or 'none'})")
    print("-" * 86)
    print(f"{'MODEL':<10} {'ENDPOINT':<26} {'STATE':<10} {'MASK':<8} {'SERVED MODEL / DETAIL'}")
    print("-" * 86)
    for m in cfg.models:
        st = probe_model(cfg, m, token)
        mask_str = "-" if st.resident_mask is None else str(st.resident_mask)
        extra = ", ".join(st.models) if st.models else st.detail
        print(f"{m:<10} {st.url:<26} {st.park_state:<10} {mask_str:<8} {extra}")

    print("-" * 86)
    if cfg.llmodem_enabled:
        ok, info = probe_llmodem(cfg)
        if ok:
            print(
                f"llmodem:   UP  proxy=http://{cfg.head_ip}:{cfg.llmodem_proxy_port}/v1  "
                f"web=http://{cfg.head_ip}:{cfg.llmodem_web_port}/"
            )
        else:
            print(f"llmodem:   DOWN ({info})")
    return 0


def cmd_park(args: argparse.Namespace) -> int:
    repo_root = _repo_root()
    cfg = _require_config(repo_root)
    token = _read_token(repo_root, cfg)
    targets = list(cfg.models) if args.target == "all" else [args.target]
    rc = 0
    for m in targets:
        if m not in cfg.models:
            print(f"ERROR: model {m!r} is not enabled in this stack.", file=sys.stderr)
            return 2
        ok, msg = park_model(cfg, m, token)
        print(msg)
        if not ok:
            rc = 1
    return rc


def cmd_unpark(args: argparse.Namespace) -> int:
    repo_root = _repo_root()
    cfg = _require_config(repo_root)
    token = _read_token(repo_root, cfg)
    m = args.model
    if m not in cfg.models:
        print(f"ERROR: model {m!r} is not enabled in this stack.", file=sys.stderr)
        return 2
    ok, msg = unpark_model(cfg, m, token)
    print(msg)
    return 0 if ok else 1


def cmd_tui(_args: argparse.Namespace) -> int:
    repo_root = _repo_root()
    tui_bin = repo_root / "llmodem" / ".venv" / "bin" / "llmodem"
    if not tui_bin.is_file():
        print("ERROR: llmodem venv not installed. Run `./install.sh` first.", file=sys.stderr)
        return 1
    return subprocess.call([str(tui_bin), "tui"], cwd=repo_root / "llmodem")


def cmd_doctor(_args: argparse.Namespace) -> int:
    repo_root = _repo_root()
    cfg = load_config(repo_root)
    checks = doctor(repo_root, cfg)
    all_ok = True
    for name, ok, detail in checks:
        mark = "OK  " if ok else "WARN"
        if not ok and name not in ("nvidia-smi", "llmodem venv"):
            all_ok = False
        print(f"[{mark}] {name:<28} {detail}")
    return 0 if all_ok else 1


def cmd_systemd(args: argparse.Namespace) -> int:
    repo_root = _repo_root()
    unit = render_systemd_unit(repo_root, user=args.user)
    if args.install:
        target = Path("/etc/systemd/system/llmodem-spark-stack.service")
        target.write_text(unit, encoding="utf-8")
        print(f"Wrote {target}")
        print("Enable with: sudo systemctl daemon-reload && sudo systemctl enable --now llmodem-spark-stack.service")
    else:
        print(unit)
    return 0


def _add_config_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--head-ip", help="Head Spark LAN IP address (auto-detected if omitted)")
    p.add_argument("--head-node", help="Head Spark node name for park mesh")
    p.add_argument("--worker", help="Worker Spark SSH target for 2x Spark (e.g. fd@10.100.1.102)")
    p.add_argument("--worker-node", help="Worker Spark node name for park mesh")
    p.add_argument(
        "--models",
        help=f"Comma-separated models to enable ({','.join(MODEL_ORDER)}). Defaults to all 3 with --worker, else qwen4.",
    )
    p.add_argument(
        "--active-model",
        help="Single model to boot resident (others boot parked with TF_PARK_BOOT=1).",
    )
    p.add_argument("--hf-cache", help="Hugging Face cache directory (default: $HOME/models/hf)")
    p.add_argument(
        "--cache-dir",
        help="Optional fast internal NVMe directory for .tfrank packs (default: beside model weights)",
    )
    p.add_argument("--no-rank-pack", action="store_true", help="Disable .tfrank fast slab loader")
    p.add_argument(
        "--glm-drafter",
        choices=VALID_GLM_DRAFTERS,
        help="GLM drafter: mtp (default, MIT commercial-safe), dflash2 (Inco AI CC BY-NC-ND 4.0), none",
    )
    p.add_argument("--glm-ablit", action="store_true", help="Use gated GLM Ablit weights (requires HF_TOKEN)")
    p.add_argument("--no-qwen-dflash", action="store_true", help="Disable Qwen4 Apache-2.0 DFlash2 drafter")
    p.add_argument("--no-llmodem", action="store_true", help="Do not install/configure llmodem")
    p.add_argument("--proxy-port", type=int, help="llmodem unified OpenAI proxy port (default: 8000)")
    p.add_argument("--web-port", type=int, help="llmodem web UI port (default: 8080)")
    p.add_argument("--mgmt-port", type=int, help="llmodem management API port (default: 8765)")
    p.add_argument("--extra-peers", help="Comma-separated additional park peer base URLs")
    p.add_argument("--park-token", help="Explicit shared TF_PARK_TOKEN (auto-generated 24-byte hex if omitted)")
    p.add_argument("--park-token-file", help="Path to shared park token file (default: .stack/park.token)")
    p.add_argument("-y", "--yes", action="store_true", help="Non-interactive mode using defaults/flags")
    p.add_argument("--dry-run", action="store_true", help="Print actions without modifying files or starting services")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spark-stack",
        description="One-click installer and lifecycle manager for DeepSeek, GLM, Qwen4, and llmodem on DGX Spark.",
    )
    parser.add_argument("--version", action="version", version=f"llmodem-spark-stack {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inst = sub.add_parser("install", help="Configure, install llmodem, prepare models, and start the stack")
    _add_config_flags(p_inst)
    p_inst.add_argument("--skip-prepare", action="store_true", help="Skip downloading weights / building images")
    p_inst.add_argument("--no-start", action="store_true", help="Configure & install without starting containers")
    p_inst.set_defaults(func=cmd_install)

    p_cfg = sub.add_parser("configure", help="Generate/update recipe configs, shared park token, and llmodem/config.json")
    _add_config_flags(p_cfg)
    p_cfg.set_defaults(func=cmd_configure)

    p_prep = sub.add_parser("prepare", help="Download model weights, build Docker images, and pack .tfrank slabs")
    p_prep.add_argument("--models", help="Comma-separated subset of models to prepare")
    p_prep.add_argument("--dry-run", action="store_true")
    p_prep.set_defaults(func=cmd_prepare)

    for name, fn, help_txt in (
        ("start", cmd_start, "Start active model resident, sibling models parked, and llmodem daemon"),
        ("stop", cmd_stop, "Stop llmodem daemon and all model containers"),
        ("restart", cmd_restart, "Restart llmodem daemon and model containers"),
    ):
        p = sub.add_parser(name, help=help_txt)
        p.add_argument("--models", help="Comma-separated subset of models")
        p.add_argument("--models-only", action="store_true", help="Skip llmodem daemon")
        p.add_argument("--llmodem-only", action="store_true", help="Skip model containers")
        p.add_argument("--restart", action="store_true", help="Pass restart to recipe start.sh")
        p.add_argument("--dry-run", action="store_true")
        p.set_defaults(func=fn)

    p_st = sub.add_parser("status", help="Show live active/parked status for all models and llmodem")
    p_st.set_defaults(func=cmd_status)

    p_park = sub.add_parser("park", help="Park one model or 'all'")
    p_park.add_argument("target", help="Model key (glm, deepseek, qwen4) or 'all'")
    p_park.set_defaults(func=cmd_park)

    p_unpark = sub.add_parser("unpark", help="Unpark a model (automatically parks active sibling models first)")
    p_unpark.add_argument("model", choices=MODEL_ORDER)
    p_unpark.set_defaults(func=cmd_unpark)

    p_tui = sub.add_parser("tui", help="Open the llmodem Textual TUI")
    p_tui.set_defaults(func=cmd_tui)

    p_doc = sub.add_parser("doctor", help="Check Docker, GPU, SSH, disk space, submodules, and venv")
    p_doc.set_defaults(func=cmd_doctor)

    p_sys = sub.add_parser("systemd", help="Print or install a systemd unit for clean sequential boot")
    p_sys.add_argument("--user", help="Linux user to run the service as (default: current user)")
    p_sys.add_argument("--install", action="store_true", help="Write directly to /etc/systemd/system/llmodem-spark-stack.service")
    p_sys.set_defaults(func=cmd_systemd)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
