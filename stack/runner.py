"""Orchestration: doctor checks, submodule sync, llmodem venv, prepare, start/stop, systemd."""

from __future__ import annotations

import getpass
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable

from .config import MODEL_SPECS, StackConfig, default_state_dir
from .status import probe_llmodem


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    dry_run: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[str] | None:
    pretty = " ".join(cmd)
    where = f" (in {cwd})" if cwd else ""
    if dry_run:
        print(f"[dry-run] {pretty}{where}")
        return None
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.run(cmd, cwd=cwd, env=merged_env, check=check, text=True)


def ensure_submodules(repo_root: Path, *, dry_run: bool = False) -> None:
    expected = [
        repo_root / "llmodem" / "pyproject.toml",
        repo_root / "recipes" / "deepseek" / "start.sh",
        repo_root / "recipes" / "glm" / "start.sh",
        repo_root / "recipes" / "qwen4" / "start.sh",
    ]
    if all(p.is_file() for p in expected):
        return
    print("Initializing git submodules...")
    _run(
        ["git", "submodule", "update", "--init", "--recursive"],
        cwd=repo_root,
        dry_run=dry_run,
    )


def doctor(repo_root: Path, cfg: StackConfig | None) -> list[tuple[str, bool, str]]:
    """Run non-destructive environment checks and return [(name, ok, detail)]."""
    results: list[tuple[str, bool, str]] = []

    py_ok = sys.version_info >= (3, 11)
    results.append(
        (
            "python3 >= 3.11",
            py_ok,
            f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        )
    )

    for binary in ("git", "docker", "ssh", "curl"):
        path = shutil.which(binary)
        results.append((binary, path is not None, path or "not found in PATH"))

    hf_path = _find_hf_cli()
    results.append(("hf / huggingface-cli", hf_path is not None, hf_path or "not found (install huggingface_hub)"))

    nv = shutil.which("nvidia-smi")
    if nv:
        proc = subprocess.run(
            [nv, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        detail = proc.stdout.strip().splitlines()[0] if proc.returncode == 0 and proc.stdout.strip() else "detected"
        results.append(("nvidia-smi", proc.returncode == 0, detail))
    else:
        results.append(("nvidia-smi", False, "not found (OK on gateway/dev machine, required on DGX Spark)"))

    submodules = {
        "llmodem": repo_root / "llmodem" / "pyproject.toml",
        "recipes/deepseek": repo_root / "recipes" / "deepseek" / "start.sh",
        "recipes/glm": repo_root / "recipes" / "glm" / "start.sh",
        "recipes/qwen4": repo_root / "recipes" / "qwen4" / "start.sh",
    }
    for name, marker in submodules.items():
        results.append((f"submodule {name}", marker.is_file(), "present" if marker.is_file() else "missing (run git submodule update --init)"))

    disk = shutil.disk_usage(repo_root)
    free_gib = disk.free / (1024**3)
    results.append(("disk free", free_gib >= 50, f"{free_gib:.1f} GiB free"))

    if cfg and cfg.worker:
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", cfg.worker, "hostname"],
            capture_output=True,
            text=True,
            check=False,
        )
        ok = proc.returncode == 0
        detail = proc.stdout.strip() if ok else (proc.stderr.strip() or f"exit {proc.returncode}")
        results.append((f"worker ssh ({cfg.worker})", ok, detail))

    venv_py = repo_root / "llmodem" / ".venv" / "bin" / "python"
    results.append(("llmodem venv", venv_py.is_file(), str(venv_py) if venv_py.is_file() else "not installed yet"))

    return results


def install_llmodem(repo_root: Path, *, dry_run: bool = False) -> Path:
    lm_dir = repo_root / "llmodem"
    venv_dir = lm_dir / ".venv"
    uv = shutil.which("uv")
    if uv:
        if not venv_dir.exists():
            _run([uv, "venv", str(venv_dir)], cwd=lm_dir, dry_run=dry_run)
        _run(
            [uv, "pip", "install", "--python", str(venv_dir / "bin" / "python"), "-e", "."],
            cwd=lm_dir,
            dry_run=dry_run,
        )
    else:
        if not venv_dir.exists():
            _run([sys.executable, "-m", "venv", str(venv_dir)], cwd=lm_dir, dry_run=dry_run)
        _run(
            [str(venv_dir / "bin" / "pip"), "install", "--upgrade", "pip"],
            cwd=lm_dir,
            dry_run=dry_run,
        )
        _run(
            [str(venv_dir / "bin" / "pip"), "install", "-e", "."],
            cwd=lm_dir,
            dry_run=dry_run,
        )
    return venv_dir


def _find_hf_cli() -> str | None:
    for candidate in ("hf", "huggingface-cli"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def _expand_path(expr: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(expr)))


def _download_hf_repo(
    repo_id: str,
    *,
    local_dir: Path | None = None,
    hf_home: Path | None = None,
    dry_run: bool = False,
) -> None:
    hf_bin = _find_hf_cli() or "hf"
    cmd = [hf_bin, "download", repo_id]
    if local_dir is not None:
        cmd.extend(["--local-dir", str(local_dir)])
    env: dict[str, str] = {"HF_HUB_DISABLE_XET": "1"}
    if hf_home is not None:
        env["HF_HOME"] = str(hf_home)
    if not dry_run and _find_hf_cli() is None:
        raise RuntimeError(
            f"Neither `hf` nor `huggingface-cli` found in PATH to download {repo_id}. "
            "Install huggingface_hub (`pip install -U huggingface_hub`) and re-run."
        )
    _run(cmd, env=env, dry_run=dry_run)


def prepare_models(
    repo_root: Path,
    cfg: StackConfig,
    *,
    models: Iterable[str] | None = None,
    dry_run: bool = False,
) -> None:
    targets = list(models) if models is not None else list(cfg.models)
    hf_root = _expand_path(cfg.hf_cache)
    for m in targets:
        recipe_dir = repo_root / MODEL_SPECS[m].recipe_relpath
        print(f"\n==> Preparing {m} ({MODEL_SPECS[m].label})...")
        if m == "deepseek":
            repo_id = (
                "Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw"
                if cfg.deepseek_derisked
                else "Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw"
            )
            model_dir = hf_root / repo_id.split("/", 1)[1]
            if dry_run or not (model_dir / "config.json").is_file():
                _download_hf_repo(repo_id, local_dir=model_dir, dry_run=dry_run)
            _run(["bash", "./scripts/prepare.sh"], cwd=recipe_dir, dry_run=dry_run)
        elif m == "glm":
            _run(["bash", "./scripts/prepare.sh"], cwd=recipe_dir, dry_run=dry_run)
        elif m == "qwen4":
            qwen_repo = "Qwen/Qwen4-35B-A3B-FP8"
            qwen_cache = hf_root / "hub" / f"models--{qwen_repo.replace('/', '--')}" / "snapshots"
            qwen_local = hf_root / qwen_repo.split("/", 1)[1] / "config.json"
            if dry_run or (not qwen_local.is_file() and not qwen_cache.is_dir()):
                _download_hf_repo(qwen_repo, hf_home=hf_root, dry_run=dry_run)
            if cfg.qwen_dflash:
                dflash_repo = "RadixArk/Qwen4-35B-A3B-Dflash2"
                dflash_cache = hf_root / "hub" / f"models--{dflash_repo.replace('/', '--')}" / "snapshots"
                if dry_run or not dflash_cache.is_dir():
                    _download_hf_repo(dflash_repo, hf_home=hf_root, dry_run=dry_run)
            # Build image if missing; start.sh will pack .tfrank automatically on first boot
            img_exists = False
            if not dry_run and shutil.which("docker"):
                chk = subprocess.run(
                    ["docker", "image", "inspect", "tensorfold:source"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                img_exists = chk.returncode == 0
            if not img_exists:
                _run(["bash", "./scripts/rebuild.sh"], cwd=recipe_dir, dry_run=dry_run)
            else:
                print("  Qwen4 image tensorfold:source already present.")


def _ordered_start_models(cfg: StackConfig, models: Iterable[str] | None) -> list[str]:
    selected = list(models) if models is not None else list(cfg.models)
    # Boot the active (resident) model FIRST, then boot remaining models parked (TF_PARK_BOOT=1)
    ordered: list[str] = []
    if cfg.active_model in selected:
        ordered.append(cfg.active_model)
    for m in selected:
        if m not in ordered:
            ordered.append(m)
    return ordered


def start_models(
    repo_root: Path,
    cfg: StackConfig,
    *,
    models: Iterable[str] | None = None,
    restart: bool = False,
    dry_run: bool = False,
) -> None:
    ordered = _ordered_start_models(cfg, models)
    for m in ordered:
        recipe_dir = repo_root / MODEL_SPECS[m].recipe_relpath
        boot_parked = "0" if m == cfg.active_model else "1"
        mode_label = "resident" if boot_parked == "0" else "parked (TF_PARK_BOOT=1)"
        print(f"\n==> Starting {m} [{mode_label}]...")
        cmd = ["bash", "./start.sh"]
        if restart:
            cmd.append("restart")
        _run(cmd, cwd=recipe_dir, env={"TF_PARK_BOOT": boot_parked}, dry_run=dry_run)


def stop_models(
    repo_root: Path,
    cfg: StackConfig,
    *,
    models: Iterable[str] | None = None,
    dry_run: bool = False,
) -> None:
    targets = list(models) if models is not None else list(cfg.models)
    for m in targets:
        recipe_dir = repo_root / MODEL_SPECS[m].recipe_relpath
        print(f"==> Stopping {m}...")
        _run(["bash", "./stop.sh"], cwd=recipe_dir, dry_run=dry_run, check=False)


def _llmodem_pid_file(repo_root: Path) -> Path:
    return default_state_dir(repo_root) / "llmodem-daemon.pid"


def _llmodem_log_file(repo_root: Path) -> Path:
    return default_state_dir(repo_root) / "llmodem-daemon.log"


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def start_llmodem_daemon(repo_root: Path, cfg: StackConfig, *, dry_run: bool = False) -> None:
    if not cfg.llmodem_enabled:
        return
    lm_dir = repo_root / "llmodem"
    venv_py = lm_dir / ".venv" / "bin" / "python"
    if not dry_run and not venv_py.is_file():
        install_llmodem(repo_root, dry_run=dry_run)

    # Check if already running
    if not dry_run:
        ok, _ = probe_llmodem(cfg)
        if ok:
            print(
                f"==> llmodem daemon already running (proxy http://{cfg.head_ip}:{cfg.llmodem_proxy_port}/v1)"
            )
            return

    pid_path = _llmodem_pid_file(repo_root)
    log_path = _llmodem_log_file(repo_root)
    cmd = [str(venv_py), "-m", "llmodem", "daemon"]
    if dry_run:
        print(f"[dry-run] start background: {' '.join(cmd)} (in {lm_dir}, log {log_path})")
        return

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=lm_dir,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pid_path.write_text(f"{proc.pid}\n", encoding="utf-8")

    # Wait briefly for management API to answer
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        ok, _ = probe_llmodem(cfg)
        if ok:
            print(
                f"==> llmodem daemon started (pid {proc.pid}):\n"
                f"    Proxy:  http://{cfg.head_ip}:{cfg.llmodem_proxy_port}/v1\n"
                f"    Web UI: http://{cfg.head_ip}:{cfg.llmodem_web_port}/\n"
                f"    Log:    {log_path}"
            )
            return
        if proc.poll() is not None:
            raise RuntimeError(
                f"llmodem daemon exited early (code {proc.returncode}); check {log_path}"
            )
        time.sleep(0.4)
    print(f"==> llmodem daemon launched (pid {proc.pid}); check {log_path} if not yet ready.")


def stop_llmodem_daemon(repo_root: Path, *, dry_run: bool = False) -> None:
    pids: set[int] = set()
    for candidate in (
        _llmodem_pid_file(repo_root),
        repo_root / "llmodem" / "llmodem-daemon.json",
    ):
        if not candidate.is_file():
            continue
        try:
            text = candidate.read_text(encoding="utf-8").strip()
            if candidate.suffix == ".json":
                pid = int(json.loads(text).get("pid", 0))
            else:
                pid = int(text)
            if pid > 0:
                pids.add(pid)
        except (ValueError, json.JSONDecodeError, OSError):
            pass

    if not pids:
        if dry_run:
            print("[dry-run] stop llmodem daemon (no pid file found)")
        return

    for pid in pids:
        if dry_run:
            print(f"[dry-run] SIGTERM llmodem daemon pid {pid}")
            continue
        if _pid_alive(pid):
            print(f"==> Stopping llmodem daemon (pid {pid})...")
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and _pid_alive(pid):
                time.sleep(0.2)
            if _pid_alive(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
    if not dry_run:
        try:
            _llmodem_pid_file(repo_root).unlink()
        except FileNotFoundError:
            pass


def render_systemd_unit(repo_root: Path, user: str | None = None) -> str:
    run_user = user or getpass.getuser()
    root_str = str(repo_root.resolve())
    return (
        "[Unit]\n"
        "Description=llmodem-spark-stack (DGX Spark multi-model stack + llmodem router)\n"
        "After=network-online.target docker.service\n"
        "Wants=network-online.target\n"
        "Requires=docker.service\n\n"
        "[Service]\n"
        "Type=oneshot\n"
        "RemainAfterExit=yes\n"
        f"User={run_user}\n"
        f"WorkingDirectory={root_str}\n"
        f"ExecStart={root_str}/start.sh\n"
        f"ExecStop={root_str}/stop.sh\n"
        "TimeoutStartSec=0\n"
        "TimeoutStopSec=120\n\n"
        "[Install]\n"
        "WantedBy=multi-user.target\n"
    )
