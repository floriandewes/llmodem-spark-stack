"""Stack configuration model, defaults, and shared park-token management."""

from __future__ import annotations

import json
import os
import secrets
import socket
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import __version__


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    served_name: str
    default_port: int
    holder: str
    requires_worker: bool
    recipe_relpath: str
    license_summary: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "glm": ModelSpec(
        key="glm",
        label="GLM-5.3-Flash (EXL3 4bpw, 2x DGX Spark)",
        served_name="GLM-5.3-Flash",
        default_port=8888,
        holder="glm",
        requires_worker=True,
        recipe_relpath="recipes/glm",
        license_summary="Apache-2.0 (recipe/quant) + MIT (base/MTP)",
    ),
    "deepseek": ModelSpec(
        key="deepseek",
        label="DeepSeek-V4.1-Flash-1214 (EXL3 2.9bpw, 2x DGX Spark)",
        served_name="DeepSeek-V4.1-Flash-1214-DERISKED",
        default_port=8890,
        holder="deepseek",
        requires_worker=True,
        recipe_relpath="recipes/deepseek",
        license_summary="Apache-2.0 (recipe) + MIT (weights/Engram)",
    ),
    "qwen4": ModelSpec(
        key="qwen4",
        label="Qwen4-35B-A3B-FP8 (1x DGX Spark)",
        served_name="Qwen4-35B-FP8",
        default_port=8891,
        holder="qwen",
        requires_worker=False,
        recipe_relpath="recipes/qwen4",
        license_summary="Apache-2.0 (recipe/weights/DFlash2)",
    ),
}

MODEL_ORDER: tuple[str, ...] = ("glm", "deepseek", "qwen4")
VALID_GLM_DRAFTERS: tuple[str, ...] = ("mtp", "dflash2", "none")


def detect_host_ip() -> str:
    """Best-effort detection of the primary non-loopback IPv4 address."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    finally:
        sock.close()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = str(info[4][0])
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    return "127.0.0.1"


def default_state_dir(repo_root: Path) -> Path:
    return repo_root / ".stack"


def default_config_path(repo_root: Path) -> Path:
    return default_state_dir(repo_root) / "stack.json"


def default_token_path(repo_root: Path) -> Path:
    return default_state_dir(repo_root) / "park.token"


def atomic_write_secret(path: Path, content: str, mode: int = 0o600) -> None:
    """Atomically write a file and restrict its POSIX permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    os.replace(tmp, path)
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def ensure_park_token(path: Path, explicit_token: str | None = None) -> str:
    """Load or mint the shared 24-byte hex park token (48 hex chars)."""
    if explicit_token is not None and explicit_token.strip():
        token = explicit_token.strip()
        atomic_write_secret(path, token + "\n", mode=0o600)
        return token
    if path.is_file():
        existing = path.read_text(encoding="utf-8").strip()
        if existing:
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
            return existing
    token = secrets.token_hex(24)
    atomic_write_secret(path, token + "\n", mode=0o600)
    return token


@dataclass
class StackConfig:
    version: str = __version__
    head_ip: str = field(default_factory=detect_host_ip)
    head_node: str = field(default_factory=lambda: socket.gethostname() or "spark-head")
    worker: str = ""
    worker_node: str = "spark-worker"
    models: list[str] = field(default_factory=lambda: ["qwen4"])
    active_model: str = "qwen4"
    ports: dict[str, int] = field(
        default_factory=lambda: {k: s.default_port for k, s in MODEL_SPECS.items()}
    )
    extra_peers: list[str] = field(default_factory=list)
    hf_cache: str = "$HOME/models/hf"
    cache_dir: str = ""
    rank_pack: bool = True
    # Commercial-safe defaults:
    # - GLM defaults to DRAFTER=mtp (MIT checkpoint MTP head) instead of dflash2 (Inco AI CC BY-NC-ND 4.0)
    # - GLM defaults to ABLIT=0 (published Apache-2.0/MIT weights)
    # - Qwen4 defaults to DFLASH=1 (RadixArk/Qwen4-35B-A3B-Dflash2, Apache-2.0)
    # - DeepSeek defaults to DERISKED=1 (MIT)
    glm_drafter: str = "mtp"
    glm_ablit: bool = False
    deepseek_derisked: bool = True
    qwen_dflash: bool = True
    llmodem_enabled: bool = True
    llmodem_proxy_host: str = "0.0.0.0"
    llmodem_proxy_port: int = 8000
    llmodem_mgmt_host: str = "127.0.0.1"
    llmodem_mgmt_port: int = 8765
    llmodem_web_host: str = "0.0.0.0"
    llmodem_web_port: int = 8080
    park_check_interval_s: float = 3.0
    park_token_path: str = ""

    def resolved_token_path(self, repo_root: Path) -> Path:
        if self.park_token_path:
            return Path(os.path.expanduser(self.park_token_path)).resolve()
        return default_token_path(repo_root)

    def park_nodes(self) -> list[str]:
        if self.worker:
            return [self.head_node, self.worker_node]
        return [self.head_node]

    def park_rank_nodes(self) -> str:
        if self.worker:
            return f"0={self.head_node},1={self.worker_node}"
        return f"0={self.head_node}"

    def endpoint_base_url(self, model_key: str) -> str:
        port = self.ports.get(model_key, MODEL_SPECS[model_key].default_port)
        return f"http://{self.head_ip}:{port}"

    def peer_urls_for(self, model_key: str) -> list[str]:
        peers: list[str] = []
        for other in self.models:
            if other == model_key:
                continue
            peers.append(self.endpoint_base_url(other))
        for extra in self.extra_peers:
            cleaned = extra.strip().rstrip("/")
            if cleaned and cleaned not in peers:
                peers.append(cleaned)
        return peers

    def validate(self) -> tuple[list[str], list[str]]:
        """Return (errors, warnings)."""
        errors: list[str] = []
        warnings: list[str] = []

        if not self.models:
            errors.append("At least one model must be selected.")

        seen_models: set[str] = set()
        used_ports: dict[int, str] = {}
        for m in self.models:
            if m not in MODEL_SPECS:
                errors.append(f"Unknown model {m!r} (valid: {', '.join(MODEL_ORDER)}).")
                continue
            if m in seen_models:
                errors.append(f"Duplicate model {m!r} in models list.")
            seen_models.add(m)
            spec = MODEL_SPECS[m]
            if spec.requires_worker and not self.worker.strip():
                errors.append(
                    f"Model {m!r} requires a 2x DGX Spark setup (--worker user@worker-ip)."
                )
            port = int(self.ports.get(m, spec.default_port))
            if not (1 <= port <= 65535):
                errors.append(f"Invalid port {port} for model {m!r}.")
            elif port in used_ports:
                errors.append(
                    f"Port {port} collides between {used_ports[port]!r} and {m!r}."
                )
            else:
                used_ports[port] = m

        if self.llmodem_enabled:
            for label, port in (
                ("llmodem proxy", self.llmodem_proxy_port),
                ("llmodem management", self.llmodem_mgmt_port),
                ("llmodem web", self.llmodem_web_port),
            ):
                if port in used_ports:
                    errors.append(f"Port {port} collides between {used_ports[port]!r} and {label!r}.")
                used_ports[port] = label

        if self.active_model and self.active_model not in seen_models:
            errors.append(
                f"active_model {self.active_model!r} is not in enabled models {self.models}."
            )

        if self.glm_drafter not in VALID_GLM_DRAFTERS:
            errors.append(
                f"Invalid glm_drafter {self.glm_drafter!r} (valid: {', '.join(VALID_GLM_DRAFTERS)})."
            )
        elif "glm" in seen_models and self.glm_drafter == "dflash2":
            warnings.append(
                "GLM DRAFTER=dflash2 uses Inco AI's DFlash2 weights (CC BY-NC-ND 4.0: "
                "research/non-commercial only). Use --glm-drafter mtp for commercial use."
            )

        if "glm" in seen_models and self.glm_ablit:
            warnings.append(
                "GLM ABLIT=1 uses a gated Hugging Face repo; ensure HF_TOKEN is set."
            )

        return errors, warnings

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StackConfig":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        cfg = cls(**filtered)
        # Ensure all known models have a default port entry
        for k, spec in MODEL_SPECS.items():
            cfg.ports.setdefault(k, spec.default_port)
        return cfg


def save_config(repo_root: Path, cfg: StackConfig) -> Path:
    path = default_config_path(repo_root)
    atomic_write_secret(path, json.dumps(cfg.to_dict(), indent=2) + "\n", mode=0o600)
    return path


def load_config(repo_root: Path) -> StackConfig | None:
    path = default_config_path(repo_root)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return StackConfig.from_dict(data)
