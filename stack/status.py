"""Live status probing, parking, and unparking for Spark endpoints and llmodem."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .config import MODEL_SPECS, StackConfig

_SPARK_RANK_MASK = 0x3


def _mask_is_parked(mask: int) -> bool:
    if mask == 0:
        return True
    # Older GLM builds initialized unused upper bits to 1 (0xfffffffc == 4294967292)
    return (mask & _SPARK_RANK_MASK) == 0


def _http_json(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    payload: dict[str, Any] | None = None,
    timeout: float = 5.0,
) -> tuple[int, Any]:
    headers: dict[str, str] = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body_bytes: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, raw
    except OSError as exc:
        return 0, str(exc)


def _http_text(url: str, *, timeout: float = 5.0) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")
    except OSError as exc:
        return 0, str(exc)


def parse_metrics_park_state(text: str) -> tuple[str | None, int | None]:
    """Extract (park_state, resident_mask) from Prometheus /v1/metrics text."""
    parked_val: float | None = None
    mask_val: int | None = None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m_parked = re.match(r"^tensorfold:parked(?:\{[^}]*\})?\s+([0-9eE.+-]+)$", line)
        if m_parked:
            try:
                parked_val = float(m_parked.group(1))
            except ValueError:
                pass
        m_mask = re.match(r"^tensorfold:resident_mask(?:\{[^}]*\})?\s+([0-9eE.+-]+)$", line)
        if m_mask:
            try:
                mask_val = int(float(m_mask.group(1)))
            except ValueError:
                pass
    if parked_val is not None:
        return ("parked" if parked_val >= 0.5 else "active"), mask_val
    if mask_val is not None:
        return ("parked" if _mask_is_parked(mask_val) else "active"), mask_val
    return None, None


@dataclass
class EndpointStatus:
    model_key: str
    url: str
    online: bool
    park_state: str  # "active", "parked", "unknown", "offline"
    resident_mask: int | None = None
    generating: int | None = None
    models: list[str] | None = None
    detail: str = ""


def probe_model(cfg: StackConfig, model_key: str, token: str | None) -> EndpointStatus:
    base = cfg.endpoint_base_url(model_key)
    code, body = _http_json(f"{base}/admin/resident", token=token, timeout=3.0)
    if code == 200 and isinstance(body, dict):
        mask = body.get("resident_mask")
        parked_flag = body.get("parked")
        if isinstance(parked_flag, bool):
            state = "parked" if parked_flag else "active"
        elif isinstance(mask, int):
            state = "parked" if _mask_is_parked(mask) else "active"
        else:
            state = "unknown"
        models = _fetch_model_ids(base)
        return EndpointStatus(
            model_key=model_key,
            url=base,
            online=True,
            park_state=state,
            resident_mask=mask if isinstance(mask, int) else None,
            generating=body.get("generating") if isinstance(body.get("generating"), int) else None,
            models=models,
        )

    # Fallback: unauthenticated /v1/metrics (works even without token on patched builds)
    m_code, m_text = _http_text(f"{base}/v1/metrics", timeout=3.0)
    if m_code == 200:
        state, mask = parse_metrics_park_state(m_text)
        models = _fetch_model_ids(base)
        return EndpointStatus(
            model_key=model_key,
            url=base,
            online=True,
            park_state=state or "unknown",
            resident_mask=mask,
            models=models,
            detail="via /v1/metrics" if state else f"/admin/resident HTTP {code}",
        )

    models = _fetch_model_ids(base)
    if models is not None:
        return EndpointStatus(
            model_key=model_key,
            url=base,
            online=True,
            park_state="unknown",
            models=models,
            detail=f"/admin/resident HTTP {code}",
        )
    return EndpointStatus(
        model_key=model_key,
        url=base,
        online=False,
        park_state="offline",
        detail=str(body) if code == 0 else f"HTTP {code}",
    )


def _fetch_model_ids(base: str) -> list[str] | None:
    code, body = _http_json(f"{base}/v1/models", timeout=3.0)
    if code == 200 and isinstance(body, dict):
        items = body.get("data") or []
        return [str(it.get("id")) for it in items if isinstance(it, dict) and it.get("id")]
    return None


def park_model(cfg: StackConfig, model_key: str, token: str) -> tuple[bool, str]:
    base = cfg.endpoint_base_url(model_key)
    payload = {"nodes": cfg.park_nodes(), "holder": "spark-stack"}
    code, body = _http_json(
        f"{base}/admin/park", method="POST", token=token, payload=payload, timeout=180.0
    )
    if code == 200:
        return True, f"parked {model_key} ({base})"
    return False, f"park {model_key} failed: HTTP {code} {body}"


def unpark_model(cfg: StackConfig, model_key: str, token: str) -> tuple[bool, str]:
    base = cfg.endpoint_base_url(model_key)
    # First ask peers to park so memory is free before reloading
    for peer in cfg.models:
        if peer == model_key:
            continue
        st = probe_model(cfg, peer, token)
        if st.online and st.park_state != "parked":
            ok, msg = park_model(cfg, peer, token)
            if not ok:
                return False, f"failed to park peer before unparking {model_key}: {msg}"

    payload = {"nodes": cfg.park_nodes(), "holder": "spark-stack"}
    code, body = _http_json(
        f"{base}/admin/unpark", method="POST", token=token, payload=payload, timeout=600.0
    )
    if code == 200:
        return True, f"unparked {model_key} ({base})"
    if code == 404:
        # Qwen4 (flash_park) auto-unparks on first completion request
        served = MODEL_SPECS[model_key].served_name
        models = _fetch_model_ids(base)
        if models:
            served = models[0]
        wake_payload = {
            "model": served,
            "max_tokens": 1,
            "temperature": 0,
            "messages": [{"role": "user", "content": "ping"}],
        }
        w_code, w_body = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            payload=wake_payload,
            timeout=600.0,
        )
        if w_code == 200:
            return True, f"woke {model_key} via /v1/chat/completions ({base})"
        return False, f"wake {model_key} failed: HTTP {w_code} {w_body}"
    return False, f"unpark {model_key} failed: HTTP {code} {body}"


def probe_llmodem(cfg: StackConfig) -> tuple[bool, dict[str, Any] | str]:
    url = f"http://{cfg.llmodem_mgmt_host}:{cfg.llmodem_mgmt_port}/api/v1/state"
    code, body = _http_json(url, timeout=3.0)
    if code == 200 and isinstance(body, dict):
        return True, body
    return False, f"HTTP {code}: {body}" if code else str(body)
