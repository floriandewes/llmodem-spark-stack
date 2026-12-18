"""Unit and integration tests for llmodem-spark-stack."""

from __future__ import annotations

import json
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from stack.cli import main as cli_main
from stack.config import StackConfig, ensure_park_token, load_config, save_config
from stack.recipes import (
    apply_configs,
    merge_llmodem_config,
    render_deepseek_local_sh,
    render_glm_local_sh,
    render_qwen4_env,
)
from stack.runner import _ordered_start_models, render_systemd_unit
from stack.status import _mask_is_parked, parse_metrics_park_state


class TestStackConfig(unittest.TestCase):
    def test_ensure_park_token_mints_48_hex_and_reuses(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tok_path = Path(td) / "park.token"
            tok1 = ensure_park_token(tok_path)
            self.assertEqual(len(tok1), 48)
            self.assertTrue(all(c in "0123456789abcdef" for c in tok1))
            mode = stat.S_IMODE(tok_path.stat().st_mode)
            self.assertEqual(mode, 0o600)

            # Second call returns the exact same token
            tok2 = ensure_park_token(tok_path)
            self.assertEqual(tok1, tok2)

            # Explicit override replaces it
            tok3 = ensure_park_token(tok_path, explicit_token="custom_shared_token_123")
            self.assertEqual(tok3, "custom_shared_token_123")
            self.assertEqual(tok_path.read_text().strip(), "custom_shared_token_123")

    def test_validate_requires_worker_for_tp2_models(self) -> None:
        cfg = StackConfig(head_ip="10.10.1.101", worker="", models=["deepseek", "qwen4"], active_model="qwen4")
        errors, _ = cfg.validate()
        self.assertTrue(any("requires a 2x DGX Spark setup" in e for e in errors))

    def test_validate_warns_on_noncommercial_glm_dflash2(self) -> None:
        cfg = StackConfig(
            head_ip="10.10.1.101",
            worker="fd@10.100.1.102",
            models=["glm", "deepseek", "qwen4"],
            active_model="qwen4",
            glm_drafter="dflash2",
        )
        errors, warnings = cfg.validate()
        self.assertEqual(errors, [])
        self.assertTrue(any("CC BY-NC-ND" in w for w in warnings))

    def test_commercial_safe_defaults(self) -> None:
        cfg = StackConfig(
            head_ip="10.10.1.101",
            worker="fd@10.100.1.102",
            models=["glm", "deepseek", "qwen4"],
            active_model="qwen4",
        )
        self.assertEqual(cfg.glm_drafter, "mtp")
        self.assertFalse(cfg.glm_ablit)
        self.assertTrue(cfg.deepseek_derisked)
        self.assertTrue(cfg.qwen_dflash)
        errors, warnings = cfg.validate()
        self.assertEqual(errors, [])
        self.assertEqual(warnings, [])

    def test_peer_mesh_wiring(self) -> None:
        cfg = StackConfig(
            head_ip="10.10.1.101",
            worker="fd@10.100.1.102",
            models=["glm", "deepseek", "qwen4"],
            active_model="qwen4",
            extra_peers=["http://10.10.1.102:7870/"],
        )
        self.assertEqual(
            cfg.peer_urls_for("glm"),
            ["http://10.10.1.101:8890", "http://10.10.1.101:8891", "http://10.10.1.102:7870"],
        )
        self.assertEqual(
            cfg.peer_urls_for("deepseek"),
            ["http://10.10.1.101:8888", "http://10.10.1.101:8891", "http://10.10.1.102:7870"],
        )
        self.assertEqual(
            cfg.peer_urls_for("qwen4"),
            ["http://10.10.1.101:8888", "http://10.10.1.101:8890", "http://10.10.1.102:7870"],
        )


class TestRecipeGeneration(unittest.TestCase):
    def test_apply_configs_and_idempotent_llmodem_merge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "recipes" / "deepseek" / "scripts").mkdir(parents=True)
            (root / "recipes" / "glm" / "scripts").mkdir(parents=True)
            (root / "recipes" / "qwen4").mkdir(parents=True)
            (root / "llmodem").mkdir(parents=True)

            # Pre-populate an existing custom endpoint in llmodem/config.json
            existing_lm = {
                "endpoints": [
                    {
                        "id": "custom001",
                        "name": "llama.cpp@gold",
                        "base_url": "http://10.10.1.11:8002/v1",
                        "api_key": "",
                        "park_token": "",
                        "enabled": True,
                        "order": 0,
                        "service": "chat",
                    }
                ]
            }
            (root / "llmodem" / "config.json").write_text(json.dumps(existing_lm))

            cfg = StackConfig(
                head_ip="10.10.1.101",
                head_node="spark-sgta",
                worker="fd@10.100.1.102",
                worker_node="spark-s0",
                models=["glm", "deepseek", "qwen4"],
                active_model="qwen4",
                cache_dir="$HOME/.cache/llmodem-spark-stack",
            )
            written = apply_configs(root, cfg)
            token = written["park_token"].read_text().strip()
            self.assertEqual(len(token), 48)

            # Verify DeepSeek local.sh
            ds_text = written["deepseek"].read_text()
            self.assertIn("TF_PARK_BOOT=1", ds_text)
            self.assertIn("WORKER=fd@10.100.1.102", ds_text)
            self.assertIn("RANK_PACK_DIR=\"$HOME/.cache/llmodem-spark-stack/deepseek.tfrank\"", ds_text)
            self.assertIn("http://10.10.1.101:8888,http://10.10.1.101:8891", ds_text)

            # Verify GLM local.sh
            glm_text = written["glm"].read_text()
            self.assertIn("TF_PARK_BOOT=1", glm_text)
            self.assertIn("DRAFTER=mtp", glm_text)
            self.assertIn("ABLIT=0", glm_text)

            # Verify Qwen4 .env (active model -> TF_PARK_BOOT=0)
            qwen_text = written["qwen4"].read_text()
            self.assertIn("TF_PARK_BOOT=0", qwen_text)
            self.assertIn(f"TF_PARK_TOKEN={token}", qwen_text)
            self.assertIn("DFLASH=1", qwen_text)

            # Verify llmodem/config.json preserves custom endpoint and adds 3 Spark endpoints
            lm = json.loads((root / "llmodem" / "config.json").read_text())
            self.assertEqual(len(lm["endpoints"]), 4)
            self.assertEqual(lm["endpoints"][0]["name"], "llama.cpp@gold")
            spark_eps = lm["endpoints"][1:]
            self.assertEqual(
                [e["base_url"] for e in spark_eps],
                [
                    "http://10.10.1.101:8888/v1",
                    "http://10.10.1.101:8890/v1",
                    "http://10.10.1.101:8891/v1",
                ],
            )
            for ep in spark_eps:
                self.assertEqual(ep["park_token"], token)
            self.assertEqual(lm["proxy"]["park_check_interval_s"], 3.0)

            # Re-applying is idempotent (no duplicate endpoints, IDs preserved)
            ids_before = [e["id"] for e in lm["endpoints"]]
            apply_configs(root, cfg)
            lm2 = json.loads((root / "llmodem" / "config.json").read_text())
            self.assertEqual([e["id"] for e in lm2["endpoints"]], ids_before)

    def test_start_order_puts_active_model_first(self) -> None:
        cfg = StackConfig(
            worker="fd@10.100.1.102",
            models=["glm", "deepseek", "qwen4"],
            active_model="deepseek",
        )
        self.assertEqual(_ordered_start_models(cfg, None), ["deepseek", "glm", "qwen4"])

    def test_systemd_unit_renders_cleanly(self) -> None:
        unit = render_systemd_unit(Path("/opt/llmodem-spark-stack"), user="fd")
        self.assertIn("User=fd", unit)
        self.assertIn("ExecStart=/opt/llmodem-spark-stack/start.sh", unit)
        self.assertIn("ExecStop=/opt/llmodem-spark-stack/stop.sh", unit)


class TestStatusParsing(unittest.TestCase):
    def test_mask_handles_glm_high_bits(self) -> None:
        self.assertTrue(_mask_is_parked(0))
        self.assertTrue(_mask_is_parked(4294967292))  # 0xfffffffc
        self.assertFalse(_mask_is_parked(1))
        self.assertFalse(_mask_is_parked(3))
        self.assertFalse(_mask_is_parked(4294967295))  # 0xffffffff

    def test_parse_metrics_park_state(self) -> None:
        sample = (
            "# HELP tensorfold:parked 1 when parked\n"
            "# TYPE tensorfold:parked gauge\n"
            "tensorfold:parked 1\n"
            "tensorfold:resident_mask 0\n"
        )
        self.assertEqual(parse_metrics_park_state(sample), ("parked", 0))

        sample_active = "tensorfold:parked 0.0\ntensorfold:resident_mask 3\n"
        self.assertEqual(parse_metrics_park_state(sample_active), ("active", 3))


class TestCLIDryRun(unittest.TestCase):
    def test_install_dry_run_exits_zero(self) -> None:
        rc = cli_main(
            [
                "install",
                "--worker",
                "fd@10.100.1.102",
                "--head-ip",
                "10.10.1.101",
                "--head-node",
                "spark-sgta",
                "--worker-node",
                "spark-s0",
                "--active-model",
                "qwen4",
                "--dry-run",
            ]
        )
        self.assertEqual(rc, 0)

    def test_bash_scripts_syntax(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        for name in ("install.sh", "start.sh", "stop.sh", "status.sh"):
            proc = subprocess.run(["bash", "-n", str(repo_root / name)], check=False)
            self.assertEqual(proc.returncode, 0, f"bash -n failed for {name}")


if __name__ == "__main__":
    unittest.main()
