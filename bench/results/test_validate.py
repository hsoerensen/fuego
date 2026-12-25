#!/usr/bin/env python3
"""Automated unit tests for bench/results/validate.py and committed benchmark registries."""
import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RESULTS_DIR))
import validate  # noqa: E402


class TestValidateCommitted(unittest.TestCase):
    def test_committed_registries_pass(self):
        validate.validate()

    def test_pinned_protocol_hashes_exist_for_all_efforts(self):
        for effort in validate.EFFORTS:
            sha = validate.pinned_protocol_sha_for_effort(effort)
            self.assertRegex(sha, r"^[0-9a-f]{64}$")


class TestValidateGuards(unittest.TestCase):
    def test_rejects_bad_cloud_reasoning_on_none(self):
        orig_root = validate.ROOT
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bench/results/runs/cloud/test-none").mkdir(parents=True)
            # Copy none protocol
            proto_src = orig_root / "bench/results/quality_v1_protocol.json"
            proto_dst = root / "bench/results/quality_v1_protocol.json"
            proto_bytes = proto_src.read_bytes()
            proto_dst.write_bytes(proto_bytes)
            proto_sha = hashlib.sha256(proto_bytes).hexdigest()

            eval_obj = {
                "model_id": "test-model",
                "reasoning_effort": "none",
                "protocol_sha256": proto_sha,
                "access_path": "subscription-cli",
                "tools_enabled": False,
                "web_search_enabled": False,
                "scores": {"mmlu_pro": [50, 60], "gpqa": [40, 60], "livecodebench": [45, 60], "ifeval": [55, 60]},
                "reasoning_usage": {"requests": 240, "reported": 240, "nonzero": 1, "total_tokens": 12, "max_tokens": 12},
            }
            ev_path = root / "bench/results/runs/cloud/test-none/eval.json"
            ev_bytes = json.dumps(eval_obj).encode("utf-8")
            ev_path.write_bytes(ev_bytes)
            cloud = {
                "version": 1,
                "protocol_sha256": proto_sha,
                "models": {
                    "test-none": {
                        "status": "tuning",
                        "provider": "Anthropic",
                        "model_id": "test-model",
                        "display_name": "Test Model",
                        "access_path": "subscription-cli",
                        "tools_enabled": False,
                        "web_search_enabled": False,
                        "reasoning_effort": "none",
                        "measured_at": "2026-12-25T12:00:00Z",
                        "protocol_sha256": proto_sha,
                        "eval_sha256": hashlib.sha256(ev_bytes).hexdigest(),
                    }
                },
            }
            cp = root / "bench/results/cloud_v1.json"
            cp.write_text(json.dumps(cloud), encoding="utf-8")
            validate.ROOT = root
            try:
                with self.assertRaisesRegex(ValueError, "0 observed reasoning tokens"):
                    validate.validate_cloud(cp)
            finally:
                validate.ROOT = orig_root

    def test_rejects_buffered_trial_claiming_streamed_speed(self):
        orig_root = validate.ROOT
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bench/results/runs/cloud/test-buf").mkdir(parents=True)
            proto_src = orig_root / "bench/results/quality_v1_protocol.json"
            proto_dst = root / "bench/results/quality_v1_protocol.json"
            proto_bytes = proto_src.read_bytes()
            proto_dst.write_bytes(proto_bytes)
            proto_sha = hashlib.sha256(proto_bytes).hexdigest()

            eval_obj = {
                "model_id": "test-model",
                "reasoning_effort": "none",
                "protocol_sha256": proto_sha,
                "access_path": "subscription-cli",
                "tools_enabled": False,
                "web_search_enabled": False,
                "scores": {"mmlu_pro": [50, 60], "gpqa": [40, 60], "livecodebench": [45, 60], "ifeval": [55, 60]},
                "reasoning_usage": {"requests": 240, "reported": 240, "nonzero": 0, "total_tokens": 0, "max_tokens": 0},
            }
            ev_bytes = json.dumps(eval_obj).encode("utf-8")
            (root / "bench/results/runs/cloud/test-buf/eval.json").write_bytes(ev_bytes)

            speed_obj = {
                "model_id": "test-model",
                "reasoning_effort": "none",
                "output_budget": 256,
                "sizes": {
                    "8192": {
                        "fresh": [
                            {
                                "prompt_id": f"p{i}",
                                "prompt_tokens": 8192,
                                "completion_tokens": 200,
                                "reasoning_tokens": 0,
                                "delivery": "buffered",
                                "token_source": "provider",
                                "ttft_ms": 500.0,
                                "decode_tps": 90.0,
                                "total_ms": 2700.0,
                            }
                            for i in range(3)
                        ]
                    }
                },
            }
            sp_bytes = json.dumps(speed_obj).encode("utf-8")
            (root / "bench/results/runs/cloud/test-buf/speed.json").write_bytes(sp_bytes)

            cloud = {
                "version": 1,
                "protocol_sha256": proto_sha,
                "models": {
                    "test-buf": {
                        "status": "ready",
                        "provider": "OpenAI",
                        "model_id": "test-model",
                        "display_name": "Test Buffered",
                        "access_path": "subscription-cli",
                        "tools_enabled": False,
                        "web_search_enabled": False,
                        "reasoning_effort": "none",
                        "measured_at": "2026-12-25T12:00:00Z",
                        "protocol_sha256": proto_sha,
                        "eval_sha256": hashlib.sha256(ev_bytes).hexdigest(),
                        "speed_sha256": hashlib.sha256(sp_bytes).hexdigest(),
                    }
                },
            }
            cp = root / "bench/results/cloud_v1.json"
            cp.write_text(json.dumps(cloud), encoding="utf-8")
            validate.ROOT = root
            try:
                with self.assertRaises(ValueError):
                    validate.validate_cloud(cp)
            finally:
                validate.ROOT = orig_root


if __name__ == "__main__":
    unittest.main()
