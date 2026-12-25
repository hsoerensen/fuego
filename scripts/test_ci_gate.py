#!/usr/bin/env python3
"""Tests for scripts/ci_gate.py and the ci_spark.sh run around it. No GPU, no cargo, no network."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ci_gate  # noqa: E402

PASSED = {g: ("passed", "") for g in ci_gate.HOST_GATES + ci_gate.LIVE_GATES}
BOTH = ["muse", "deepseek"]
GIT_ENV = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
GIT_ENV.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
for role in ("AUTHOR", "COMMITTER"):
    GIT_ENV.update({f"GIT_{role}_NAME": "t", f"GIT_{role}_EMAIL": "t@example.invalid"})


class TestClassify(unittest.TestCase):
    def check(self, scope, required, *files):
        got = ci_gate.classify(files)
        self.assertEqual((got["scope"], got["required_models"]), (scope, required), files)

    def test_single_model_files(self):
        self.check("muse-only", ["muse"], "crates/model/src/muse.rs", "README.md")
        self.check("deepseek-only", ["deepseek"], "crates/engine/src/ds_server.rs")
        self.check("shared", BOTH, "crates/model/src/muse.rs", "crates/model/src/engram.rs")

    def test_shared_files(self):
        for f in (
            "crates/engine/src/server.rs",
            "crates/kernels/csrc/muse_ops.cu",
            "crates/new_crate/src/lib.rs",
            "Cargo.toml",
            "Cargo.lock",
            ".cargo/config.toml",
            "rust-toolchain",
            "rust-toolchain.toml",
        ):
            self.check("shared", BOTH, f)

    def test_gate_files_need_muse(self):
        for f in ci_gate.GATE_FILES:
            self.assertTrue((ROOT / f).is_file(), f)
            self.check("gate-scripts", ["muse"], f)
        self.check("shared", BOTH, "scripts/ci_spark.sh", "crates/model/src/engram.rs")

    def test_other_files_need_nothing(self):
        self.check("non-engine", [], "README.md", "scripts/eval_broad.py", "bench/results/v1.json")


class TestVerdict(unittest.TestCase):
    def verdict(self, required=BOTH, gates=PASSED, served="muse", dirty=0):
        v = ci_gate.verdict(required, gates, served, dirty)
        return v["overall_status"], v["missing_gates"], v["verified_models"], v["pending_maintainer_models"]

    def test_muse_proof_leaves_deepseek_pending(self):
        self.assertEqual(self.verdict(), ("PASSED", [], ["muse"], ["deepseek"]))

    def test_deepseek_proof_leaves_muse_pending(self):
        self.assertEqual(self.verdict(served="deepseek"), ("PASSED", [], ["deepseek"], ["muse"]))

    def test_each_gate_is_required(self):
        for gate in PASSED:
            for state in (None, ("failed", "why")):
                gates = {g: s for g, s in PASSED.items() if g != gate}
                if state:
                    gates[gate] = state
                status, missing, verified, pending = self.verdict(gates=gates)
                want = f"{gate}: failed (why)" if state else f"{gate}: not run"
                self.assertEqual((status, missing, verified, pending), ("INCOMPLETE", [want], [], ["deepseek"]))

    def test_no_server(self):
        gates = {g: PASSED[g] for g in ci_gate.HOST_GATES}
        self.assertEqual(self.verdict(gates=gates, served="")[0], "INCOMPLETE")
        self.assertEqual(self.verdict(["deepseek"], gates, ""), ("PASSED", [], [], ["deepseek"]))
        self.assertEqual(self.verdict(["deepseek"], {"registry": ("passed", "")}, "")[1], ["cargo: not run"])

    def test_wrong_model_does_not_prove_muse(self):
        status, missing, _, pending = self.verdict(["muse"], served="deepseek")
        self.assertEqual((status, missing, pending), ("INCOMPLETE", ["contract/parity/speed: not run against muse"], []))

    def test_dirty_tree(self):
        self.assertEqual(self.verdict(dirty=2), ("INCOMPLETE", ["clean commit: 2 uncommitted files"], [], ["deepseek"]))

    def test_non_engine(self):
        self.assertEqual(self.verdict([], {"registry": ("passed", "")}, "")[0], "PASSED")
        self.assertEqual(self.verdict([], {}, "")[0], "INCOMPLETE")
        self.assertEqual(self.verdict([], {**PASSED, "contract": ("failed", "1/2")})[0], "INCOMPLETE")

    def test_failed_optional_benchmark(self):
        gates = {**PASSED, "sparkmodelbench": ("failed", "decode")}
        self.assertEqual(self.verdict(gates=gates)[:2], ("INCOMPLETE", ["sparkmodelbench: failed (decode)"]))


class TestProfile(unittest.TestCase):
    def test_profile_must_match_server(self):
        profiles = ci_gate.load_profiles()
        muse = {"model": "muse-glimmer-1.5-30b-nvfp4", "tp_size": 1}
        deep = {"model": "deepseek-v4.1-flash", "tp_size": 4}
        ci_gate.check_server("muse1", profiles, muse)
        ci_gate.check_server("deep4-switch", profiles, deep)
        for profile, health in (("muse2", muse), ("muse4", deep), ("deep4-ring", muse), ("muse1", {})):
            with self.assertRaises(ci_gate.GateError):
                ci_gate.check_server(profile, profiles, health)


class FakeServer(BaseHTTPRequestHandler):
    def reply(self, body):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def do_GET(self):
        model = "muse-glimmer-1.5-30b-nvfp4"
        self.reply({"model": model, "tp_size": 1} if self.path == "/health" else {"data": [{"id": model}]})

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.reply({"choices": [{"message": {"content": "x"}}], "timings": {"tok_per_sec": self.server.tps}})

    def log_message(self, *args):
        pass


class TestScript(unittest.TestCase):
    """The real ci_spark.sh in a throwaway repository, with the compiler, suites and server faked."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.repo = self.tmp / "repo"
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        # A PATH with only these tools, so that a host's own cargo or GPU cannot change a result.
        for tool in ("bash", "git", "dirname", "wc", "tr", "uname", "head", "grep", "date", "mktemp", "rm", "cat", "sed", "tee"):
            (self.bin / tool).symlink_to(shutil.which(tool))
        self.tool("python3", f'exec "{sys.executable}" "$@"')
        self.tool("cargo", "exit 0")
        self.tool("nvcc", "echo 'release 13.0'")

        script = (ROOT / "scripts/ci_spark.sh").read_text(encoding="utf-8")
        nvcc = "/usr/local/cuda/bin/nvcc"
        self.assertEqual(script.count(nvcc), 1)
        self.write("scripts/ci_spark.sh", script.replace(nvcc, str(self.bin / "nvcc")))
        self.write("scripts/ci_gate.py", (ROOT / "scripts/ci_gate.py").read_text(encoding="utf-8"))
        self.write("bench/results/v1.json", (ROOT / "bench/results/v1.json").read_text(encoding="utf-8"))
        self.write("bench/results/validate.py", "")
        for test in ("bench/results/test_validate.py", "scripts/test_ci_gate.py"):
            self.write(test, "import unittest\nclass T(unittest.TestCase):\n    def test(self): pass\n")
        self.write("bench/test_engine_contract.py", "print('CONTRACT CHECKS: 15/15 passed')\n")
        self.write("crates/kernels/old.cu", "one\ntwo\nthree\n")
        self.write(".gitignore", "__pycache__/\n")
        self.git("init", "-q", "-b", "main")
        self.commit()
        self.git("switch", "-q", "-c", "work")
        self.receipt = self.tmp / "proof.json"

    def tool(self, name, body):
        path = self.bin / name
        path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        path.chmod(0o755)

    def write(self, name, text):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.repo, env=GIT_ENV, check=True, stdout=subprocess.DEVNULL)

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "x")

    def change(self, name="crates/kernels/new.cu", text="x\n"):
        self.write(name, text)
        self.commit()

    def serve(self, tps=51.57):
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
        server.tps = tps
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return ["--url", f"http://127.0.0.1:{server.server_port}"]

    def run_gate(self, *args, base="main"):
        r = subprocess.run(
            ["bash", str(self.repo / "scripts/ci_spark.sh"), "--base", base, "--proof-out", str(self.receipt), *args],
            env={**GIT_ENV, "PATH": str(self.bin)}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60,
        )
        receipt = json.loads(self.receipt.read_text(encoding="utf-8")) if self.receipt.exists() else None
        return r.returncode, r.stdout, receipt

    def assert_refused(self, message, *args, **kw):
        code, out, receipt = self.run_gate(*args, **kw)
        self.assertEqual((code, receipt), (2, None), out)
        self.assertIn(message, out)

    def assert_incomplete(self, missing, *args):
        code, out, receipt = self.run_gate(*args)
        self.assertEqual((code, receipt["overall_status"], receipt["missing_gates"]), (1, "INCOMPLETE", missing), out)
        self.assertEqual(receipt["verified_models"], [])
        self.assertIn("INCOMPLETE", out)
        self.assertNotIn("GATES PASSED", out)
        return receipt

    def test_all_gates_pass(self):
        self.change()
        code, out, receipt = self.run_gate(*self.serve(), "--profile", "muse1")
        self.assertEqual((code, receipt["overall_status"]), (0, "PASSED"), out)
        self.assertEqual((receipt["verified_models"], receipt["pending_maintainer_models"]), (["muse"], ["deepseek"]))
        self.assertEqual(receipt["engine_contract_suite"], "passed (15/15)")
        self.assertNotIn("max_drop_pct", receipt)

    def test_no_cargo_no_server(self):
        self.change()
        (self.bin / "cargo").unlink()
        self.assert_incomplete(["cargo: not run", "contract/parity/speed: not run against muse"])

    def test_no_nvcc(self):
        self.change()
        (self.bin / "nvcc").unlink()
        self.assert_incomplete(["cargo: not run"], *self.serve(), "--profile", "muse1")

    def test_failures_are_all_reported(self):
        self.tool("cargo", "exit 1")
        self.change("bench/test_engine_contract.py", "print('CONTRACT CHECKS: 13/15 passed')\nraise SystemExit(1)\n")
        receipt = self.assert_incomplete(
            ["cargo: failed (see log)", "contract: failed (13/15)",
             "speed: failed (42.00 tok/s vs muse1 baseline 51.57 (-18.6%) exceeds -3.0% limit)"],
            *self.serve(tps=42.0), "--profile", "muse1",
        )
        self.assertEqual(receipt["exact_ar_parity"], "passed (5/5 exact AR)")

    def test_contract_suite_without_summary(self):
        self.change("bench/test_engine_contract.py", "")
        self.assert_incomplete(["contract: failed (suite stopped before its summary)"], *self.serve(), "--profile", "muse1")

    def test_skip_flags(self):
        self.change()
        server = self.serve()
        self.assert_incomplete(["parity: not run", "speed: not run"], *server, "--skip-regression")
        self.assert_incomplete(["cargo: not run"], *server, "--profile", "muse1", "--skip-cargo")

    def test_max_drop_pct_is_recorded(self):
        self.change()
        code, out, receipt = self.run_gate(*self.serve(tps=42.0), "--profile", "muse1", "--max-drop-pct", "50")
        self.assertEqual((code, receipt["max_drop_pct"]), (0, 50.0), out)
        self.assertIn("non-default `--max-drop-pct 50`", out)

    def test_bad_arguments(self):
        self.change()
        server = self.serve()
        self.assert_refused("--url needs --profile", *server)
        self.assert_refused("unknown --profile 'muse11'", *server, "--profile", "muse11")
        self.assert_refused("tp_size 1", *server, "--profile", "muse2")
        self.assert_refused("--max-drop-pct", *server, "--profile", "muse1", "--max-drop-pct", "nan")

    def test_dirty_tree(self):
        self.change()
        self.write("untracked.txt", "x")
        self.assert_refused("uncommitted")
        self.assert_incomplete(["clean commit: 1 uncommitted files"], *self.serve(), "--profile", "muse1", "--allow-dirty")

    def test_base_ref(self):
        self.assert_refused("no committed changes")
        self.change()
        self.assert_refused("not found", base="origin/missing")

    def test_rename_out_of_crates_and_non_ascii_name(self):
        self.git("mv", "crates/kernels/old.cu", "moved.txt")
        self.commit()
        self.assertEqual(self.run_gate()[2]["diff_scope"], "shared")
        self.git("reset", "-q", "--hard", "main")
        self.change("crates/kernels/ø.cu")
        self.assertEqual(self.run_gate()[2]["diff_scope"], "shared")


if __name__ == "__main__":
    unittest.main()
