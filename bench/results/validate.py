#!/usr/bin/env python3
"""Validate bench/results/v1.json and verify all committed artifact SHA-256 digests."""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "bench/results/v1.json"

PROFILES = {
    "muse1": ("muse", 1, "local"),
    "muse2": ("muse", 2, "switch"),
    "muse4": ("muse", 4, "switch"),
    "deep4-switch": ("deep", 4, "switch"),
    "deep4-ring": ("deep", 4, "ring"),
}
STATUSES = {"ready", "tuning", "planned"}
WORKLOADS = {"code_rust", "code_python", "chat_tech", "json_struct", "agentic_edit"}
SUITES = {"gsm8k", "humaneval", "mmlu_pro", "ifeval", "gpqa", "livecodebench"}
ISO_UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
URL_RE = re.compile(r"^https://\S+$")


def req(cond, msg):
    if not cond:
        raise ValueError(msg)


def pos(v, name):
    req(type(v) in (int, float) and math.isfinite(v) and v > 0, f"{name}: must be finite > 0")


def pos_int(v, name):
    req(type(v) is int and v > 0, f"{name}: must be positive int")


def check_source(src, kinds, ctx):
    req(isinstance(src, dict), f"{ctx}: source must be object")
    req(set(src) <= {"kind", "sha256", "revision", "artifact", "measured_at"}, f"{ctx}: unexpected source keys")
    req(src.get("kind") in kinds, f"{ctx}: invalid kind {src.get('kind')}")
    req(bool(HEX64.match(str(src.get("sha256", "")))), f"{ctx}: invalid sha256")
    if "revision" in src:
        req(bool(HEX40.match(str(src["revision"]))), f"{ctx}: revision must be 40-char git SHA")
    if "measured_at" in src:
        req(bool(ISO_UTC.match(str(src["measured_at"]))), f"{ctx}: measured_at must be ISO-8601 UTC ending in Z")
    if "artifact" in src:
        rel = src["artifact"]
        req(isinstance(rel, str) and not rel.startswith("/") and ".." not in Path(rel).parts, f"{ctx}: bad artifact path")
        art = ROOT / rel
        req(art.is_file(), f"{ctx}: missing artifact {rel}")
        digest = hashlib.sha256(art.read_bytes()).hexdigest()
        req(digest == src["sha256"], f"{ctx}: artifact sha256 mismatch ({digest} != {src['sha256']})")


def check_score_map(scores, ctx, allow_pct=False):
    req(isinstance(scores, dict) and len(scores) > 0, f"{ctx}: scores must be non-empty object")
    req(set(scores) <= SUITES, f"{ctx}: unknown suites {set(scores) - SUITES}")
    for suite, val in scores.items():
        if isinstance(val, list):
            req(len(val) == 2 and type(val[0]) is int and type(val[1]) is int and 0 <= val[0] <= val[1] and val[1] > 0,
                f"{ctx}.{suite}: expected [passed, total]")
        elif allow_pct and type(val) in (int, float) and math.isfinite(val) and 0.0 <= val <= 100.0:
            pass
        else:
            raise ValueError(f"{ctx}.{suite}: invalid score format")


def validate():
    data = json.loads(REPORT.read_text(encoding="utf-8"))
    req(set(data) == {"version", "status", "references", "speed", "quality"}, "Unexpected top-level keys")
    req(data["version"] == 1, "version must be 1")

    # References
    refs = data["references"]
    req(set(refs) == {"muse", "deep"}, "references must cover muse and deep")
    for model_key, r in refs.items():
        req(set(r) <= {"model_card", "drafter_card", "harness", "baselines"}, f"references.{model_key}: bad keys")
        mc = r.get("model_card", {})
        req(isinstance(mc, dict) and mc.get("label") and URL_RE.match(str(mc.get("url", ""))),
            f"references.{model_key}.model_card invalid")
        if "drafter_card" in r:
            dc = r["drafter_card"]
            req(isinstance(dc, dict) and dc.get("label") and URL_RE.match(str(dc.get("url", ""))),
                f"references.{model_key}.drafter_card invalid")
        h = r.get("harness", {})
        req(isinstance(h, dict) and h.get("speed") and h.get("quality"), f"references.{model_key}.harness incomplete")
        for hk in ("speed", "quality"):
            req((ROOT / h[hk]).is_file(), f"references.{model_key}.harness.{hk} missing file: {h[hk]}")

    # Status
    status = data["status"]
    req(set(status) == set(PROFILES), "status must define every profile")
    for k, st in status.items():
        req(st in STATUSES, f"status.{k}: invalid status {st}")

    # Speed
    speed = data["speed"]
    req(set(speed) == set(PROFILES), "speed must cover every profile")
    for key, run in speed.items():
        model, sparks, topo = PROFILES[key]
        req(run.get("model") == model and run.get("sparks") == sparks and run.get("topology") == topo,
            f"speed.{key}: hardware/model mismatch")
        fields = set(run) - {"model", "sparks", "topology", "source"}
        src_kind = run.get("source", {}).get("kind")
        if model == "deep" or src_kind == "sse":
            check_source(run["source"], {"sse"}, f"speed.{key}")
            req(fields == {"decode", "prefill", "concurrency", "prefix_ms", "prefix_gain"},
                f"speed.{key}: incomplete sse fields")
            req(set(run["decode"]) == WORKLOADS, f"speed.{key}: incomplete workloads")
            req(set(run["prefill"]) == {"512", "1024", "2048", "4096"}, f"speed.{key}: incomplete prefill")
            req({"1", "4"} <= set(run["concurrency"]), f"speed.{key}: missing concurrency levels")
            for c, sample in run["concurrency"].items():
                req(set(sample) == {"aggregate", "ttft_ms"}, f"speed.{key}.concurrency.{c}: bad keys")
                pos(sample["aggregate"], f"speed.{key}.concurrency.{c}.aggregate")
                pos(sample["ttft_ms"], f"speed.{key}.concurrency.{c}.ttft_ms")
            pos(run["prefix_ms"], f"speed.{key}.prefix_ms")
            pos(run["prefix_gain"], f"speed.{key}.prefix_gain")
        else:
            check_source(run["source"], {"engine-report", "cli"}, f"speed.{key}")
            req(fields - {"prefill"} == {"decode", "exact"} and run["exact"] is True, f"speed.{key}: bad muse fields")
            req(set(run["decode"]) == {"coding"}, f"speed.{key}: decode must contain coding")
        for wk, rate in run["decode"].items():
            pos(rate, f"speed.{key}.decode.{wk}")
        for pl, pf in run.get("prefill", {}).items():
            req(pl in {"512", "1024", "2048", "4096"} and set(pf) == {"tokens", "tps"}, f"speed.{key}.prefill.{pl}")
            pos_int(pf["tokens"], f"speed.{key}.prefill.{pl}.tokens")
            pos(pf["tps"], f"speed.{key}.prefill.{pl}.tps")
        art_rel = run.get("source", {}).get("artifact")
        if art_rel:
            art_data = json.loads((ROOT / art_rel).read_text(encoding="utf-8"))
            if "context_sweep" in art_data:
                cs = art_data["context_sweep"]
                req(isinstance(cs, dict), f"speed.{key}: context_sweep must be object")
                sz_map = cs.get("sizes") if isinstance(cs.get("sizes"), dict) else {
                    k: cs[k] for k in ("1024", "8192", "32768") if k in cs
                }
                req(set(sz_map) == {"1024", "8192", "32768"}, f"speed.{key}: context_sweep must contain 1024, 8192, 32768 (got {sorted(sz_map)})")
                for sz_k in ("1024", "8192", "32768"):
                    entry = sz_map[sz_k]
                    req(isinstance(entry, dict), f"speed.{key}.context_sweep.{sz_k}: must be object")
                    for kind in ("fresh", "followup"):
                        trials = entry.get(kind)
                        req(isinstance(trials, list) and len(trials) == 3, f"speed.{key}.context_sweep.{sz_k}.{kind}: expected 3 trials")
                        for ti, tr in enumerate(trials):
                            req(tr.get("completion_tokens") == 256, f"speed.{key}.context_sweep.{sz_k}.{kind}[{ti}]: completion_tokens must be 256")
                            pos(tr.get("ttft_ms"), f"speed.{key}.context_sweep.{sz_k}.{kind}[{ti}].ttft_ms")
                            pos(tr.get("decode_tps"), f"speed.{key}.context_sweep.{sz_k}.{kind}[{ti}].decode_tps")
                            pos(tr.get("total_ms"), f"speed.{key}.context_sweep.{sz_k}.{kind}[{ti}].total_ms")

    # Quality
    quality = data["quality"]
    req(set(quality) <= set(PROFILES), "quality contains unknown profile")
    for key, run in quality.items():
        model, sparks, topo = PROFILES[key]
        req(run.get("model") == model and run.get("sparks") == sparks and run.get("topology") == topo,
            f"quality.{key}: hardware/model mismatch")
        check_source(run["source"], {"engine-report", "eval"}, f"quality.{key}")
        fields = set(run) - {"model", "sparks", "topology", "source"}
        req(fields <= {"scores", "exact_match_ar", "reference_scores", "index_v1"}, f"quality.{key}: unexpected keys")
        req("scores" in run, f"quality.{key}: missing scores")
        check_score_map(run["scores"], f"quality.{key}.scores", allow_pct=False)
        if "exact_match_ar" in run:
            req(type(run["exact_match_ar"]) is bool, f"quality.{key}.exact_match_ar must be bool")
        if "reference_scores" in run:
            check_score_map(run["reference_scores"], f"quality.{key}.reference_scores", allow_pct=True)
        if "index_v1" in run:
            iv = run["index_v1"]
            req(isinstance(iv, dict) and set(iv) == {"protocol_sha256", "weights_revision", "quantization"},
                f"quality.{key}.index_v1: invalid keys")
            req(bool(HEX64.match(str(iv["protocol_sha256"]))), f"quality.{key}.index_v1.protocol_sha256 invalid")
            req(bool(HEX40.match(str(iv["weights_revision"]))), f"quality.{key}.index_v1.weights_revision invalid")
            req(isinstance(iv["quantization"], str) and len(iv["quantization"]) > 0, f"quality.{key}.index_v1.quantization invalid")
            req("revision" in run["source"], f"quality.{key}: index_v1 requires source.revision")

    # Readiness Gate
    for key, st in status.items():
        if st == "ready":
            req(key in speed, f"ready profile {key} missing speed")
            req(key in quality and quality[key].get("scores"), f"ready profile {key} missing quality scores")
            model = PROFILES[key][0]
            req(model in refs, f"ready profile {key} missing references")

    print(f"OK: {REPORT.relative_to(ROOT)} validated ({len(speed)} speed, {len(quality)} quality, ready={[k for k,v in status.items() if v=='ready']})")


if __name__ == "__main__":
    try:
        validate()
    except Exception as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
