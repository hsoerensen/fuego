#!/usr/bin/env bash
# Fuego Hardware, Cross-Model Regression & SparkModelBench CI Gate
# Runs on NVIDIA DGX Spark (GB10, sm_121a) and emits a copy-pasteable PR Proof block:
#   Gate 0: Automatic diff scope classification (muse-only / deepseek-only / shared / non-engine)
#   Gate 1: Registry/protocol validation + full workspace Rust unit tests (cargo test --workspace)
#   Gate 2: Live 13-check HTTP/SSE engine contract suite (bench/test_engine_contract.py)
#   Gate 3: Fast cross-model regression check (5/5 exact AR parity + code_python decode speed within 3% of v1.json)
#   Gate 4: Optional SparkModelBench Protocol 4 lanes (--sparkmodelbench)
#
# Usage:
#   ./scripts/ci_spark.sh --url http://127.0.0.1:18080 --profile muse1
#   ./scripts/ci_spark.sh --url http://127.0.0.1:18080 --profile deep4-switch --sparkmodelbench
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
URL=""
PROFILE=""
BASE_REF="origin/main"
MAX_DROP_PCT="3.0"
RUN_CARGO=1
RUN_REGRESSION=1
RUN_SMB=0
SMB_DIR="/tmp/sparkmodelbench"
SMB_OUT="/tmp/fuego_smb_ci_out"
SMB_LANES="decode prefill c4 quality needles fidelity"
SMB_EFFORT="low"
SMB_METADATA=""
PROOF_OUT="/tmp/fuego_spark_proof.json"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --url) URL="$2"; shift 2 ;;
        --profile) PROFILE="$2"; shift 2 ;;
        --base) BASE_REF="$2"; shift 2 ;;
        --max-drop-pct) MAX_DROP_PCT="$2"; shift 2 ;;
        --skip-cargo) RUN_CARGO=0; shift ;;
        --skip-regression) RUN_REGRESSION=0; shift ;;
        --sparkmodelbench) RUN_SMB=1; shift ;;
        --smb-dir) SMB_DIR="$2"; shift 2 ;;
        --smb-out) SMB_OUT="$2"; shift 2 ;;
        --smb-lanes) SMB_LANES="$2"; shift 2 ;;
        --smb-effort) SMB_EFFORT="$2"; shift 2 ;;
        --smb-metadata) SMB_METADATA="$2"; shift 2 ;;
        --proof-out) PROOF_OUT="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

cd "$REPO"
GIT_SHA="$(git rev-parse HEAD)"
GIT_DIRTY="$(git status --porcelain | wc -l | tr -d ' ')"
ARCH="$(uname -m)"
GPU_INFO="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || echo 'none')"
NVCC_VER="$(nvcc --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | head -n 1 || echo 'none')"
TIMESTAMP_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

CARGO_STATUS="skipped"
CONTRACT_STATUS="skipped"
PARITY_STATUS="skipped"
SPEED_STATUS="skipped"
SMB_STATUS="skipped"
MODEL_ID=""
VERIFIED_FAMILY=""

echo "=== [CI Gate 0: Diff Scope & Required Cross-Model Proofs] ==="
SCOPE_JSON="$(python3 - "$BASE_REF" <<'PY'
import json, subprocess, sys
base = sys.argv[1]
files = []
for cmd in (["git", "diff", "--name-only", f"{base}...HEAD"], ["git", "diff", "--name-only", "HEAD~1...HEAD"]):
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()
        files = [ln.strip() for ln in out.splitlines() if ln.strip()]
        break
    except Exception:
        continue

muse_only = {
    "crates/model/src/muse.rs",
    "crates/model/src/dflash2.rs",
    "crates/engine/src/server.rs",
    "crates/engine/src/saguaro.rs",
}
ds_only = {
    "crates/model/src/deepseek_v41.rs",
    "crates/model/src/engram.rs",
    "crates/engine/src/ds_server.rs",
}
touches_muse = False
touches_ds = False
touches_shared = False
for f in files:
    if f in muse_only:
        touches_muse = True
    elif f in ds_only:
        touches_ds = True
    elif f.startswith(("crates/kernels/", "crates/rdma/", "crates/spec/", "crates/model/", "crates/engine/")) or f in ("Cargo.toml", "Cargo.lock"):
        touches_shared = True

if touches_shared or (touches_muse and touches_ds):
    scope = "shared"
    required = ["muse", "deepseek"]
elif touches_muse:
    scope = "muse-only"
    required = ["muse"]
elif touches_ds:
    scope = "deepseek-only"
    required = ["deepseek"]
else:
    scope = "non-engine"
    required = []

print(json.dumps({"scope": scope, "required_models": required, "changed_files": len(files)}))
PY
)"
echo "Scope: $SCOPE_JSON"

echo "=== [CI Gate 1: Unit Tests & Registry Validation] ==="
python3 bench/results/validate.py
python3 -m unittest bench/results/test_validate.py -v
if [[ "$RUN_CARGO" -eq 1 ]]; then
    if command -v cargo >/dev/null 2>&1 && command -v nvcc >/dev/null 2>&1; then
        cargo test --workspace
        CARGO_STATUS="passed (workspace)"
    else
        echo "WARN: cargo or nvcc not found on this host; skipping Rust unit tests (pass --skip-cargo to silence)."
    fi
fi

if [[ -n "$URL" ]]; then
    echo "=== [CI Gate 2: Live 13-Check Engine Contract Suite ($URL)] ==="
    MODEL_ID="$(python3 -c "import json,urllib.request; print(json.loads(urllib.request.urlopen('$URL/v1/models',timeout=10).read())['data'][0]['id'])")"
    if [[ "$MODEL_ID" == *"deepseek"* ]]; then
        VERIFIED_FAMILY="deepseek"
    elif [[ "$MODEL_ID" == *"muse"* ]]; then
        VERIFIED_FAMILY="muse"
    fi
    python3 "$REPO/bench/test_engine_contract.py" --url "$URL"
    CONTRACT_STATUS="passed (13/13)"

    if [[ "$RUN_REGRESSION" -eq 1 ]]; then
        echo "=== [CI Gate 3: Fast Exact AR Parity (5/5) & Decode Speed Regression Check] ==="
        REG_OUT="$(python3 - "$URL" "$MODEL_ID" "$PROFILE" "$MAX_DROP_PCT" "$REPO/bench/results/v1.json" <<'PY'
import json, statistics, sys, time, urllib.request
from pathlib import Path

url, model, profile, max_drop_pct_s, v1_path = sys.argv[1:6]
max_drop_pct = float(max_drop_pct_s)

def post(payload, timeout=180):
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data, (time.monotonic() - t0) * 1000.0

# 1. 5/5 Exact Speculative vs Plain AR Greedy Parity
parity_prompts = [
    "Write a concise Python function to check if a number is prime.",
    "Explain in three sentences how TCP congestion control works.",
    "List the first 10 Fibonacci numbers separated by commas.",
    "What is the capital of France and why is it historically significant?",
    "Implement binary search in Rust.",
]
matched = 0
for p in parity_prompts:
    base = {
        "model": model,
        "messages": [{"role": "user", "content": p}],
        "max_tokens": 64,
        "temperature": 0.0,
        "reasoning_effort": "none",
    }
    r_spec, _ = post({**base, "use_spec": True})
    r_ar, _ = post({**base, "use_spec": False})
    c_spec = (r_spec["choices"][0]["message"].get("content") or "")
    c_ar = (r_ar["choices"][0]["message"].get("content") or "")
    if c_spec == c_ar and len(c_spec) > 0:
        matched += 1
if matched != 5:
    raise SystemExit(f"PARITY REGRESSION: {matched}/5 exact AR matches")

# 2. Quick 3-rep code_python 256-token decode speed check vs v1.json baseline
code_prompt = "Write a complete, well-commented Python 3 LRU cache class using a doubly linked list and dictionary, with get and put methods."
tps_runs = []
for _ in range(3):
    r, ms = post({
        "model": model,
        "messages": [{"role": "user", "content": code_prompt}],
        "max_tokens": 256,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "use_spec": True,
    })
    tm = r.get("timings") or {}
    tps = float(tm.get("tok_per_sec") or 0.0)
    if tps <= 0.0:
        ct = int((r.get("usage") or {}).get("completion_tokens") or 0)
        tps = 1000.0 * ct / max(ms, 1.0)
    tps_runs.append(tps)
med_tps = round(statistics.median(tps_runs), 2)

speed_msg = f"{med_tps:.2f} tok/s (no baseline profile specified)"
if profile:
    v1 = json.loads(Path(v1_path).read_text(encoding="utf-8"))
    base_tps = (((v1.get("speed") or {}).get(profile) or {}).get("decode") or {}).get("code_python")
    if base_tps:
        delta_pct = 100.0 * (med_tps - float(base_tps)) / float(base_tps)
        speed_msg = f"{med_tps:.2f} tok/s vs {profile} baseline {float(base_tps):.2f} ({delta_pct:+.1f}%)"
        if delta_pct < -max_drop_pct:
            raise SystemExit(f"SPEED REGRESSION: {speed_msg} exceeds -{max_drop_pct:.1f}% limit")

print(json.dumps({"parity": f"passed ({matched}/5 exact AR)", "speed": speed_msg}))
PY
)"
        PARITY_STATUS="$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['parity'])" "$REG_OUT")"
        SPEED_STATUS="$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['speed'])" "$REG_OUT")"
        echo "Parity: $PARITY_STATUS"
        echo "Speed:  $SPEED_STATUS"
    fi
fi

if [[ "$RUN_SMB" -eq 1 ]]; then
    if [[ -z "$URL" ]]; then
        echo "ERROR: --sparkmodelbench requires --url http://<host>:<port>" >&2
        exit 2
    fi
    echo "=== [CI Gate 4: SparkModelBench Protocol 4 ($SMB_LANES)] ==="
    if [[ ! -d "$SMB_DIR/.git" ]]; then
        git clone --depth 1 --recurse-submodules https://github.com/Enntity/sparkmodelbench.git "$SMB_DIR"
    else
        git -C "$SMB_DIR" pull --ff-only || true
        git -C "$SMB_DIR" submodule update --init --recursive || true
    fi
    if [[ -z "$SMB_METADATA" ]]; then
        SMB_METADATA="/tmp/fuego_smb_meta.json"
        cat > "$SMB_METADATA" <<META
{
  "name": "NVIDIA DGX Spark (Fuego CI)",
  "hardware": "NVIDIA DGX Spark (GB10, 128 GB unified)",
  "engine": "Fuego ${GIT_SHA:0:7}"
}
META
    fi
    rm -rf "$SMB_OUT"
    # shellcheck disable=SC2086
    python3 "$SMB_DIR/run.py" \
        --base-url "$URL" \
        --model "$MODEL_ID" \
        --metadata "$SMB_METADATA" \
        --lanes $SMB_LANES \
        --effort "$SMB_EFFORT" \
        --out "$SMB_OUT"
    SMB_STATUS="passed ($SMB_LANES)"
    echo "SparkModelBench run saved to $SMB_OUT"
fi

python3 - "$PROOF_OUT" "$GIT_SHA" "$GIT_DIRTY" "$ARCH" "$GPU_INFO" "$NVCC_VER" "$TIMESTAMP_UTC" "$MODEL_ID" "$PROFILE" "$VERIFIED_FAMILY" "$SCOPE_JSON" "$CARGO_STATUS" "$CONTRACT_STATUS" "$PARITY_STATUS" "$SPEED_STATUS" "$SMB_STATUS" <<'PY'
import hashlib, json, sys
(
    out_path, sha, dirty, arch, gpu, nvcc, ts, model, profile,
    verified_fam, scope_raw, cargo_st, contract_st, parity_st, speed_st, smb_st,
) = sys.argv[1:]
scope_info = json.loads(scope_raw)
required = scope_info["required_models"]
verified = [verified_fam] if verified_fam else []
pending = [m for m in required if m not in verified]
receipt = {
    "commit": sha,
    "dirty_files": int(dirty),
    "measured_at_utc": ts,
    "diff_scope": scope_info["scope"],
    "required_models": required,
    "verified_models": verified,
    "pending_maintainer_models": pending,
    "arch": arch,
    "gpu": gpu,
    "cuda": nvcc,
    "model": model or None,
    "profile": profile or None,
    "registry_and_validator": "passed",
    "cargo_test": cargo_st,
    "engine_contract_suite": contract_st,
    "exact_ar_parity": parity_st,
    "decode_speed_check": speed_st,
    "sparkmodelbench": smb_st,
}
raw = json.dumps(receipt, indent=2) + "\n"
with open(out_path, "w", encoding="utf-8") as f:
    f.write(raw)
digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
print("\n=== COPY-PASTE SPARK CI PROOF FOR PR ===")
print(f"- Commit: `{sha}` (dirty files: `{dirty}`)")
print(f"- Diff Scope: `{scope_info['scope']}` (required models: `{', '.join(required) or 'none'}`)")
print(f"- Verified Model(s): `{', '.join(verified) or 'none'}` | Pending Maintainer Check: `{', '.join(pending) or 'none'}`")
print(f"- Hardware: `{arch}` / `{gpu}` / CUDA `{nvcc}`")
print(f"- Timestamp (UTC): `{ts}`")
print(f"- Registry & Validator: `passed`")
print(f"- Rust Workspace Tests (`cargo test --workspace`): `{cargo_st}`")
print(f"- Live Contract Suite (`bench/test_engine_contract.py`): `{contract_st}` (model: `{model or 'n/a'}`)")
print(f"- Exact AR Parity: `{parity_st}`")
print(f"- Decode Speed Check: `{speed_st}`")
print(f"- SparkModelBench Protocol 4: `{smb_st}`")
print(f"- Receipt: `{out_path}` (sha256 prefix `{digest}`)")
print("========================================")
PY

echo "=== [ALL FUEGO CI GATES PASSED] ==="
