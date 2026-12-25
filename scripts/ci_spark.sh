#!/usr/bin/env bash
# Fuego Hardware, Cross-Model Regression & SparkModelBench CI Gate
# Runs on NVIDIA DGX Spark (GB10, sm_121a) and emits a copy-pasteable PR Proof block:
#   Gate 0: Automatic diff scope classification (muse-only / deepseek-only / shared / gate-scripts / non-engine)
#   Gate 1: Registry/protocol validation + full workspace Rust unit tests (cargo test --workspace)
#   Gate 2: Live HTTP/SSE engine contract suite (bench/test_engine_contract.py)
#   Gate 3: Fast cross-model regression check (5/5 exact AR parity + code_python decode speed within 3% of v1.json)
#   Gate 4: Optional SparkModelBench Protocol 4 lanes (--sparkmodelbench)
#
# Exit status: 0 every required gate ran and passed; 1 INCOMPLETE, a required gate is missing or
# failed (the receipt lists it); 2 the run could not start (arguments, dirty tree, base ref, server).
# Scope and verdict rules live in scripts/ci_gate.py.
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
ALLOW_DIRTY=0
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
        --allow-dirty) ALLOW_DIRTY=1; shift ;;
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

if [[ "$RUN_SMB" -eq 1 && -z "$URL" ]]; then
    echo "ERROR: --sparkmodelbench requires --url http://<host>:<port>" >&2
    exit 2
fi

cd "$REPO"
NVCC="/usr/local/cuda/bin/nvcc" # the path crates/kernels/build.rs uses, often not in PATH
GIT_SHA="$(git rev-parse HEAD)"
GIT_DIRTY="$(git status --porcelain --untracked-files=normal | wc -l | tr -d ' ')"
ARCH="$(uname -m)"
GPU_INFO="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || echo 'none')"
NVCC_VER="$("$NVCC" --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | head -n 1 || echo 'none')"
TIMESTAMP_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

if [[ "$GIT_DIRTY" -ne 0 && "$ALLOW_DIRTY" -eq 0 ]]; then
    echo "ERROR: $GIT_DIRTY uncommitted files; commit them, or pass --allow-dirty for an INCOMPLETE trial run" >&2
    exit 2
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
GATES="$WORK/gates.tsv"
: > "$GATES"
# record GATE passed|failed DETAIL: a gate without a record counts as not run.
record() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$GATES"; }

echo "=== [CI Gate 0: Diff Scope & Required Cross-Model Proofs] ==="
SCOPE_JSON="$(python3 scripts/ci_gate.py scope --base "$BASE_REF")"
echo "Scope: $SCOPE_JSON"
PREFLIGHT=(--url "$URL" --profile "$PROFILE" --max-drop-pct "$MAX_DROP_PCT")
if [[ "$RUN_REGRESSION" -eq 0 ]]; then PREFLIGHT+=(--skip-regression); fi
MODEL_ID="$(python3 scripts/ci_gate.py preflight "${PREFLIGHT[@]}")"
rm -f "$PROOF_OUT"

echo "=== [CI Gate 1: Unit Tests & Registry Validation] ==="
if python3 bench/results/validate.py \
    && python3 -m unittest bench/results/test_validate.py -v \
    && python3 -m unittest scripts/test_ci_gate.py; then
    record registry passed ""
else
    record registry failed "see log"
fi
if [[ "$RUN_CARGO" -eq 1 ]]; then
    if ! command -v cargo >/dev/null 2>&1; then
        echo "WARN: cargo not found in PATH; Rust unit tests did not run." >&2
    elif [[ ! -x "$NVCC" ]]; then
        echo "WARN: $NVCC not found; Rust unit tests did not run." >&2
    elif cargo test --locked --workspace; then
        record cargo passed "workspace"
    else
        record cargo failed "see log"
    fi
fi

if [[ -n "$URL" ]]; then
    echo "=== [CI Gate 2: Live Engine Contract Suite ($URL)] ==="
    CONTRACT_RESULT=passed
    python3 bench/test_engine_contract.py --url "$URL" | tee "$WORK/contract.log" || CONTRACT_RESULT=failed
    CONTRACT_COUNT="$(sed -n 's/^CONTRACT CHECKS: \([0-9]*\/[0-9]*\) passed$/\1/p' "$WORK/contract.log")"
    if [[ -z "$CONTRACT_COUNT" ]]; then
        CONTRACT_RESULT=failed
        CONTRACT_COUNT="suite stopped before its summary"
    elif [[ "${CONTRACT_COUNT%/*}" != "${CONTRACT_COUNT#*/}" || "$CONTRACT_COUNT" == 0/* ]]; then
        CONTRACT_RESULT=failed
    fi
    record contract "$CONTRACT_RESULT" "$CONTRACT_COUNT"

    if [[ "$RUN_REGRESSION" -eq 1 ]]; then
        echo "=== [CI Gate 3: Fast Exact AR Parity (5/5) & Decode Speed Regression Check] ==="
        if ! python3 - "$URL" "$MODEL_ID" "$PROFILE" "$MAX_DROP_PCT" "$REPO/bench/results/v1.json" > "$WORK/regression.tsv" <<'PY'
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
print("parity", "passed" if matched == 5 else "failed", f"{matched}/5 exact AR", sep="\t", flush=True)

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

v1 = json.loads(Path(v1_path).read_text(encoding="utf-8"))
base_tps = float(v1["speed"][profile]["decode"]["code_python"])
delta_pct = 100.0 * (med_tps - base_tps) / base_tps
speed_msg = f"{med_tps:.2f} tok/s vs {profile} baseline {base_tps:.2f} ({delta_pct:+.1f}%)"
if delta_pct < -max_drop_pct:
    print("speed", "failed", f"{speed_msg} exceeds -{max_drop_pct:.1f}% limit", sep="\t")
else:
    print("speed", "passed", speed_msg, sep="\t")
PY
        then
            for gate in parity speed; do
                grep -q "^$gate" "$WORK/regression.tsv" || record "$gate" failed "check stopped with an error, see log"
            done
        fi
        tee -a "$GATES" < "$WORK/regression.tsv"
    fi
fi

if [[ "$RUN_SMB" -eq 1 ]]; then
    echo "=== [CI Gate 4: SparkModelBench Protocol 4 ($SMB_LANES)] ==="
    if [[ ! -d "$SMB_DIR/.git" ]]; then
        git clone --depth 1 --recurse-submodules https://github.com/Enntity/sparkmodelbench.git "$SMB_DIR" || true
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
    if python3 "$SMB_DIR/run.py" \
        --base-url "$URL" \
        --model "$MODEL_ID" \
        --metadata "$SMB_METADATA" \
        --lanes $SMB_LANES \
        --effort "$SMB_EFFORT" \
        --out "$SMB_OUT"; then
        record sparkmodelbench passed "$SMB_LANES"
        echo "SparkModelBench run saved to $SMB_OUT"
    else
        record sparkmodelbench failed "$SMB_LANES"
    fi
fi

python3 scripts/ci_gate.py report --out "$PROOF_OUT" --gates "$GATES" --scope "$SCOPE_JSON" \
    --commit "$GIT_SHA" --dirty "$GIT_DIRTY" --arch "$ARCH" --gpu "$GPU_INFO" --cuda "$NVCC_VER" \
    --timestamp "$TIMESTAMP_UTC" --model "$MODEL_ID" --profile "$PROFILE" --max-drop-pct "$MAX_DROP_PCT"
