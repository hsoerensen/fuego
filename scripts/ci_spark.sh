#!/usr/bin/env bash
# Fuego Hardware & SparkModelBench CI Gate
# Runs on NVIDIA DGX Spark (GB10, sm_121a) and emits a copy-pasteable PR Proof block:
#   Gate 1: Registry/protocol validation + Rust unit tests (cargo test -p fuego -p fuego-model)
#   Gate 2: Live 13-check HTTP/SSE engine contract suite (bench/test_engine_contract.py)
#   Gate 3: Optional SparkModelBench Protocol 4 lanes (--sparkmodelbench)
#
# Usage:
#   ./scripts/ci_spark.sh --url http://127.0.0.1:18080
#   ./scripts/ci_spark.sh --url http://127.0.0.1:18080 --sparkmodelbench --smb-out /tmp/smb_run
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
URL=""
RUN_CARGO=1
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
        --skip-cargo) RUN_CARGO=0; shift ;;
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
SMB_STATUS="skipped"
MODEL_ID=""

echo "=== [CI Gate 1: Unit Tests & Registry Validation] ==="
python3 bench/results/validate.py
python3 -m unittest bench/results/test_validate.py -v
if [[ "$RUN_CARGO" -eq 1 ]]; then
    if command -v cargo >/dev/null 2>&1 && command -v nvcc >/dev/null 2>&1; then
        cargo test -p fuego -p fuego-model
        CARGO_STATUS="passed"
    else
        echo "WARN: cargo or nvcc not found on this host; skipping Rust unit tests (pass --skip-cargo to silence)."
    fi
fi

if [[ -n "$URL" ]]; then
    echo "=== [CI Gate 2: Live 13-Check Engine Contract Suite ($URL)] ==="
    MODEL_ID="$(python3 -c "import json,urllib.request; print(json.loads(urllib.request.urlopen('$URL/v1/models',timeout=10).read())['data'][0]['id'])")"
    python3 "$REPO/bench/test_engine_contract.py" --url "$URL"
    CONTRACT_STATUS="passed (13/13)"
fi

if [[ "$RUN_SMB" -eq 1 ]]; then
    if [[ -z "$URL" ]]; then
        echo "ERROR: --sparkmodelbench requires --url http://<host>:<port>" >&2
        exit 2
    fi
    echo "=== [CI Gate 3: SparkModelBench Protocol 4 ($SMB_LANES)] ==="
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

python3 - "$PROOF_OUT" "$GIT_SHA" "$GIT_DIRTY" "$ARCH" "$GPU_INFO" "$NVCC_VER" "$TIMESTAMP_UTC" "$MODEL_ID" "$CARGO_STATUS" "$CONTRACT_STATUS" "$SMB_STATUS" <<'PY'
import hashlib, json, sys
out_path, sha, dirty, arch, gpu, nvcc, ts, model, cargo_st, contract_st, smb_st = sys.argv[1:]
receipt = {
    "commit": sha,
    "dirty_files": int(dirty),
    "measured_at_utc": ts,
    "arch": arch,
    "gpu": gpu,
    "cuda": nvcc,
    "model": model or None,
    "registry_and_validator": "passed",
    "cargo_test": cargo_st,
    "engine_contract_suite": contract_st,
    "sparkmodelbench": smb_st,
}
raw = json.dumps(receipt, indent=2) + "\n"
with open(out_path, "w", encoding="utf-8") as f:
    f.write(raw)
digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
print("\n=== COPY-PASTE SPARK CI PROOF FOR PR ===")
print(f"- Commit: `{sha}` (dirty files: `{dirty}`)")
print(f"- Hardware: `{arch}` / `{gpu}` / CUDA `{nvcc}`")
print(f"- Timestamp (UTC): `{ts}`")
print(f"- Registry & Validator: `passed`")
print(f"- Rust Unit Tests (`cargo test -p fuego -p fuego-model`): `{cargo_st}`")
print(f"- Live Contract Suite (`bench/test_engine_contract.py`): `{contract_st}` (model: `{model or 'n/a'}`)")
print(f"- SparkModelBench Protocol 4: `{smb_st}`")
print(f"- Receipt: `{out_path}` (sha256 prefix `{digest}`)")
print("========================================")
PY

echo "=== [ALL FUEGO CI GATES PASSED] ==="
