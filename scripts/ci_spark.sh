#!/usr/bin/env bash
# Fuego Hardware & SparkModelBench CI Gate
# Runs on NVIDIA DGX Spark (GB10, sm_121a):
#   Gate 1: Rust unit tests (cargo test -p fuego -p fuego-model) + registry/protocol validation
#   Gate 2: Live 13-check HTTP/SSE engine contract suite (bench/test_engine_contract.py)
#   Gate 3: Optional SparkModelBench Protocol 4 lanes (--sparkmodelbench)
#
# Usage:
#   ./scripts/ci_spark.sh --url http://127.0.0.1:18080
#   ./scripts/ci_spark.sh --url http://127.0.0.1:18080 --sparkmodelbench --smb-dir /tmp/sparkmodelbench --smb-out /tmp/smb_run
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
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

echo "=== [CI Gate 1: Unit Tests & Registry Validation] ==="
cd "$REPO"
python3 bench/results/validate.py
python3 -m unittest bench/results/test_validate.py -v
if [[ "$RUN_CARGO" -eq 1 ]]; then
    if command -v cargo >/dev/null 2>&1 && command -v nvcc >/dev/null 2>&1; then
        cargo test -p fuego -p fuego-model
    else
        echo "WARN: cargo or nvcc not found on this host; skipping Rust unit tests (pass --skip-cargo to silence)."
    fi
fi

if [[ -n "$URL" ]]; then
    echo "=== [CI Gate 2: Live 13-Check Engine Contract Suite ($URL)] ==="
    python3 "$REPO/bench/test_engine_contract.py" --url "$URL"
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
    MODEL_ID="$(python3 -c "import json,urllib.request; print(json.loads(urllib.request.urlopen('$URL/v1/models',timeout=10).read())['data'][0]['id'])")"
    if [[ -z "$SMB_METADATA" ]]; then
        SMB_METADATA="/tmp/fuego_smb_meta.json"
        cat > "$SMB_METADATA" <<META
{
  "name": "NVIDIA DGX Spark (Fuego CI)",
  "hardware": "NVIDIA DGX Spark (GB10, 128 GB unified)",
  "engine": "Fuego $(git rev-parse --short HEAD)"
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
    echo "SparkModelBench run saved to $SMB_OUT"
fi

echo "=== [ALL FUEGO CI GATES PASSED] ==="
