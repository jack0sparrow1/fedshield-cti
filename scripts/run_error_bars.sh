#!/usr/bin/env bash
# Run the remaining error-bar / robustness jobs on a STABLE machine (this repo's dev box
# tears down background jobs every ~25-55 min, so these multi-hour runs must run elsewhere).
#
# Prereq: the conda `base` env (torch 2.6 / PyG 2.8) and the built graphs under
#   data/graphs/NF-ToN-IoT-v3/ and data/graphs/NF-ToN-IoT-v2/.
# Usage (from the repo root):
#   PY=python bash scripts/run_error_bars.sh            # or set PY to your env's python
#   # ~10-11 h total, sequential. Safe to Ctrl-C and re-run: each step is resumable.
#
# It is RESUMABLE:
#   - each byzantine run writes its JSON at completion and is skipped on re-run;
#   - each federated_seeds run checkpoints after every seed and resumes the rest.
# When it finishes, hand the new JSONs back and they get folded into RESULTS + the paper:
#   eval/m1_cyber/byzantine_detection_results_attacker{A,C}.json
#   eval/m1_cyber/byzantine_detection_results_v2_attacker{A,C}.json
#   eval/m1_cyber/federated_seeds_results{,_v2}.json

set +e
PY="${PY:-python}"
cd "$(dirname "$0")/.." || exit 1
echo "Using python: $($PY --version 2>&1)  |  cwd: $(pwd)"

run() {  # run() <output.json> <python-args...>   (skips if output already exists)
  local out="$1"; shift
  if [ -f "$out" ]; then echo "SKIP (exists): $out"; return; fi
  echo "=== [$(date)] $* ==="
  "$PY" -u "$@"
}

# --- Byzantine detection: attackers A and C (v3 + v2); attacker B is the existing headline ---
run eval/m1_cyber/byzantine_detection_results_attackerA.json \
    eval/m1_cyber/byzantine_detection.py --dataset NF-ToN-IoT-v3 --attacker A --rounds 20 --no-control \
    --out eval/m1_cyber/byzantine_detection_results_attackerA.json
run eval/m1_cyber/byzantine_detection_results_attackerC.json \
    eval/m1_cyber/byzantine_detection.py --dataset NF-ToN-IoT-v3 --attacker C --rounds 20 --no-control \
    --out eval/m1_cyber/byzantine_detection_results_attackerC.json
run eval/m1_cyber/byzantine_detection_results_v2_attackerA.json \
    eval/m1_cyber/byzantine_detection.py --dataset NF-ToN-IoT-v2 --attacker A --rounds 20 --no-control \
    --out eval/m1_cyber/byzantine_detection_results_v2_attackerA.json
run eval/m1_cyber/byzantine_detection_results_v2_attackerC.json \
    eval/m1_cyber/byzantine_detection.py --dataset NF-ToN-IoT-v2 --attacker C --rounds 20 --no-control \
    --out eval/m1_cyber/byzantine_detection_results_v2_attackerC.json

# --- Federated 5-seed error bars (per-seed checkpoint/resume in the out file) ---
echo "=== [$(date)] federated 5-seed v3 (seeds 42-46) ==="
"$PY" -u eval/m1_cyber/federated_seeds.py --dataset NF-ToN-IoT-v3 --seeds 42 43 44 45 46 \
    --out eval/m1_cyber/federated_seeds_results.json
echo "=== [$(date)] federated 5-seed v2 (seeds 42-46) ==="
"$PY" -u eval/m1_cyber/federated_seeds.py --dataset NF-ToN-IoT-v2 --seeds 42 43 44 45 46 \
    --out eval/m1_cyber/federated_seeds_results_v2.json

echo "=== [$(date)] ALL DONE. Hand the 6 JSONs back for integration into RESULTS + paper. ==="
