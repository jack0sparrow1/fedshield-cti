#!/usr/bin/env bash
# scripts/finish_runs.sh -- finish the outstanding paper-facing sweeps.
#
# Launched DETACHED (see below) because background jobs started from the agent are
# parented to the Claude Code process and die when it restarts. Each step is a separate
# `python` invocation writing its own shard, and every step is guarded with `|| true`
# so one failure cannot abort the rest. Steps are ordered by value: the seed lifts that
# change a paper claim run first, the table-completion arms last.
#
#   nohup bash scripts/finish_runs.sh > logs/finish_runs.log 2>&1 &
#
# Progress: tail -f logs/finish_runs.log ; per-step logs in logs/step_*.log
set -u

REPO="C:/Users/cherr/Documents/PROJECTS/summer-internship/fedshield-cti"
PY="C:/Users/cherr/miniconda3/python.exe"          # conda base, per CLAUDE.md
cd "$REPO" || exit 1
mkdir -p logs results

step () {                                           # step <name> <args...>
  local name="$1"; shift
  echo "=== [$(date '+%H:%M:%S')] START $name"
  "$PY" -u "$@" > "logs/step_${name}.log" 2>&1 || echo "    !! $name FAILED (rc=$?)"
  echo "=== [$(date '+%H:%M:%S')] END   $name"
}

echo "finish_runs starting at $(date)"
"$PY" -c "import sys,torch,sklearn,numpy;print('interp',sys.executable);print('torch',torch.__version__,'sklearn',sklearn.__version__,'numpy',numpy.__version__)"

# ---- 1. competitor seeds 44/45/46 (2 seeds -> 5): the p >= 0.06 problem -------------
step comp_cheap_446 eval/competitor_baselines.py --methods gbdt,rf,fedgnnldp,fedavg_mlp \
     --seeds 44,45,46 --rounds 15 --threads 4 --out results/competitor_s446_cheap.json
step comp_gatsage_446 eval/competitor_baselines.py --methods fedgatsage \
     --seeds 44,45,46 --rounds 15 --threads 4 --out results/competitor_s446_gatsage.json
step comp_graphfedai_446 eval/competitor_baselines.py --methods graphfedai \
     --seeds 44,45,46 --rounds 15 --threads 4 --out results/competitor_s446_graphfedai.json
step comp_fedshield_446 eval/competitor_baselines.py --methods fedshield \
     --seeds 44,45,46 --rounds 15 --threads 4 --out results/competitor_s446_fedshield.json

# ---- 2. ablation seeds 45/46 (3 -> 5) -----------------------------------------------
step ablation_4546 eval/ablation_study.py --arms all --seeds 45,46 --rounds 15 \
     --threads 4 --out results/ablation_seeds_45_46.json

# ---- 3. fedgat_id, the one competitor never run (kNN graph is cached after seed 1) ---
step comp_fedgatid eval/competitor_baselines.py --methods fedgat_id \
     --seeds 42,43,44,45,46 --rounds 15 --threads 4 --out results/competitor_fedgatid.json

# ---- 4. robust-aggregation table completion -----------------------------------------
# One arm per process: both branches call redteam.load_all() (3 HeteroData at once), and
# two of those in one process is what CLAUDE.md warns thrashes 16 GB.
step ra_fltrust_control eval/robust_aggregation_baselines.py --rules fltrust \
     --control-rules fltrust --rounds 10 --threads 4 --resume --skip-done \
     --out results/robust_aggregation.json
step ra_median_control eval/robust_aggregation_baselines.py --rules median \
     --control-rules median --rounds 10 --threads 4 --resume --skip-done \
     --out results/robust_aggregation.json
step ra_trimmed_attacked eval/robust_aggregation_baselines.py --rules trimmed_mean \
     --no-control --rounds 10 --threads 4 --resume --skip-done \
     --out results/robust_aggregation.json
step ra_trimmed_control eval/robust_aggregation_baselines.py --rules trimmed_mean \
     --control-rules trimmed_mean --rounds 10 --threads 4 --resume --skip-done \
     --out results/robust_aggregation.json
# median attacked was produced under the non-conda interpreter; redo it under conda base
# so the file is single-provenance. --resume WITHOUT --skip-done overwrites that arm.
step ra_median_redo eval/robust_aggregation_baselines.py --rules median --no-control \
     --rounds 10 --threads 4 --resume --out results/robust_aggregation.json

echo "finish_runs DONE at $(date)"
