#!/bin/bash
# Parallel shard runner: launches groups in parallel processes on the shared T4.
# usage: bash experiments/run_shard.sh [seeds]
set -u
cd "$(dirname "$0")/.."
SEEDS="${1:-42,43,44}"
mkdir -p results/logs
# shard ordering: heavy groups spread across shards
declare -A SHARDS
SHARDS[0]="exp1_baseline"
SHARDS[1]="exp2_delay"
SHARDS[2]="exp4_contam"
SHARDS[3]="exp5_scarce exp7_mission2 exp3_nolabel"
SHARDS[4]="exp8_storage exp_ablation exp_trigger"
for i in 0 1 2 3 4; do
  for grp in ${SHARDS[$i]}; do
    nohup python experiments/run_matrix.py --only "$grp" --seeds "$SEEDS" \
      > "results/logs/shard${i}_${grp}.log" 2>&1 &
    echo "shard$i grp=$grp pid=$!"
    sleep 2
  done
  # stagger shard starts
  sleep 5
done
wait
echo "all shards done"
