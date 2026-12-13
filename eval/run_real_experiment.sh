#!/usr/bin/env bash
# Full real-model experiment. Requires LINGSUAN_API_KEY (or pass --key-env/--base-url/--model through the env below).
# Output: runs/real-test-<config>-r<k>/, runs/real-train-full/, runs/lessons.jsonl, runs/real-test-evolve-r<k>/
set -u
cd "$(dirname "$0")/.."
ARGS="--workers 4"
run() { python -m eval.run_eval run "$@" $ARGS > /dev/null; echo "done: $*"; }
[ -d runs/real-test-baseline-r1 ] || run --config baseline --split test --out runs/real-test-baseline-r1
[ -d runs/real-test-guard-r1 ]    || run --config guard    --split test --out runs/real-test-guard-r1
run --config full --split test --out runs/real-test-full-r1
for k in 2 3; do
  run --config baseline --split test --out runs/real-test-baseline-r$k
  run --config guard    --split test --out runs/real-test-guard-r$k
  run --config full     --split test --out runs/real-test-full-r$k
done
run --config full --split train --out runs/real-train-full
python -m eval.run_eval distill --traj runs/real-train-full/trajectories.jsonl --out runs/lessons.jsonl
for k in 1 2 3; do
  run --config evolve --split test --out runs/real-test-evolve-r$k --lessons runs/lessons.jsonl
done
python -m eval.run_eval retrieval > runs/memory-retrieval.json
echo ALL_DONE
