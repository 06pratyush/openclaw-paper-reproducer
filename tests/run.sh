#!/usr/bin/env bash
# Run every test class at the same time. Usage: tests/run.sh [python]
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=harness
python=${1:-python3} failed=0 pids=()
for file in tests/test_*.py; do
  module=tests.$(basename "$file" .py)
  for class in $(grep -E '^class .*unittest.TestCase' "$file" | sed -E 's/class ([A-Za-z]+).*/\1/'); do
    { out=$("$python" -m unittest "$module.$class" 2>&1); code=$?; echo "$class: $(tail -1 <<<"$out")"; [ $code = 0 ] || { echo "$out"; exit 1; }; } &
    pids+=($!)
  done
done
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit $failed
