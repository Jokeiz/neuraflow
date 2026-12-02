#!/bin/bash
# Run inside a solver container (modal container exec <id> -- bash -lc "$(cat scripts/peek_solver.sh)")
for d in /tmp/work/*/; do
  echo "case: $d"
  if [ -f "$d/log.simpleFoam" ]; then
    echo "iterations so far: $(grep -c '^Time = ' "$d/log.simpleFoam")"
    grep 'ExecutionTime' "$d/log.simpleFoam" | tail -n 1
    tail -n 1 "$d"/postProcessing/forceCoeffs1/0/coefficient*.dat 2>/dev/null
  else
    ls "$d"
  fi
done
echo "cpus visible: $(nproc)"
