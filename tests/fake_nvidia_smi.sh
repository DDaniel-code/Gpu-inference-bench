#!/bin/sh
# Stand-in for nvidia-smi on machines without a GPU (used by the tests).
for a in "$@"; do
  case "$a" in
    --query-gpu=name,*) echo "Fake GPU, 0.0, 24000, 0" ;;
    --query-gpu=utilization.gpu,*) echo "87, 20000, 65.5, 60" ;;
    --query-gpu=memory.used) echo "0" ;;
  esac
done
