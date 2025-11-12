#!/bin/bash

SWEEP_CONFIG=$1
SWEEP_TIMES=${2:-3}

echo "Running WandB Sweep locally with:"
echo "  Sweep Config: $SWEEP_CONFIG"
echo "  Sweep Times: $SWEEP_TIMES"
echo ""

for i in $(seq 1 "$SWEEP_TIMES"); do
    echo ">>> Local run $i / $SWEEP_TIMES"
    python ../main-sweep.py --config "$SWEEP_CONFIG"
done
