#!/bin/bash
set -eu
cd /home/abhi/tt-metal
exec /home/abhi/miniforge3/envs/metalium/bin/python experiments/gemma_heuristics_20261110/run.py --queue >> experiments/gemma_heuristics_20261110/generated/queue.log 2>&1
