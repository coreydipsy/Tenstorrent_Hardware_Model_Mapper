#!/bin/bash
set -eu
cd /home/abhi/tt-metal
exec /home/abhi/miniforge3/envs/metalium/bin/python experiments/workload_size_20261105/run.py --queue >> experiments/workload_size_20261105/generated/queue.log 2>&1
