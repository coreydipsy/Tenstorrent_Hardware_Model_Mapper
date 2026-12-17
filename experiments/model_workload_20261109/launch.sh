#!/bin/bash
set -eu
cd /home/abhi/tt-metal
exec >> experiments/model_workload_20261109/generated/queue.log 2>&1
/home/abhi/miniforge3/envs/metalium/bin/python experiments/model_workload_20261109/run.py --queue
MODEL_WORKLOAD_PLOTS=1 PYTHONPATH=/tmp/dp-presentation-deps MPLCONFIGDIR=/tmp/max-tp-export-mpl /home/abhi/miniforge3/envs/metalium/bin/python experiments/autoshard_plot_labels_20261109/build.py > experiments/model_workload_20261109/generated/plot_build.log 2>&1
