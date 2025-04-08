#!/bin/bash

# Author: BOULAKIS Paradeisios Alexandros
# Date: 2025-04-07
# Email: paradeisios.boulakis@uliege.be
# Affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging

# Configuration
# NOTE : If you plan to run the 400 parcellation, set njobs to 1 (mem for a job is ~230gb). Else set at 8-10

NJOBS=12

# Parallel parameters
metrics=$(python ./lib/lists/list_metrics.py)
clusters=$(python ./lib/lists/list_clusters.py)
tasks=$(python ./lib/lists/list_tasks.py)
parcels=$(python ./lib/lists/list_parcels.py)
regressions=$(python ./lib/lists/list_regressions.py)

n_metrics=$(wc -w <<< "$metrics")
n_clusters=$(wc -w <<< "$clusters")
n_tasks=$(wc -w <<< "$tasks")
n_regressions=$(wc -w <<< "$regressions")
n_parcels=$(wc -w <<< "$parcels")
total_jobs=$((n_metrics * n_clusters * n_parcels * n_regressions * n_regressions * n_parcels))

echo "This will queue KMeans for $n_metrics metrics with $n_clusters clusters each."
echo "Total jobs: $total_jobs"
echo

# Preview first subject's jobs to ensure you pass the correct arguments
first_metric=$(head -n 1 <<< "$metrics")
echo "Previewing jobs for metric: $first_metric"
echo "----------------------------------------"
parallel --dry-run python run_kmeans.py \
    --metric="$first_metric" --k-clusters {1} --task {2} \
    --parcel {3} --remove-gs {4} --remove-task {5} ::: "$clusters" ::: "$tasks" ::: "$parcels" ::: "$regressions" ::: "$regressions"
echo "----------------------------------------"

# Confirm job execution
read -n 1 -r -p "Would you run ALL jobs? Press Y/y to continue: "
echo

if [[ $REPLY =~ ^[Yy]$ ]]; then

    start_time=$(date +%s)

    echo "Starting work at $(date --iso-8601=minutes)"

    parallel -j "$NJOBS" --joblog ./jobs/kmeans.log --tag --resume \
        python run_kmeans.py \
        --metric {1} --k-clusters {2} --task {3} --remove-gs {4} --remove-task {5} --parcel {6} \
        ::: "$metrics" ::: "$clusters" ::: "$tasks" ::: "$regressions" ::: "$regressions" ::: "$parcels"

    end_time=$(date +%s)  # Capture end time
    duration=$((end_time - start_time))
    hours=$((duration / 3600))
    minutes=$(((duration % 3600) / 60))

    echo "Finished work at $(date --iso-8601=minutes)"
    echo "Total execution time: ${hours}h ${minutes}m"
else
    echo "Job execution canceled."
fi