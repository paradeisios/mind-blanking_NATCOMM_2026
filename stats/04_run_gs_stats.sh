#!/bin/bash

# Author: BOULAKIS Paradeisios Alexandros
# Date: 2025-03-14
# Email: paradeisios.boulakis@uliege.be
# Affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging

# Configuration
NJOBS=32

# Parallel parameters
parcels=$(python ../lib/lists/list_parcels.py)
regressions=$(python ../lib/lists/list_regressions.py)
lags=$(python ../lib/lists/list_lags.py)

n_parcels=$(wc -w <<< "$parcels")
n_regressions=$(wc -w <<< "$regressions")
n_lags=$(wc -w <<< "$lags")
total_jobs=$((n_parcels * n_regressions * n_regressions * n_lags))

echo "This will queue GS stats."
echo "Total jobs: $total_jobs"
echo

# Preview first subject's jobs to ensure you pass the correct arguments
first_lag=$(head -n 1 <<< "$lags")
echo "Previewing jobs for lag: $first_subject"
echo "----------------------------------------"
parallel --dry-run Rscript run_gs_stats.R  \
    --lag="$first_lag" --parcel {1} --remove-gs {2} \
    --remove-task {3} ::: "$parcels" ::: "$regressions" ::: "$regressions"
echo "----------------------------------------"

# Confirm job execution
read -n 1 -r -p "Would you run ALL jobs? Press Y/y to continue: "
echo

if [[ $REPLY =~ ^[Yy]$ ]]; then

    start_time=$(date +%s)

    echo "Starting work at $(date --iso-8601=minutes)"

    parallel -j "$NJOBS" --joblog ../jobs/gs_stats.log --tag --resume \
        Rscript run_gs_stats.R \
        --parcel {1} --remove-gs {2} --remove-task {3} --lag {4} \
        ::: "$parcels" ::: "$regressions" ::: "$regressions" ::: "$lags"

    end_time=$(date +%s)  # Capture end time
    duration=$((end_time - start_time))
    hours=$((duration / 3600))
    minutes=$(((duration % 3600) / 60))

    echo "Finished work at $(date --iso-8601=minutes)"
    echo "Total execution time: ${hours}h ${minutes}m"
else
    echo "Job execution canceled."
fi

