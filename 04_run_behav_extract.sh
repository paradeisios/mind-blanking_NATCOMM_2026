#!/bin/bash

# Author: BOULAKIS Paradeisios Alexandros
# Date: 2025-02-19
# Email: paradeisios.boulakis@uliege.be
# Affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging

# Configuration
NJOBS=60

# Parallel parameters
subjects=$(python ./lib/lists/list_subjects.py)
runs=$(python ./lib/lists/list_runs.py)
lags=$(python ./lib/lists/list_lags.py)

n_subjects=$(wc -w <<< "$subjects")
n_runs=$(wc -w <<< "$runs")
n_lags=$(wc -w <<< "$lags")
total_jobs=$((n_subjects * n_runs * n_lags))

echo "This will queue behavioral extraction for $n_subjects subjects with $n_runs runs."
echo "Total jobs: $total_jobs"
echo

# Preview first subject's jobs to ensure you pass the correct arguments
first_subject=$(head -n 1 <<< "$subjects")
echo "Previewing jobs for subject: $first_subject"
echo "----------------------------------------"
parallel --dry-run python run_behav_extract.py \
    --subject="$first_subject" --run {1} --lag {2} ::: "$runs" ::: "$lags" 
echo "----------------------------------------"

# Confirm job execution
read -n 1 -r -p "Would you run ALL jobs? Press Y/y to continue: "
echo

if [[ $REPLY =~ ^[Yy]$ ]]; then

    start_time=$(date +%s)

    echo "Starting work at $(date --iso-8601=minutes)"

    parallel -j "$NJOBS" --joblog ./jobs/behavioral.log --tag --resume \
        python run_behav_extract.py \
        --subject {1} --run {2} --lag {3}  \
        ::: "$subjects" ::: "$runs" ::: "$lags" 

    end_time=$(date +%s)  # Capture end time
    duration=$((end_time - start_time))
    hours=$((duration / 3600))
    minutes=$(((duration % 3600) / 60))

    echo "Finished work at $(date --iso-8601=minutes)"
    echo "Total execution time: ${hours}h ${minutes}m"
else
    echo "Job execution canceled."
fi