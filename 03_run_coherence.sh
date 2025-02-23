#!/bin/bash

# Author: BOULAKIS Paradeisios Alexandros
# Date: 2025-02-19
# Email: paradeisios.boulakis@uliege.be
# Affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging

# Configuration
NJOBS=32

# Parallel parameters
subjects=$(python ./lib/lists/list_subjects.py)
runs=$(python ./lib/lists/list_runs.py)
parcels=$(python ./lib/lists/list_parcels.py)
regressions=$(python ./lib/lists/list_regressions.py)

n_subjects=$(wc -w <<< "$subjects")
n_runs=$(wc -w <<< "$runs")
n_parcels=$(wc -w <<< "$parcels")
n_regressions=$(wc -w <<< "$regressions")
total_jobs=$((n_subjects * n_runs * n_parcels * n_regressions * n_regressions))

echo "This will queue fMRI coherence extraction for $n_subjects subjects with $n_runs runs."
echo "Total jobs: $total_jobs"
echo

# Preview first subject's jobs to ensure you pass the correct arguments
first_subject=$(head -n 1 <<< "$subjects")
echo "Previewing jobs for subject: $first_subject"
echo "----------------------------------------"
parallel --dry-run python run_coherence.py \
    --subject="$first_subject" --run {1} --parcel {2} \
    --remove-gs {3} --remove-task {4} ::: "$runs" ::: "$parcels" ::: "$regressions" ::: "$regressions"
echo "----------------------------------------"


# Confirm job execution
read -n 1 -r -p "Would you run ALL jobs? Press Y/y to continue: "
echo

if [[ $REPLY =~ ^[Yy]$ ]]; then

    start_time=$(date +%s)

    echo "Starting work at $(date --iso-8601=minutes)"

    parallel -j "$NJOBS" --joblog ./jobs/coherence.log --tag --resume \
        python run_coherence.py \
        --subject {1} --run {2} --parcel {3} --remove-gs {4} --remove-task {5} \
        ::: "$subjects" ::: "$runs" ::: "$parcels" ::: "$regressions" ::: "$regressions"

    end_time=$(date +%s)  # Capture end time
    duration=$((end_time - start_time))
    hours=$((duration / 3600))
    minutes=$(((duration % 3600) / 60))

    echo "Finished work at $(date --iso-8601=minutes)"
    echo "Total execution time: ${hours}h ${minutes}m"
else
    echo "Job execution canceled."
fi