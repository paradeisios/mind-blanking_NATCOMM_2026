#!/bin/bash

# Author: BOULAKIS Paradeisios Alexandros
# Date: 2019-02-19
# Email: paradeisios.boulakis@uliege.be
# Affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging

# paths
BIDS_ROOT_DIR="/data/project/mb_monash/bids"
OUTPUT_DIR="${BIDS_ROOT_DIR}/derivatives/fmriprep"
FS_LICENSE="${BIDS_ROOT_DIR}/derivatives/licenses/license.txt"

# params
OUTPUT_SPACE="MNI152NLin2009cAsym"
RESOLUTION="res-2"
N_CPUS=32
OMP_THREADS=8
MEMORY="128GB"
SEED=2024

SUBJECTS=$(python ./lib/lists/list_subjects.py)

echo "Starting work at $(date --iso-8601=minutes)"

start_time=$(date +%s)  

for subj in $SUBJECTS; do
    echo "Processing subject: $subj"

    fmriprep-docker "$BIDS_ROOT_DIR" "$OUTPUT_DIR" participant \
        --participant-label "$subj" \
        --fs-license-file "$FS_LICENSE" \
        --output-spaces "${OUTPUT_SPACE}:${RESOLUTION}" \
        --ignore slicetiming \
        --random-seed "$SEED" \
        --n_cpus "$N_CPUS" \
        --omp-nthreads "$OMP_THREADS" \
        --mem "$MEMORY" \
        --fs-no-reconall \
        --write-graph \
        -u "$(id -u)"

    echo "Finished processing $subj"
done

end_time=$(date +%s)  # Capture end time
duration=$((end_time - start_time))
hours=$((duration / 3600))
minutes=$(((duration % 3600) / 60))

echo "Finished work at $(date --iso-8601=minutes)"
echo "Total execution time: ${hours}h ${minutes}m"
