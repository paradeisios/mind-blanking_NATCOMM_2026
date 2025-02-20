#!/bin/bash

# author: BOULAKIS Paradeisios Alexandros
# date: 2019-02-19
# email: paradeisios.boulakis@uliege.be
# affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging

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

echo "Finished work at $(date --iso-8601=minutes)"
echo "All subjects processed!"
