#!/bin/bash

bids_root_dir=/data/project/mb_monash/bids
output_dir=${bids_root_dir}/derivatives/fmriprep

output_space=MNI152NLin2009cAsym
resolution=res-2

# for subj in $(ls $bids_root_dir | grep "^sub")
# do
subj=sub-206
fmriprep-docker $bids_root_dir $output_dir participant \
--participant-label $subj \
--fs-license-file=${bids_root_dir}/derivatives/licenses/license.txt \
--output-spaces=${output_space}:${resolution} \
--ignore slicetiming \
--random-seed=2024 \
--n_cpus=32 \
--omp-nthreads=8 \
--mem 128GB \
--fs-no-reconall \
--n_cpus=32 \
--write-graph \
-u $( id -u )
