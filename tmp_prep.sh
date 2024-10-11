bids_root_dir=/data/project/mb_monash/bids
output_dir=${bids_root_dir}/derivatives/fmriprep

random_seed=2024
smoothing_kernel=6
output_space=MNI152NLin2009cAsym
resolution=res-2
n_cpus=8


subj=sub-205

fmriprep-docker $bids_root_dir $output_dir \
participant \
--participant-label $subj \
--fs-license-file=${bids_root_dir}/derivatives/licenses/license.txt \
--output-spaces=${output_space}:${resolution} \
--n_cpus=$n_cpus \
--random-seed=$random_seed \
--fs-no-reconall \
--write-graph \
-u $( id -u )

