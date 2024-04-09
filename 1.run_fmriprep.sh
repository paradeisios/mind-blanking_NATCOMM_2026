bids_root_dir=/data/project/mb_monash/bids
output_dir=/data/project/mb_monash/preproc
work_dir=/data/project/mb_monash/tmp

fs_license_file=/data/project/mb_monash/licenses/license.txt	

random_seed=2024

n_cpus=8

for subj in $(ls $bids_root_dir | grep "^sub")
do

fmriprep-docker $bids_root_dir $output_dir \
participant \
--participant-label $subj \
--fs-license-file $fs_license_file \
--n_cpus=$n_cpus \
--random-seed=$random_seed \
--fs-no-reconall \
--work-dir=$work_dir \
--write-graph

done
