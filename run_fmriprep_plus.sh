bids_root_dir=/data/project/mb_monash/bids/rest
output_dir=${bids_root_dir}/derivatives/fmriprep

random_seed=2024
smoothing_kernel=6
output_space=MNI152NLin2009cAsym
resolution=res-2
n_cpus=8


for subj in $(ls $bids_root_dir | grep "^sub")
do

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


# smooth image
3dmerge -1blur_fwhm $smoothing_kernel \
        -doall \
        -prefix ${output_dir}/${subj}/func/${subj}_task-Rest_space-${output_space}_${resolution}_desc-smooth+preproc_bold.nii.gz \
         ${output_dir}/${subj}/func/${subj}_task-Rest_space-${output_space}_${resolution}_desc-preproc_bold.nii.gz

done



