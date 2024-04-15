bids_root_dir=/data/project/mb_monash/bids
output_dir=/data/project/mb_monash/res/preproc

fs_license_file=/data/project/mb_monash/licenses/license.txt	

random_seed=2024
smoothing_kernel=6
output_space=MNI152NLin2009cAsym
resolution=res-2
n_cpus=8

subj=sub-205

fmriprep-docker $bids_root_dir $output_dir \
participant \
--participant-label $subj \
--fs-license-file $fs_license_file \
--output-spaces=${output_space}:${resolution} \
--n_cpus=$n_cpus \
--random-seed=$random_seed \
--fs-no-reconall \
--write-graph \
-u $( id -u )

for run in 1 2 3 4
do
    # smooth image
    3dmerge -1blur_fwhm $smoothing_kernel \
    -doall \
    -prefix ${output_dir}/${subj}/func/${subj}_task-gonogo_run-0${run}_space-${output_space}_${resolution}_desc-smooth+preproc_bold.nii.gz \
    ${output_dir}/${subj}/func/${subj}_task-gonogo_run-0${run}_space-${output_space}_${resolution}_desc-preproc_bold.nii.gz


    # calculate mean for scaling
    3dTstat -prefix ${output_dir}/${subj}/func/${subj}_task-gonogo_run-0${run}_space-${output_space}_${resolution}_desc-mean_bold.nii.gz \
    ${output_dir}/${subj}/func/${subj}_task-gonogo_run-0${run}_space-${output_space}_${resolution}_desc-smooth+preproc_bold.nii.gz \

    # scale to a mean of 100, so changes are expressed as percentage increase/decrease
    3dcalc -a ${output_dir}/${subj}/func/${subj}_task-gonogo_run-0${run}_space-${output_space}_${resolution}_desc-smooth+preproc_bold.nii.gz \
           -b ${output_dir}/${subj}/func/${subj}_task-gonogo_run-0${run}_space-${output_space}_${resolution}_desc-mean_bold.nii.gz \
           -c ${output_dir}/${subj}/func/${subj}_task-gonogo_run-0${run}_space-${output_space}_${resolution}_desc-brain_mask.nii.gz \
           -expr 'c * min(200, a/b*100)*step(a)*step(b)' \
           -prefix ${output_dir}/${subj}/func/${subj}_task-gonogo_run-0${run}_space-${output_space}_${resolution}_desc-smooth+scaled+preproc_bold.nii.gz 
   
    rm ${output_dir}/${subj}/func/${subj}_task-gonogo_run-0${run}_space-${output_space}_${resolution}_desc-mean_bold.nii.gz

done


: '
for subj in $(ls $bids_root_dir | grep "^sub")
do

fmriprep-docker $bids_root_dir $output_dir \
participant \
--participant-label $subj \
--fs-license-file $fs_license_file \
--n_cpus=$n_cpus \
--random-seed=$random_seed \
--fs-no-reconall \
--write-graph

done
'
