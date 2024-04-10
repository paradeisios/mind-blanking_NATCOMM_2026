bids_root_dir=/data/project/mb_monash/bids
output_dir=/data/project/mb_monash/preproc
work_dir=/data/project/mb_monash/tmp

smoothing_kernel=6

#for subj in $(ls $bids_root_dir | grep "^sub")
for subj in sub-205 sub-206
do 
    echo $subj
    for run in 1 2 3 4
    do
  	3dmerge -1blur_fwhm $smoothing_kernel \
		-doall \
		-prefix ${output_dir}/${subj}/func/${subj}_task-gonogo_run-0${run}_space-MNI152NLin2009cAsym_desc-preproc+smooth_bold.nii.gz \
                ${output_dir}/${subj}/func/${subj}_task-gonogo_run-0${run}_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz
	
    done
done
