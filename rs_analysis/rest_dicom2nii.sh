rest_dicom_dir=/data/project/mb_monash/raw/rest/Download
rest_bids_dir=/data/project/mb_monash/bids/rest


for subj in "$rest_dicom_dir"/*
do
    subj=$(basename "$subj")
    
    subj=${subj/s/}

    mkdir -p "${rest_bids_dir}/sub-${subj}/func"
    mkdir -p "${rest_bids_dir}/sub-${subj}/anat"

    echo "Processed: $subj"

    dcm2niix -z y -f sub-${subj}_task-rest_bold -o ${rest_bids_dir}/sub-${subj}/func ${rest_dicom_dir}/s${subj}/rest

done


