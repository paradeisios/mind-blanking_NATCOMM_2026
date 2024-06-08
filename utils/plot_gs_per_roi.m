addpath('/home/boulakispar/dev/tbox/matlab/BrainNetViewer');
res_dir = '/data/project/mb_monash/bids/derivatives/analysis/global_signal';
params = '/home/boulakispar/Documents/GitLab/mb_monash/utils/plotter/brainnet_params.mat';

parcels = [100];
lags = [0 1 2];


brain_img = '/home/boulakispar/dev/tbox/matlab/BrainNetViewer/Data/SurfTemplate/BrainMesh_Ch2.nv';

for parcel=parcels
    for lag=lags
        files= dir(fullfile(res_dir, sprintf('parcel_%d',parcel),sprintf('lag_%d',lag), sprintf('*_gs_per_roi_mental_lag_%d_parcel_%d.nii.gz',lag,parcel)));
        directoryNames = {files.name};
        for name=directoryNames
            s = split(name,'_');
            scontrast = s{1};
            img = fullfile(res_dir,sprintf('parcel_%d',parcel),sprintf('lag_%d',lag),name);
            out_name = fullfile(res_dir,sprintf('parcel_%d',parcel),sprintf('lag_%d',lag), sprintf('%s_gs_per_roi_mental_lag_%d_parcel_%d.png',scontrast,lag,parcel));
            BrainNet_MapCfg(brain_img,img{1},params,out_name)
        end
    end
end


for parcel=parcels
    for lag=lags
        files= dir(fullfile(res_dir, sprintf('parcel_%d',parcel),sprintf('lag_%d',lag), sprintf('*_gs_per_roi_alert_lag_%d_parcel_%d.nii.gz',lag,parcel)));
        directoryNames = {files.name};
        for name=directoryNames
            s = split(name,'_');
            scontrast = s{1};
            img = fullfile(res_dir,sprintf('parcel_%d',parcel),sprintf('lag_%d',lag),name);
            out_name = fullfile(res_dir,sprintf('parcel_%d',parcel),sprintf('lag_%d',lag),  sprintf('%s_gs_per_roi_alert_lag_%d_parcel_%d.png',scontrast,lag,parcel));
            BrainNet_MapCfg(brain_img,img{1},params,out_name)
        end
    end
end
