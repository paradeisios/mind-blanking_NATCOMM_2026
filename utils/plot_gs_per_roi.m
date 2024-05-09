addpath('/home/boulakispar/dev/tbox/matlab/BrainNetViewer');
res_dir = '/data/project/mb_monash/bids/derivatives/analysis/global_signal';
params = '/home/boulakispar/Documents/GitLab/mb_monash/brainnet_params.mat';

parcels = [100 300 600 1000];
lags = [0 1 2];

brain_img = '/home/boulakispar/dev/tbox/matlab/BrainNetViewer/Data/SurfTemplate/BrainMesh_Ch2.nv';

for parcel=parcels
    for lag=lags
        files= dir(fullfile(res_dir,sprintf('*_global_signal_norm_t_parcel_%d_lag_%d.nii',parcel,lag)));
        directoryNames = {files.name};
        for name=directoryNames
            s = split(name,'_');
            scontrast = s{1};
            img = fullfile(res_dir,name);
            out_name = fullfile(res_dir,sprintf('%s_global_signal_t_parcel_%d_lag_%d.png',scontrast,parcel,lag));
            BrainNet_MapCfg(brain_img,img{1},params,out_name)
        end
    end
end



