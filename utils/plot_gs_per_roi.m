addpath(genpath('/home/boulakispar/dev/tbox/matlab/BrainNetViewer'));
res_dir = '/data/project/mb_monash/bids/derivatives/analysis/global_signal';
params = "/home/boulakispar/Documents/GitLab/mb_monash/utils/plotter/brainnet_params.mat";

parcels = [100];
lags = [0 1 2];
gs_included = ["False"];
fit_events = ["True","False"];

brain_img = '/home/boulakispar/dev/tbox/matlab/BrainNetViewer/Data/SurfTemplate/BrainMesh_Ch2.nv';

for gs=gs_included
    
    for fit=fit_events
        
        for parcel=parcels
            
            for lag=lags
                
                files= dir(fullfile(res_dir, ...
                                    sprintf('parcel_%d',parcel), ...
                                    sprintf('gs_%s',gs), ...
                                    sprintf('fit_events_%s',fit), ...
                                    sprintf('lag_%d',lag), ...
                                    sprintf('*_gs_per_roi_mental_lag_%d_parcel_%d_gs_%s_fit_events_%s.nii.gz',lag,parcel,gs,fit)));
                                
                directoryNames = {files.name};
                
                for name=directoryNames
                    
                    s = split(name,'_');
                    
                    scontrast = s{1};
                    
                    img = fullfile(res_dir, ...
                                   sprintf('parcel_%d',parcel), ...
                                   sprintf('gs_%s',gs), ...
                                   sprintf('fit_events_%s',fit), ...
                                   sprintf('lag_%d',lag), ...
                                   name);
                    
                    out_name = fullfile(res_dir, ...
                                        sprintf('parcel_%d',parcel), ...
                                        sprintf('gs_%s',gs), ...
                                        sprintf('fit_events_%s',fit), ...
                                        sprintf('lag_%d',lag), ...
                                        sprintf('%s_gs_per_roi_mental_lag_%d_parcel_%d_gs_%s_fit_events_%s.png',scontrast,lag,parcel,gs,fit));
                    
                    img_data = double(niftiread(img{1}));
                    minx = min(img_data(:)) - 0.001;
                    maxx = max(img_data(:)) + 0.001;
                    
                    winner = max([abs(minx),maxx]);
             
                    
                    load(params)
                    EC.vol.px = winner;
                    EC.vol.nx = -winner;
           
                    save(params,'EC');
              
                    
                    BrainNet_MapCfg(brain_img,img{1},params,out_name)
                end
            end
        end
    end
end

for gs=gs_included
    
    for fit=fit_events
        
        for parcel=parcels
            
            for lag=lags
                
                files= dir(fullfile(res_dir, ...
                                    sprintf('parcel_%d',parcel), ...
                                    sprintf('gs_%s',gs), ...
                                    sprintf('fit_events_%s',fit), ...
                                    sprintf('lag_%d',lag), ...
                                    sprintf('*_gs_per_roi_alert_lag_%d_parcel_%d_gs_%s_fit_events_%s.nii.gz',lag,parcel,gs,fit)));
                                
                directoryNames = {files.name};
                
                for name=directoryNames
                    
                    s = split(name,'_');
                    
                    scontrast = s{1};
                    
                    img = fullfile(res_dir, ...
                                   sprintf('parcel_%d',parcel), ...
                                   sprintf('gs_%s',gs), ...
                                   sprintf('fit_events_%s',fit), ...
                                   sprintf('lag_%d',lag), ...
                                   name);
                    
                    out_name = fullfile(res_dir, ...
                                        sprintf('parcel_%d',parcel), ...
                                        sprintf('gs_%s',gs), ...
                                        sprintf('fit_events_%s',fit), ...
                                        sprintf('lag_%d',lag), ...
                                        sprintf('%s_gs_per_roi_alert_lag_%d_parcel_%d_gs_%s_fit_events_%s.png',scontrast,lag,parcel,gs,fit));
                                 
                    img_data = double(niftiread(img{1}));
                    minx = min(img_data(:)) - 0.001;
                    maxx = max(img_data(:)) + 0.001;
                    
                    winner = max([abs(minx),maxx]);
             
                    
                    load(params)
                    EC.vol.px = winner;
                    EC.vol.nx = -winner;
                    save(params,'EC');

                    
                    BrainNet_MapCfg(brain_img,img{1},params,out_name)
                end
            end
        end
    end
end

