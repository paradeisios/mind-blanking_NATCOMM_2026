%% 
% Author: BOULAKIS Paradeisios Alexandros
% Date: 27/01/2025
% Description: Script that fits first level model, extracts parameters from
% defined ROI and does second level model stats
% Email: paradeisios.boulakis@uliege.be

%%
% change to your path
addpath C:\Users\mpoul\Documents\coding\matlab\spm12 
addpath C:\Users\mpoul\Documents\coding\matlab\spm12\toolbox\marsbar-0.45

% control to check that you actually have SPM
assert(exist('spm', 'file') == 2, 'SPM is NOT in the MATLAB path.');
%%

% define your subject list
subject_list = {'sub-001','sub-002'}; 

% define ROI names
roi_names = {'ROI_A','ROI_B'};

% define the centers of your ROI
roi_list = [17 -28 -17; 
            30   5  42];

% define the center for every ROI
roi_radius = [5,5];

% a control to check that you have defined all the ROI properly
assert(size(roi_list, 1) == length(roi_radius), 'The number of ROI do no match the length of the radius vector');

% create a storage
out_dir = '/path/to/save';

%%
for roi_center = 1: length(roi_names)
    
    fprintf('Working on ROI %s at coords %i %i %i\n', roi_names{roi_center},roi_list(roi_center,1),roi_list(roi_center,2),roi_list(roi_center,3) );
    
    % create roi
    sphereROI = maroi_sphere(struct('centre', roi_list(roi_center,:), 'radius', roi_radius(roi_center)));
    
    % these are taken directly from online
    outName = fullfile(out_dir, sprintf('ROI_%s_%imm',roi_names{roi_center},roi_radius(roi_center)));
    saveroi(sphereROI, [outName '.mat']);
    save_as_image(sphereROI, [outName '.nii']);
    
    
end



%%

for ii = 1:length(subject_list)
    subject_name = subject_list{ii}; 
    fprintf('Starting subject %s\n', subject_name); 
    
    % Get all subject scans. You need to have 4 of these, for your 4
    % different blocks. This ^w prefix collects files that start with w. If
    % I recall correctly, these are the non-smoothed, normalized files. 
    matlabbatch{1}.cfg_basicio.file_dir.file_ops.file_fplist.dir = '<UNDEFINED>';
    matlabbatch{1}.cfg_basicio.file_dir.file_ops.file_fplist.filter = '^w.*\.nii$'; % here please fix the string to account for participant name as well
    matlabbatch{1}.cfg_basicio.file_dir.file_ops.file_fplist.rec = '<UNDEFINED>';
    
    % Typical SPM model specification
    matlabbatch{2}.spm.stats.fmri_spec.dir = '<UNDEFINED>';
    matlabbatch{2}.spm.stats.fmri_spec.timing.units = '<UNDEFINED>';
    matlabbatch{2}.spm.stats.fmri_spec.timing.RT = '<UNDEFINED>';
    matlabbatch{2}.spm.stats.fmri_spec.timing.fmri_t = 16;
    matlabbatch{2}.spm.stats.fmri_spec.timing.fmri_t0 = 8;
    
    % This draws the data from the file selector. You need to have one for
    % each of your blocks
    matlabbatch{2}.spm.stats.fmri_spec.sess.scans(1) = cfg_dep('File Selector (Batch Mode): Selected Files (^w.*\.nii$)', substruct('.','val', '{}',{1}, '.','val', '{}',{1}, '.','val', '{}',{1}, '.','val', '{}',{1}), substruct('.','files'));
    
    % Same comment as above. You need to have one of each regressors per
    % block
    matlabbatch{2}.spm.stats.fmri_spec.sess.cond(1).name = '<UNDEFINED>';
    matlabbatch{2}.spm.stats.fmri_spec.sess.cond(1).onset = '<UNDEFINED>';
    matlabbatch{2}.spm.stats.fmri_spec.sess.cond(1).duration = '<UNDEFINED>';
    matlabbatch{2}.spm.stats.fmri_spec.sess.cond(1).tmod = 0;
    matlabbatch{2}.spm.stats.fmri_spec.sess.cond(1).pmod = struct('name', {}, 'param', {}, 'poly', {});
    matlabbatch{2}.spm.stats.fmri_spec.sess.cond(1).orth = 1;
    matlabbatch{2}.spm.stats.fmri_spec.sess.cond(2).name = '<UNDEFINED>';
    matlabbatch{2}.spm.stats.fmri_spec.sess.cond(2).onset = '<UNDEFINED>';
    matlabbatch{2}.spm.stats.fmri_spec.sess.cond(2).duration = '<UNDEFINED>';
    matlabbatch{2}.spm.stats.fmri_spec.sess.cond(2).tmod = 0;
    matlabbatch{2}.spm.stats.fmri_spec.sess.cond(2).pmod = struct('name', {}, 'param', {}, 'poly', {});
    matlabbatch{2}.spm.stats.fmri_spec.sess.cond(2).orth = 1;
    matlabbatch{2}.spm.stats.fmri_spec.sess.cond(3).name = '<UNDEFINED>';
    matlabbatch{2}.spm.stats.fmri_spec.sess.cond(3).onset = '<UNDEFINED>';
    matlabbatch{2}.spm.stats.fmri_spec.sess.cond(3).duration = '<UNDEFINED>';
    matlabbatch{2}.spm.stats.fmri_spec.sess.cond(3).tmod = 0;
    matlabbatch{2}.spm.stats.fmri_spec.sess.cond(3).pmod = struct('name', {}, 'param', {}, 'poly', {});
    matlabbatch{2}.spm.stats.fmri_spec.sess.cond(3).orth = 1;
    matlabbatch{2}.spm.stats.fmri_spec.sess.multi = {''};
    matlabbatch{2}.spm.stats.fmri_spec.sess.regress = struct('name', {}, 'val', {});
    matlabbatch{2}.spm.stats.fmri_spec.sess.multi_reg = {''};
    
    % This is the HIGH PASS filter I was discussing
    matlabbatch{2}.spm.stats.fmri_spec.sess.hpf = 128;
    matlabbatch{2}.spm.stats.fmri_spec.fact = struct('name', {}, 'levels', {});
    matlabbatch{2}.spm.stats.fmri_spec.bases.hrf.derivs = [0 0];
    matlabbatch{2}.spm.stats.fmri_spec.volt = 1;
    matlabbatch{2}.spm.stats.fmri_spec.global = 'None';
    matlabbatch{2}.spm.stats.fmri_spec.mthresh = 0.8;
    matlabbatch{2}.spm.stats.fmri_spec.mask = {''};
    matlabbatch{2}.spm.stats.fmri_spec.cvi = 'AR(1)';
    
    % Model fit 
    matlabbatch{3}.spm.stats.fmri_est.spmmat(1) = cfg_dep('fMRI model specification: SPM.mat File', substruct('.','val', '{}',{2}, '.','val', '{}',{1}, '.','val', '{}',{1}), substruct('.','spmmat'));
    matlabbatch{3}.spm.stats.fmri_est.write_residuals = 0;
    matlabbatch{3}.spm.stats.fmri_est.method.Classical = 1;
    
    % Contrast manager. Here, just define your conditions, like ONTASK,
    % OFFTASK, MB etc. You will need to con images for the beta parameters. 
    % Then, you can extract them per person and do your t-tests etc.
    % Alternatively, you can define contrasts, such as ONTASK vs OFFTASK,
    % and do one sample t-tests againt 0. Both yield the same result, but 
    % I find working with the first option easier. To each his own.
    
    matlabbatch{4}.spm.stats.con.spmmat(1) = cfg_dep('Model estimation: SPM.mat File', substruct('.','val', '{}',{3}, '.','val', '{}',{1}, '.','val', '{}',{1}), substruct('.','spmmat'));
    matlabbatch{4}.spm.stats.con.consess{1}.tcon.name = 'ONTASK';
    matlabbatch{4}.spm.stats.con.consess{1}.tcon.weights = 1;
    matlabbatch{4}.spm.stats.con.consess{1}.tcon.sessrep = 'none';
    matlabbatch{4}.spm.stats.con.consess{2}.tcon.name = 'OFFTASK';
    matlabbatch{4}.spm.stats.con.consess{2}.tcon.weights = 1;
    matlabbatch{4}.spm.stats.con.consess{2}.tcon.sessrep = 'none';
    matlabbatch{4}.spm.stats.con.delete = 0;
    
    % Add your run configuration
end

%%

% Check from which images you want to extract data and locate their ID,
% like 1 2 3 4 etc
conn_names = [1,2,3]; 


for ii = 1:length(subject_list)
    for roi_center = 1: length(roi_names)
        for conn_name = 1: length(conn_names)
            % load the beta conn image and the roi binary mask
            image_data = niftiread('path/to/subject/conn/image');
            roi_mask_data = niftiread('path/to/subject/roi/mask/image');
            
            % extract subject and contrast parameters 
            % not the best possible implementation
            % im sure there is a better way in marsbar, but i dont know
            % that software
            
            roi_mask_data = roi_mask_data > 0; 
            extracted_data = image_data(roi_mask_data);
            
            % Average and then save for later use on a second level model
        end
    end
end