%% Supplememntary behavioural data analyses 
% 
% ===========================================
% Data structure (column info)
% test_res
% 1: nblock 
% 2:this_blockcond 
% 3: thiset 
% 4: ntrial 
% 5: this_seq_trial
% 6: TargetID 
% 7: thisresp 
% 8: stimonset 
% 9: FlipSec 
% 10: dur_face_presentation+dur_face_blank 
% 11: thisresptime(1)  
% 12:this_nogo 
% 13: this_go
%
% probe_res
% 1: this_probe 
% 2: this_probetime 
% 3: startProbe 
% 4: endProbe 
% 5: nblock 
% 6: this_blockcond 
% 7: ntrial 
% 8-10: probe_responses -button
% 11-13: probe resp time
% 14-16: probe Q onset time
% 17-19: probe resp
% ==================================================
%% Extracting number of Misses before probe

% Import files
%Dataset = dir('~/Documents/MATLAB/EEG_FMRI/Behav/*.mat');
files   = Dataset;

% Columns 
BLOCK_COL    = 1;  TRIALNUM_COL = 4;  ONSET_COL = 8;  GO_COL = 13;   % test_res
PR_BLOCK_COL = 5;  PR_TRIDX_COL = 7;  MINDSTATE_COL = 17;            % probe_res
timeWindow   = 20;   % seconds

% Create miss dataset
probe_miss    = [];

% Select misses that are due to coding bug (the last trial before each
% probe was coded as miss for the first 12 participant due to bug)
n_buggy_total = 0;                       
buggy_by_subj = zeros(numel(files),1);

for n = 1:numel(files)

    % load particpant data: test_res, probe_res, SubjectInfo
    load(fullfile(files(n).folder, files(n).name)); 
    fprintf('Load participant %s\n', SubjectInfo.subID);

    for nbl = 1:max(probe_res(:,PR_BLOCK_COL)) % select block
        these_probes = probe_res(probe_res(:,PR_BLOCK_COL)==nbl, :);
        these_trials = test_res(test_res(:,BLOCK_COL)==nbl, :);

        for npr = 1:size(these_probes,1) % select probe
            tridx  = these_probes(npr, PR_TRIDX_COL);
            anchor = these_trials(these_trials(:,TRIALNUM_COL)==tridx, :);
            probe_onset = anchor(1, ONSET_COL);

            inWin = these_trials(:,ONSET_COL) >  probe_onset - timeWindow & ...
                    these_trials(:,ONSET_COL) <= probe_onset;
            tw = these_trials(inWin, :); %all trials within time window

            % check: is the directly-before (anchor) trial a coded miss?
            isGo       = ~isnan(tw(:,GO_COL));
            isAnchor   = tw(:,TRIALNUM_COL)==tridx;
            anchorMiss = isGo & tw(:,GO_COL)==0 & isAnchor;
            if any(anchorMiss)
                n_buggy_total    = n_buggy_total + 1;
                buggy_by_subj(n) = buggy_by_subj(n) + 1;
                tw(anchorMiss,:) = [];                 % drop corrupted trial
                isGo = ~isnan(tw(:,GO_COL));           % recompute
            end

            n_go   = sum(isGo);
            n_miss = sum(isGo & tw(:,GO_COL)==0);

            probe_miss = [probe_miss ; ...
                [n nbl npr these_probes(npr,MINDSTATE_COL) ...
                 n_miss n_go size(tw,1) tridx]];
        end
    end
end

fprintf('\n%d probes collected.\n', size(probe_miss,1));
fprintf('Buggy misses found & excluded: %d (across %d subjects).\n', ...
        n_buggy_total, sum(buggy_by_subj>0));

% per-subject breakdown so you can see which participants had the bug
fprintf('\nsubj | buggy misses\n');
for s = find(buggy_by_subj>0)'
    fprintf('%4d | %d\n', s, buggy_by_subj(s));
end

% Drop probes with zero misses
n_before   = size(probe_miss,1);
probe_miss = probe_miss(probe_miss(:,5) > 0, :);
fprintf('Zero-miss probes dropped: %d; %d probes remain.\n', ...
        n_before - size(probe_miss,1), size(probe_miss,1));

% Three probe types (Blank + Don't-recall merged)
ms  = probe_miss(:,4);
mis = probe_miss(:,5);
grp                = nan(size(ms));
grp(ms==1)         = 1;                 % On-task
grp(ms==2)         = 2;                 % Off-task
grp(ms==3 | ms==4) = 3;                 % Blank + Don't remember
titles = {'On-task','Off-task','Blank / Don''t remember'};

% Summary 
fprintf('\n%-26s %8s %12s %5s\n','group','nProbes','meanMisses','max');
for g = 1:3
    fprintf('%-26s %8d %12.2f %5d\n', titles{g}, ...
        sum(grp==g), mean(mis(grp==g)), max(mis(grp==g)));
end

% Plot
edges = 0.5 : 1 : (max(mis)+0.5);       % starts at 0.5 — no zero bin now
figure('Color','w');
for g = 1:3
    subplot(3,1,g);
    histogram(mis(grp==g), edges, 'FaceColor',[0.30 0.50 0.80]);
    title(sprintf('%s  (n = %d probes)', ...
        titles{g}, sum(grp==g)));
    xlabel('Number of misses in 20 s before probe');
    ylabel('Number of occurrence');
    xlim([edges(1) edges(end)]);
end



