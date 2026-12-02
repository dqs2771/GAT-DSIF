%% GET DSIF INPUT GEOMETRY
clear all
% close all  % <-- commented out to avoid closing figures in headless
clc

dsif_id = 41;

data_suite = 'NU_DATA_061826_brett';
base_data_dir = fullfile('NU_data', data_suite);


if dsif_id <= 5
    NU_DATA_ID = 1;
elseif dsif_id > 5 && dsif_id <= 10
    NU_DATA_ID = 2;
elseif dsif_id > 10 && dsif_id <= 15
    NU_DATA_ID = 3;
elseif dsif_id > 15 && dsif_id <= 20
    NU_DATA_ID = 4;
elseif dsif_id > 20 && dsif_id <= 25
    NU_DATA_ID = 5;

elseif dsif_id > 30 && dsif_id <= 35
    NU_DATA_ID = 7;

elseif dsif_id > 35 && dsif_id <= 40
    NU_DATA_ID = 8;
    
elseif dsif_id > 40 && dsif_id <= 45
    NU_DATA_ID = 9;

elseif dsif_id > 50 && dsif_id <=55
    NU_DATA_ID = 11;

elseif dsif_id >55 && dsif_id <=60
    NU_DATA_ID = 12;

elseif dsif_id >60 && dsif_id <=65
    NU_DATA_ID = 13;

end

if NU_DATA_ID == 1
    %PRED = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('deltaz_pred_%d.csv', dsif_id));
    CAD = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Gogg%d.STL', dsif_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Part%d', dsif_id), 'iterations');
elseif NU_DATA_ID == 2
    part_id = dsif_id - 5;
    %PRED = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('deltaz_pred_%d.csv', cone_id));
    CAD = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Cone%d.STL', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');
elseif NU_DATA_ID == 3
    part_id = dsif_id - 10;
    %PRED = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('deltaz_pred_%d.csv', pyramind_id));
    CAD = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Pyramid%d.STL', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');
elseif NU_DATA_ID == 4
    part_id = dsif_id - 15;
    %PRED = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('deltaz_pred_%d.csv', funn_id));
    CAD = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Funn%d.STL', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');
elseif NU_DATA_ID == 5
    part_id = dsif_id - 20;
    %PRED = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('deltaz_pred_%d.csv', part_id));
    %filePath = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('ABOWL%d.csv', abowl_id));
    CAD = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID+1), sprintf('Oval%d.STL', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');
elseif NU_DATA_ID == 6
    part_id = dsif_id - 25;
    %PRED = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('deltaz_pred_%d.csv', oval_id));
    CAD = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('OVAL%d.STL', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');

elseif NU_DATA_ID == 7
    part_id = dsif_id - 30;
    CAD = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), 'GNN_DATA', sprintf('Bird%d.STL', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');

elseif NU_DATA_ID == 8
    part_id = dsif_id - 35;
    CAD = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), 'GNN_DATA', sprintf('Triangle%d.STL', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');

elseif NU_DATA_ID == 9
    part_id = dsif_id - 40;
    CAD = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), 'GNN_DATA', sprintf('Machina%d.stl', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');

elseif NU_DATA_ID == 11
    part_id = dsif_id-50;
    CAD = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), 'GNN_DATA', sprintf('Hexagon%d.STL', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');

elseif NU_DATA_ID == 12
    part_id = dsif_id-55;
    %PRED = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('deltaz_pred_%d.csv', oval_id));
    CAD = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), 'GNN_DATA', sprintf('GOGG%d.STL', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');

elseif NU_DATA_ID == 13
    part_id = dsif_id - 60
    CAD = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), 'GNN_DATA', sprintf('MachinaPart%d.stl', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');

end






fprintf(['Using NU_Data_ID is ' num2str(NU_DATA_ID) ' and dsif_id is ' num2str(dsif_id) ' \n'])

temp_loop_folder = 'temp_loader_MATLAB_loop';
full_temp_loop_folder = fullfile(WorkingFolder, temp_loop_folder);

matfile_name_itr = fullfile(full_temp_loop_folder, 'iteration.mat');  % Single .mat file to save all variables

if isfile(matfile_name_itr)
    fprintf('Loading previous iteration data from %s...\n', matfile_name_itr);
    load(matfile_name_itr);  % Loads all variables saved previously
else
    fprintf('There is no previous iteration data!!! Re-run debug 3 or 5!!')
    return;
end



%%

% Now here is the updated PRED after the initial compensation!!

% Start Loop to optimize
%error=100;
%errormax=100;
EROOR=[];
% right now have to counter 

PRED = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations', 'temp_loader_MATLAB', sprintf('deltaz_pred_%d.csv', dsif_id));

AMPL=readtable(PRED, 'VariableNamingRule', 'preserve');
AMPLA=table2array(AMPL);

DELTAZPRED=AMPLA;
Z = ZGuess;
writematrix(Z, 'InputGuess_variable.csv');

% Smooth the deltaz from the Z  + Added case (compensated)
[~, DELTAZPRED] = SmoothPointCloudPixleOrder(XYZ1, DELTAZPRED, 10);

file = fullfile(WorkingFolder, sprintf("deltaz_pred_smooth_%d.csv", counter));
writematrix(DELTAZPRED, file);
fileattrib(file,'+w');

EXPECTEDZ = (Z - DELTAZPRED);

[~, EXPECTEDZ] = SmoothPointCloudPixleOrder(XYZ1, EXPECTEDZ, 10);

% Residual r(Z) = Fz - (Z - S(Z))
r = XYZ1(:,3) - EXPECTEDZ; % adding our negative springback to ZGuess

% Metrics
error    = mean(abs(r));
errormax = max(abs(r));

tol_mean  = 1e-4;
tol_max   = 1e-3;
damp      = 0.1;                    % 0<damp<=1  (lower = safer)


% step_clip = 3*std(XYZ1(:,3));       % per-point max |Z| per iter
step_clip = 10;

ERROR_MEAN_TRACE(counter) = error;
ERROR_MAX_TRACE(counter)  = errormax;

fprintf('Iter %02d | abs. mean |r|=%.6e | max |r|=%.6e\n', counter, error, errormax);

% dEXPECTEDZ/dZGuess = smooth(1 - dDELTAZPRED/dZGuess)

% ---- Update Z using per-point secant (no extra GNN calls) ----
if counter == 1 || isempty(r_prev)
    file = fullfile(WorkingFolder, sprintf("residuals_%d.csv", counter));
    writematrix(r, file);
    fileattrib(file,'+w');
    % First step: conservative descent along residual
    dZ = damp*r;                             % r points toward needed change in Z
    locked_nodes = false(size(ZGuess));
else
    % ------------------------------------------------------------
    % Per-slice compensation sweep with smoothed dZ acceptance
    % ------------------------------------------------------------
    
    file = fullfile(WorkingFolder, sprintf("residuals_%d.csv", counter));
    writematrix(r, file);
    fileattrib(file,'+w');
    
    x = XYZ1(:,1);
    y = XYZ1(:,2);
    z_ref = XYZ1(:,3);
    
    z_curr = Z(:);
    pred = DELTAZPRED(:);
    node_index = node_index(:);
    
    slice_eps = 0.09;
    round_dec = 6;
    clip_val = step_clip;
    
    % tol_lock   = 0.1;
    % tol_unlock = 0.15;
    tol_lock   = 0.0000000000000000000000000000001;
    tol_unlock = 0.0000000000000000000000000000011;
    
    % 
    if numel(z_curr) ~= numel(z_ref) || numel(pred) ~= numel(z_ref)
        error('Z, DELTAZPRED, and XYZ1 must have the same number of rows.');
    end
    
    if ~exist('locked_nodes','var') || isempty(locked_nodes)
        locked_nodes = false(size(z_curr));
    else
        locked_nodes = locked_nodes(:);
    end
    
    % Update hysteresis lock state
    locked_nodes(abs(r) < tol_lock) = true;
    locked_nodes(abs(r) > tol_unlock) = false;
    
    
    % ============================================================
    % X SWEEP: build raw correction first
    % ============================================================
    x_centers = unique(round(x, round_dec));
    
    corr_x = zeros(size(z_curr));
    hits_x = zeros(size(z_curr));
    
    for ix = 1:numel(x_centers)
        x0 = x_centers(ix);
        idx_comp = abs(x - x0) < slice_eps;
    
        if ~any(idx_comp)
            continue;
        end
    
        residual_now = z_ref(idx_comp) - EXPECTEDZ(idx_comp);
    
        dZ_slice = damp * residual_now;
        dZ_slice = max(min(dZ_slice, clip_val), -clip_val);
    
        dZ_slice(locked_nodes(idx_comp)) = 0;
    
        corr_x(idx_comp) = corr_x(idx_comp) + dZ_slice;
        hits_x(idx_comp) = hits_x(idx_comp) + 1;
    end
    
    dZ_x_raw = zeros(size(z_curr));
    mask_x = hits_x > 0;
    dZ_x_raw(mask_x) = corr_x(mask_x) ./ hits_x(mask_x);
    
    % Smooth proposed X correction BEFORE testing
    % [~, dZ_x_smooth] = SmoothPointCloudPixleOrder(XYZ1, dZ_x_raw, 10);
    dZ_x_smooth = dZ_x_raw;
    dZ_x_smooth = max(min(dZ_x_smooth, clip_val), -clip_val);
    
    % Test smoothed X correction
    z_trial_x = z_curr + dZ_x_smooth;
    EXPECTEDZ_trial_x = z_trial_x - pred;
    % [~, EXPECTEDZ_trial_x] = SmoothPointCloudPixleOrder(XYZ1, EXPECTEDZ_trial_x, 10);

    
    residual_before_x = z_ref - EXPECTEDZ;
    residual_after_x  = z_ref - EXPECTEDZ_trial_x;
    
    reject_x = locked_nodes | (abs(residual_after_x) > abs(residual_before_x));
    dZ_x_smooth(reject_x) = 0;
    
    z_after_x = z_curr + dZ_x_smooth;
    
    EXPECTEDZ_after_x = z_after_x - pred;
    % [~, EXPECTEDZ_after_x] = SmoothPointCloudPixleOrder(XYZ1, EXPECTEDZ_after_x, 10);
    
    
    % ============================================================
    % Y SWEEP: build raw correction using post-X geometry
    % ============================================================
    y_centers = unique(round(y, round_dec));
    
    corr_y = zeros(size(z_curr));
    hits_y = zeros(size(z_curr));
    
    for iy = 1:numel(y_centers)
        y0 = y_centers(iy);
        idx_comp = abs(y - y0) < slice_eps;
    
        if ~any(idx_comp)
            continue;
        end
    
        residual_now = z_ref(idx_comp) - EXPECTEDZ_after_x(idx_comp);
    
        dZ_slice = damp * residual_now;
        dZ_slice = max(min(dZ_slice, clip_val), -clip_val);
    
        dZ_slice(locked_nodes(idx_comp)) = 0;
    
        corr_y(idx_comp) = corr_y(idx_comp) + dZ_slice;
        hits_y(idx_comp) = hits_y(idx_comp) + 1;
    end
    
    dZ_y_raw = zeros(size(z_curr));
    mask_y = hits_y > 0;
    dZ_y_raw(mask_y) = corr_y(mask_y) ./ hits_y(mask_y);
    
    % Smooth proposed Y correction BEFORE testing
    % [~, dZ_y_smooth] = SmoothPointCloudPixleOrder(XYZ1, dZ_y_raw, 10);
    dZ_y_smooth = dZ_y_raw;
    dZ_y_smooth = max(min(dZ_y_smooth, clip_val), -clip_val);
    
    % Test smoothed Y correction
    z_trial_y = z_after_x + dZ_y_smooth;
    EXPECTEDZ_trial_y = z_trial_y - pred;
    
    % [~, EXPECTEDZ_trial_y] = SmoothPointCloudPixleOrder(XYZ1, EXPECTEDZ_trial_y, 10);
    
    residual_before_y = z_ref - EXPECTEDZ_after_x;
    residual_after_y  = z_ref - EXPECTEDZ_trial_y;
    
    reject_y = locked_nodes | (abs(residual_after_y) > abs(residual_before_y));
    dZ_y_smooth(reject_y) = 0;
    
    z_next = z_after_x + dZ_y_smooth;
    
    % Final actual applied correction
    dZ = z_next - z_curr;
    
    touched_mask = mask_x | mask_y;
    touched_nodes = node_index(touched_mask);
    untouched_nodes = node_index(~touched_mask);
end
% if counter == 1 || isempty(r_prev)
%     % First step: conservative descent along residual
%     dZ = r;                             % r points toward needed change in Z
% else
%     % Secant step: Z = -r * (Z_prev)/(r_prev)
%     dZ_num = (Z - Z_prev);              % Z_prev
%     dZ_den = (r - r_prev);              % r_prev
%     % avoid divide-by-zero; keep sign
%     dZ = - r .* dZ_num ./ (dZ_den + sign(dZ_den)+(0.00001));
%     % If secant produced NaNs/Inf (flat slope), fall back to residual step
%     bad = ~isfinite(dZ);
%     dZ = r*damp;
% 
%     if any(bad), dZ(bad) = r(bad); end
% end

% Damping + clipping for stability
dZ = max(min(dZ, step_clip), -step_clip);

file = fullfile(WorkingFolder, sprintf("dz_%d.csv", counter));
writematrix(dZ, file);
fileattrib(file,'+w');

Z_prev = Z;
r_prev = r;

% Smooth the rpedi
% [~, dZ] = SmoothPointCloudPixleOrder(XYZ1, dZ, 10);

Z      = Z + dZ;
% would it possible to add a low-pass filter for dz? The closer to the edge
%, the less impact it would have. 

% We smooth the corrected compensated z-depth
%[~, Z] = SmoothPointCloudPixleOrder(XYZ1, Z, 10);
file = fullfile(WorkingFolder, sprintf("corrected_z_height_%d.csv", counter));
writematrix(Z, file);
fileattrib(file,'+w');

fprintf('Corrected_Z | Min: %.6f | Max: %.6f\n', min(Z), max(Z));

ZGuess = Z;
counter = counter+1


matfile_name_itr = fullfile(WorkingFolder, sprintf('iteration_%d_%d.mat', counter-1, counter));  % Single .mat file to save all variables
save(matfile_name_itr, 'XYZ1', 'XYZGUESS', 'ZGuess', 'Z_prev', 'r_prev', 'V2_funcArrayXYZ', 'xlimt', 'ylimt', 'Curvature_PixXYZ', 'N', 'centroid', 'B','idx', 'node_index', 'counter', 'dZ', 'locked_nodes');

matfile_name_temp = fullfile(full_temp_loop_folder, sprintf('iteration.mat'));
save(matfile_name_temp, 'XYZ1', 'XYZGUESS', 'ZGuess', 'Z_prev', 'r_prev', 'ERROR_MEAN_TRACE', 'ERROR_MAX_TRACE', 'V2_funcArrayXYZ', 'xlimt', 'ylimt', 'Curvature_PixXYZ', 'N', 'centroid', 'B','idx', 'node_index', 'counter', 'dZ', 'locked_nodes');




% then save the output .mat to our temp folder and iterations folder

% ---- (Optional) quick slice plot as you had ----
% ... keep your plotting code here unchanged if you want ...










%{
Compensation=[XYZGUESS(:,1:2),XYZGUESS(:,3)+DELTAZPRED];
Error=XYZ1(:,3)-Compensation(:,3); %Difference between CAD and Predicted Geometry
error=mean(abs(Error));
errormax=max(abs(Error));
ERROR_MEAN_TRACE(counter) = error;      % uses your scalar 'error'
ERROR_MAX_TRACE(counter)  = errormax;   % uses your scalar 'errormax'

%% UPDATE SF

%% === Physics-informed update of geometry (replacement for UPDATE SF) ===
% We solve for G from F ˜ G + Sb(G) using a damped Newton/secant step.

% Residual between target and compensated current geometry (you already have this)
r = Error;                 % r = Fz - (Gz + Sb(G))
Zcurr   = ZGuess;          % current geometry Z
Sb_curr = DELTAZPRED;      % current springback prediction at Zcurr

% --- (A) Optional: strong first step on iter 1 using one global scale 's_best'
if counter == 1
    denom  = sum(Sb_curr.^2) + eps;
    s_best = (r' * Sb_curr) / denom;              % least-squares scalar
    s_best = max(min(s_best, 1.5), -1.5);         % clamp for sanity
else
    s_best = 0;
end

% --- (B) Per-point local slope k = dSb/dGz via a tiny finite diff perturbation
% build a perturbed Z (Z + eps_fd) and re-run the GNN once
eps_fd = 1e-3 * max(1, std(Zcurr));               % finite-diff step in Z-units
Zpert = Zcurr + eps_fd;

XYZPERT = XYZGUESS;
XYZPERT(:,3) = Zpert;

Sb_pert = FakeGNN(XYZPERT);                       % one extra GNN eval
k = (Sb_pert - Sb_curr) ./ max(eps_fd, 1e-9);     % slope dSb/dGz (per point)

% keep things well-behaved
k = max(min(k, 10), -0.9);                        % avoid 1+k = 0 or huge gains

% Newton step per point: alpha_i = 1 / (1 + k_i)
alpha = 1 ./ (1 + k);
alpha = max(min(alpha, 1.0), 0.05);

% Proposed Z update: combine global s_best with per-point Newton step on residual
Zprop = Zcurr + s_best*Sb_curr + alpha .* r;

% --- (C) Backtracking line search to ensure error decreases
tau      = 1.0;
best_me  = error;            % current mean |error|
Ztry     = Zprop;

% === Evaluate full step (no setfield/deal; just plain assignment) ===
XYZTEMP       = XYZGUESS;         % reuse as a template
XYZTEMP(:,3)  = Ztry;             % trial Z into column 3
Sb_new        = FakeGNN(XYZTEMP); % predict springback at trial geometry

Comp_t  = [XYZTEMP(:,1:2), Ztry + Sb_new];
Err_t   = XYZ1(:,3) - Comp_t(:,3);
e_mean  = mean(abs(Err_t));
e_max   = max(abs(Err_t));

% --- Backtrack if mean abs error got worse
while (e_mean > best_me) && (tau > 1/16)
    tau    = tau/2;
    Ztry   = Zcurr + tau*(Zprop - Zcurr);
    
    XYZTEMP      = XYZGUESS;
    XYZTEMP(:,3) = Ztry;
    Sb_new       = FakeGNN(XYZTEMP);
    
    Comp_t  = [XYZTEMP(:,1:2), Ztry + Sb_new];
    Err_t   = XYZ1(:,3) - Comp_t(:,3);
    e_mean  = mean(abs(Err_t));
    e_max   = max(abs(Err_t));
end

% --- Accept the step and refresh state
ZGuess        = Ztry;
XYZGUESS(:,3) = ZGuess;
DELTAZPRED    = Sb_new;

Compensation  = [XYZGUESS(:,1:2), ZGuess + DELTAZPRED];
Error         = XYZ1(:,3) - Compensation(:,3);
error         = mean(abs(Error));
errormax      = max(abs(Error));

EROOR(:,counter) = Error;

fprintf('Mean Error Value at run %d: %.6f\n', [counter, error]);
fprintf('Max  Error Value at run %d: %.6f\n', [counter, errormax]);



%{
% Define your desired x-slice range
xCenter = 0;      % where along X you want to "look"
xThickness = 2.0; % how thick (in same units as your data)

% Filter each dataset
maskGuess = XYZGUESS(:,1) > (xCenter - xThickness/2) & XYZGUESS(:,1) < (xCenter + xThickness/2);
mask1     = XYZ1(:,1)      > (xCenter - xThickness/2) & XYZ1(:,1)      < (xCenter + xThickness/2);
maskComp  = Compensation(:,1) > (xCenter - xThickness/2) & Compensation(:,1) < (xCenter + xThickness/2);

% Slice data
sliceGuess = XYZGUESS(maskGuess,:);
slice1     = XYZ1(mask1,:);
sliceComp  = Compensation(maskComp,:);
cla
% Plot the sliced data in Y–Z view
%scatter(sliceGuess(:,2), sliceGuess(:,3), 10, [0.8500 0.3250 0.0980], 'filled');
%hold on
%scatter(slice1(:,2), slice1(:,3), 10, 'b', 'filled');
%scatter(sliceComp(:,2), sliceComp(:,3), 10, 'g', 'filled');
%axis equal
%xlabel('Y');
%ylabel('Z');
%title(sprintf('Profile view near X = %.2f (thickness = %.2f)', xCenter, xThickness));

%}

%}