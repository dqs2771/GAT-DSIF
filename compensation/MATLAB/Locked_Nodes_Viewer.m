clear; clc; close all;

%% User settings
baseDir = ['/home/dqs2771/Graph_Modeling/Graph_DSIF_Modeling/' ...
    'Machina_Labs_Data/Sinas_Legacy/deltaz/NU_data/' ...
    'NU_DATA_061826_brett/NU_Dataset12/Part1/iterations'];

targetFile = fullfile(baseDir, 'InputGuess', 'Node_feat.csv');

N_list = 1:100;

sliceMode = "Y";      % "X" or "Y"
sliceTarget = 10.1;
slice_eps = 0.09;

%% Load target geometry
Ttarget = readtable(targetFile, 'VariableNamingRule', 'preserve');

x_target = Ttarget.('x1_path');
y_target = Ttarget.('y1_path');
z_target = Ttarget.('z1_path');

%% Use first available Node_feat file to define slice geometry
firstN = [];
for N = N_list
    testFile = fullfile(baseDir, sprintf('Node_feat_%d.csv', N));
    if isfile(testFile)
        firstN = N;
        break;
    end
end

if isempty(firstN)
    error('No Node_feat files found in N_list.');
end

T0 = readtable(fullfile(baseDir, sprintf('Node_feat_%d.csv', firstN)), ...
    'VariableNamingRule', 'preserve');

x0 = T0.('x1_path');
y0 = T0.('y1_path');

%% Precompute slice masks and sorting once
switch upper(sliceMode)
    case "X"
        coord = x0;
        axisCoord = y0;

        coordTarget = x_target;
        axisTarget = y_target;

        axisLabel = 'Y';
        sliceLabel = 'X';

    case "Y"
        coord = y0;
        axisCoord = x0;

        coordTarget = y_target;
        axisTarget = x_target;

        axisLabel = 'X';
        sliceLabel = 'Y';

    otherwise
        error('sliceMode must be "X" or "Y".');
end

coordUnique = unique(round(coord, 6));
[~, idxClosest] = min(abs(coordUnique - sliceTarget));
sliceCoord = coordUnique(idxClosest);

mask = abs(coord - sliceCoord) < slice_eps;
maskTarget = abs(coordTarget - sliceCoord) < slice_eps;

axisSlice0 = axisCoord(mask);
[axisSlice, order] = sort(axisSlice0);

axisTargetSlice0 = axisTarget(maskTarget);
targetSlice0 = z_target(maskTarget);
[axisTargetSlice, orderTarget] = sort(axisTargetSlice0);
targetSlice = targetSlice0(orderTarget);

%% Create plot once
figure;

hTarget = plot(axisTargetSlice, targetSlice, 'g--', 'LineWidth', 2);
hold on;

hExpected = plot(nan, nan, 'k-', 'LineWidth', 1.5);

hUnlocked = scatter(nan, nan, 18, 'b', 'filled');
hLocked   = scatter(nan, nan, 30, 'r', 'filled');

xlabel(axisLabel);
ylabel('Z');
grid on;

legend('Target Geometry', ...
       'Expected Geometry', ...
       'Unlocked', ...
       'Locked', ...
       'Location', 'best');

%% Loop through iterations
for N = N_list

    nodeFile = fullfile(baseDir, sprintf('Node_feat_%d.csv', N));
    predFile = fullfile(baseDir, sprintf('deltaz_pred_smooth_%d.csv', N));
    matFile  = fullfile(baseDir, sprintf('iteration_%d_%d.mat', N, N+1));

    if ~(isfile(nodeFile) && isfile(predFile) && isfile(matFile))
        fprintf('Skipping iteration %d\n', N);
        continue;
    end

    %% Load current geometry
    T = readtable(nodeFile, 'VariableNamingRule', 'preserve');

    z = T.('z1_path');

    %% Load smoothed deltaz prediction
    deltaz = readmatrix(predFile);
    deltaz = deltaz(:);

    %% Expected geometry
    expectedZ = z - deltaz;

    %% Load locked nodes
    S = load(matFile);

    if isfield(S, 'locked_nodes')
        locked_nodes = logical(S.locked_nodes(:));
    else
        locked_nodes = false(size(z));
    end

    %% Extract slice
    expectedSlice0 = expectedZ(mask);
    expectedSlice = expectedSlice0(order);

    lockSlice0 = locked_nodes(mask);
    lockSlice = lockSlice0(order);

    %% Update plot data
    set(hExpected, ...
        'XData', axisSlice, ...
        'YData', expectedSlice);

    set(hUnlocked, ...
        'XData', axisSlice(~lockSlice), ...
        'YData', expectedSlice(~lockSlice));

    set(hLocked, ...
        'XData', axisSlice(lockSlice), ...
        'YData', expectedSlice(lockSlice));

    title(sprintf('Iteration %d | Expected Geometry vs Target | %s = %.3f | Locked %d/%d', ...
        N, sliceLabel, sliceCoord, sum(lockSlice), numel(lockSlice)));

    drawnow limitrate;
end