% === Load your two datasets ===
% Replace these with actual loading logic if needed
load('C:\Users\brett\Desktop\Northwestern\Research\ML Machina Labs\NU Data Aquistition Round 1\MATLABDATA\EXP1_Whole.mat'); % contains XYZ1 and Curvature1

% === Cluster both datasets ===
[L1, stats1, Xq1, Yq1] = DetectClusters_TrueRegionGrowing(XYZ1, Curvature_PixXYZ);
[L2, stats2, Xq2, Yq2] = DetectClusters_TrueRegionGrowing(UVW, Curvature_PixUVW);

% === Convert label maps to RGB for visualization ===
rgb1 = label2rgb(L1, 'jet', 'k', 'shuffle');
rgb2 = label2rgb(L2, 'jet', 'k', 'shuffle');

% === Display side-by-side ===
figure;
imshowpair(rgb1, rgb2, 'montage');
title('Corresponding Points and Adaptive Interior Sampling');
hold on;

% === Parameters ===
N = 100;  % number of points per region
offsetX = size(L1,2);

% === Loop through each label ===
num_regions = min(max(L1(:)), max(L2(:)));  % assumes label order is consistent

density_factor = 30;  % pixels per point
min_points = 5;
max_points = 200;

for label = 1:num_regions
    mask1 = (L1 == label);
    mask2 = (L2 == label);

    if ~any(mask1(:)) || ~any(mask2(:))
        continue
    end

    % Count region pixels
    n_pix1 = nnz(mask1);
    n_pix2 = nnz(mask2);

    % Adaptive N based on pixel count (take min of both regions)
    N_adapt = min([
        max_points, ...
        max(min_points, round(min(n_pix1, n_pix2) / density_factor))
    ]);

    % Sample interior points
    pts1 = SampleInteriorPoints(mask1, N_adapt);
    pts2 = SampleInteriorPoints(mask2, N_adapt);

    % === Initialize deviation image ===
deviation_map = nan(size(L2));  % use NaN for unsampled regions

for label = 1:num_regions
    mask1 = (L1 == label);
    mask2 = (L2 == label);

    if ~any(mask1(:)) || ~any(mask2(:))
        continue
    end

    n_pix1 = nnz(mask1);
    n_pix2 = nnz(mask2);
    N_adapt = min([max_points, max(min_points, round(min(n_pix1, n_pix2) / density_factor))]);

    pts1 = SampleInteriorPoints(mask1, N_adapt);
    pts2 = SampleInteriorPoints(mask2, N_adapt);

    for k = 1:min(size(pts1,1), size(pts2,1))
        % Extract and clamp
        px1 = round(pts1(k,1)); py1 = round(pts1(k,2));
        px2 = round(pts2(k,1)); py2 = round(pts2(k,2));

        px1 = min(max(px1,1), size(Xq1,2)); py1 = min(max(py1,1), size(Xq1,1));
        px2 = min(max(px2,1), size(Xq2,2)); py2 = min(max(py2,1), size(Xq2,1));

        xy1 = [Xq1(py1, px1), Yq1(py1, px1)];
        xy2 = [Xq2(py2, px2), Yq2(py2, px2)];

        [~, idx1] = min(vecnorm(XYZ1(:,1:2) - xy1, 2, 2));
        [~, idx2] = min(vecnorm(XYZ2(:,1:2) - xy2, 2, 2));

        xyz1 = XYZ1(idx1, :);
        xyz2 = XYZ2(idx2, :);

        % Compute scalar deviation
        deviation = norm(xyz2 - xyz1);

        % Assign to deviation image at point on right image
        deviation_map(py2, px2) = deviation;
    end
end

% === Visualization ===
figure (1);
imagesc(deviation_map);
axis image off;
colorbar;
title('Deviation Heatmap on Right Image');


    % Plot
    for k = 1:min(size(pts1,1), size(pts2,1))
        pt1 = pts1(k, :);
        pt2 = pts2(k, :) + [offsetX 0];
        plot(pt1(1), pt1(2), 'k.', 'MarkerSize', 3);
        plot(pt2(1), pt2(2), 'k.', 'MarkerSize', 3);
    end
end

hold off;

% === Visualization of deviation map ===
figure (2);
imagesc(deviation_map);
axis image off;
colorbar;
title('Deviation Heatmap on Right Image');

function pts_resampled = SampleInteriorPoints(mask, N)
    % Get (x, y) coordinates of all pixels inside the region
    [y, x] = find(mask); % row = y, col = x
    pts = [x, y];  % Convert to (x, y)

    if isempty(pts)
        pts_resampled = zeros(N, 2);  % return dummy if region is empty
        return
    end

    if size(pts,1) <= N
        pts_resampled = pts;
    else
        % Attempt k-means sampling
        try
            [~, centers] = kmeans(double(pts), N, ...
                'MaxIter', 200, 'Replicates', 5, 'Display', 'off');
            pts_resampled = centers;
        catch
            % fallback: random subsampling
            idx = randperm(size(pts,1), N);
            pts_resampled = pts(idx, :);
        end
    end
end

