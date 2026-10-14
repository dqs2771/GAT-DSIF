function [L_merged, stats, Xq, Yq] = DetectClusters_TrueRegionGrowing(XYZ, Curvature)

regionN=100;
while regionN ~=6
% === Step 1: Interpolate curvature data onto 2D grid ===
P = [XYZ(:,1:2), Curvature(:,1)];
x = P(:,1); y = P(:,2); v = P(:,3);
x_unique = unique(x);
y_unique = unique(y);
[Xq, Yq] = meshgrid(x_unique, y_unique);
F = scatteredInterpolant(x, y, v, 'linear', 'none');
Z = F(Xq, Yq);
Z = mat2gray(Z);
Z = flipud(Z);
Z = Z - mean(Z(:));
Z = imgaussfilt(Z, 7);  % smooth
[rows, cols] = size(Z);

% === Step 2: Seed grid ===
spacing = 70;
[seedX, seedY] = meshgrid(1:spacing:cols, 1:spacing:rows);
seedX = seedX(:);
seedY = seedY(:);
perm = randperm(length(seedX));
seedX = seedX(perm);
seedY = seedY(perm);

%{
figure (1);
imshow(Z, []);  % show grayscale curvature
hold on;
plot(seedX, seedY, 'r.', 'MarkerSize', 10);  % overlay seeds in red
title('Seed Locations on Normalized Curvature Map');
hold off;
%}

% === Step 3: Grow each seed independently ===
L_raw = zeros(rows, cols);
label = 1;
visited = false(rows, cols);
threshold = 0.018;

for s = 1:length(seedY)
    i = seedY(s);
    j = seedX(s);

    if visited(i, j)
        continue
    end

    queue = [i, j];
    region_mask = false(rows, cols);
    region_sum = Z(i, j);
    region_count = 1;
    region_mean = region_sum;

    while ~isempty(queue)
        [cy, cx] = deal(queue(1,1), queue(1,2));
        queue(1, :) = [];

        if cy < 1 || cy > rows || cx < 1 || cx > cols
            continue
        end
        if visited(cy, cx)
            continue
        end

        pix_val = Z(cy, cx);
        if abs(pix_val - region_mean) > threshold
            continue
        end

        visited(cy, cx) = true;
        L_raw(cy, cx) = label;
        region_mask(cy, cx) = true;

        region_sum = region_sum + pix_val;
        region_count = region_count + 1;
        region_mean = region_sum / region_count;

        for dy = -1:1
            for dx = -1:1
                if dy == 0 && dx == 0, continue; end
                ny = cy + dy;
                nx = cx + dx;
                if ny >= 1 && ny <= rows && nx >= 1 && nx <= cols && ~visited(ny, nx)
                    queue(end+1, :) = [ny, nx];
                end
            end
        end
    end

    if region_count > 3
        label = label + 1;
    else
        L_raw(region_mask) = 0;
    end
end

% === Step 4: Compute region properties ===
stats_raw = regionprops(L_raw, Z, 'Area', 'MeanIntensity', 'PixelIdxList');

% === Step 5: Merge regions based on mean curvature similarity ===
merge_threshold = 0.0018;
L_merged = L_raw;

for i = 1:length(stats_raw)
    if isempty(stats_raw(i).PixelIdxList)
        continue
    end
    mean_i = stats_raw(i).MeanIntensity;
    area_i = stats_raw(i).Area;

    best_j = -1;
    best_dist = Inf;

    for j = 1:length(stats_raw)
        if j == i || isempty(stats_raw(j).PixelIdxList)
            continue
        end
        mean_j = stats_raw(j).MeanIntensity;
        area_j = stats_raw(j).Area;

        if area_j > area_i
            dist = abs(mean_i - mean_j);
            if dist < merge_threshold && dist < best_dist
                best_dist = dist;
                best_j = j;
            end
        end
    end

    if best_j ~= -1
        % Merge i into j
        L_merged(L_merged == i) = best_j;
        stats_raw(best_j).PixelIdxList = [stats_raw(best_j).PixelIdxList; stats_raw(i).PixelIdxList];
        stats_raw(i).PixelIdxList = [];
    end
end
L_merged = bwlabel(L_merged > 0);

% === Step 5b: Strictly fill black pixels only, no label changes ===
fprintf('Assigning black pixels based on curvature similarity...\n');

regionN=max(L_merged(:));
Lbackup=L_merged;

while any((L_merged(:)==0))
% Save original and work on a new copy
L_filled = L_merged;
L_original = L_merged;  % Keep for reference
stats = regionprops(L_original, Z, 'MeanIntensity');

black_mask = (L_original == 0);
[y_black, x_black] = find(black_mask);

for idx = 1:length(y_black)
    y = y_black(idx);
    x = x_black(idx);

    pix_val = Z(y, x);

    % Collect labeled neighbors (8-connected)
    neighborhood = L_original(y-1:y+1, x-1:x+1);
    neighbor_labels = unique(neighborhood(:));
    neighbor_labels(neighbor_labels == 0) = [];

    if isempty(neighbor_labels)
        continue  % no labeled neighbors, skip
    end

    % Find closest match by curvature
    best_label = 0;
    best_dist = Inf;

    for lbl = neighbor_labels'
        if lbl > numel(stats) || isempty(stats(lbl).MeanIntensity)
            continue
        end
        region_mean = stats(lbl).MeanIntensity;
        dist = abs(pix_val - region_mean);
        if dist < best_dist
            best_dist = dist;
            best_label = lbl;
        end
    end

    if best_label > 0
        L_filled(y, x) = best_label;  % Assign ONLY black pixel
    end
end

% Replace the label matrix
L_merged = L_filled;

if max(L_merged(:))<regionN
   
    L_merged=Lbackup;

end
end


% === Step 6: Relabel final connected regions ===

stats = regionprops(L_merged, Z, 'Area', 'Centroid', 'MeanIntensity');
end

%{
% === Step 7: Visualize ===
figure (2);
imshow(label2rgb(L_merged, 'jet', 'k', 'shuffle'));
title('Merged Regions Based on Curvature Similarity');
fprintf('Total number of regions: %d\n', max(L_merged(:)));

%}

end
