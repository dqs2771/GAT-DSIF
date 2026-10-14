function [XYZ_ds, selected_idx] = grid_average_nearest(XYZ, gridSize)
    % XYZ: Nx3 matrix of input point cloud
    % gridSize: scalar, spacing of the grid
    % Outputs:
    %   XYZ_ds: downsampled point locations (Mx3)
    %   selected_idx: indices (Mx1) into original XYZ of selected points

    % Shift to origin
    minXYZ = min(XYZ, [], 1);
    XYZ_shifted = XYZ - minXYZ;

    % Voxel indexing
    voxel_idx = floor(XYZ_shifted / gridSize);

    % Hash voxel coordinates into unique keys
    keys = voxel_idx(:,1)*1e10 + voxel_idx(:,2)*1e5 + voxel_idx(:,3); % assumes <1e5 voxels per dim

    % Group by voxel
    [uniqueKeys, ~, ic] = unique(keys);

    M = length(uniqueKeys);
    XYZ_ds = zeros(M, 3);
    selected_idx = zeros(M, 1);

    for i = 1:M
        idx = find(ic == i);
        pts = XYZ(idx, :);

        % Voxel center
        corner = voxel_idx(idx(1), :) * gridSize + minXYZ;
        center = corner + gridSize / 2;

        % Find point closest to center
        [~, localIdx] = min(vecnorm(pts - center, 2, 2));
        selected_idx(i) = idx(localIdx);
        XYZ_ds(i, :) = XYZ(selected_idx(i), :);
    end
end
