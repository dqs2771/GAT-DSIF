function [R, angle_shift] = alignOffsetPointcloud(XY, UV)
%ALIGNOFFSETPOINTCLOUD Rotates UV about the given centroid to align with XY
%
% Inputs:
%   XY       - Nx2 matrix of fixed (reference) point cloud
%   UV       - Nx2 matrix of moving point cloud to align
%   centroid - 1x2 vector [cx, cy] specifying rotation center
%
% Outputs:
%   UV_rot      - Nx2 aligned (rotated) moving point cloud
%   angle_shift - rotation angle in radians applied to align UV to XY

% --- Step 1: Center both point clouds at the given centroid ---
XYc = XY;
UVc = UV;

% --- Step 2: Convert to polar coordinates ---
theta_XY = atan2(XYc(:,2), XYc(:,1));
r_XY = sqrt(sum(XYc.^2, 2));

theta_UV = atan2(UVc(:,2), UVc(:,1));
r_UV = sqrt(sum(UVc.^2, 2));

% --- Step 3: Interpolate radii onto common angle grid ---
n = 1000; % resolution of angle grid
theta_common = linspace(-pi, pi, n);

% Ensure unique and sorted theta values for XY
[theta_XY_sorted, idx1] = unique(theta_XY, 'sorted');
r_XY_sorted = r_XY(idx1);

% Ensure unique and sorted theta values for UV
[theta_UV_sorted, idx2] = unique(theta_UV, 'sorted');
r_UV_sorted = r_UV(idx2);


r_XY_interp = interp1(theta_XY_sorted, r_XY_sorted, theta_common, 'linear', 'extrap');
r_UV_interp = interp1(theta_UV_sorted, r_UV_sorted, theta_common, 'linear', 'extrap');

% --- Step 4: Find best rotational alignment using cross-correlation ---
cc = ifft(fft(r_XY_interp) .* conj(fft(r_UV_interp)));
[~, shift_idx] = max(abs(cc));
angle_shift = theta_common(mod(shift_idx - 1, n) + 1); % radians

% --- Step 5: Rotate UVc by the computed angle ---



R = [cos(angle_shift), -sin(angle_shift); sin(angle_shift), cos(angle_shift)];
R180 = [cos(angle_shift+pi), -sin(angle_shift+pi); sin(angle_shift+pi), cos(angle_shift+pi)];
UVcan1 = (R * UVc')';
UVcan2 = (R180 * UVc')';
rmse1 = get2Drmse(UVcan1,XY);
rmse2 = get2Drmse(UVcan2,XY);

if rmse1>rmse2
    
    angle_shift=angle_shift+pi;
    R = [cos(angle_shift), -sin(angle_shift); sin(angle_shift), cos(angle_shift)];
end


end
