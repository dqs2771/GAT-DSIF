function [XYZ_smooth, intensity_smooth] = SmoothPointCloudPixleOrder(XYZ, intensity, window)

% Handle optional intensity
if nargin < 2 || isempty(intensity)
    intensity = [];
    hasIntensity = false;
else
    hasIntensity = true;
end

if nargin < 3 || isempty(window)
    window = 3;
end

% Clamp Z: any value above 0 becomes 0
XYZ(:,3) = min(XYZ(:,3), 0);

% Recover grid dimensions
nCols = numel(unique(round(XYZ(:,1), 6)));

% Smooth Z only
Z_grid = reshape(XYZ(:,3), [], nCols);
Z_smooth = (smoothdata(Z_grid, 1, 'movmean', window) + smoothdata(Z_grid, 2, 'movmean', window)) / 2;

% X and Y unchanged
XYZ_smooth = [XYZ(:,1), XYZ(:,2), Z_smooth(:)];

% Intensity: NxM — smooth each column independently
if hasIntensity
    M = size(intensity, 2);
    intensity_smooth = zeros(size(intensity));
    for m = 1:M
        I_grid = reshape(intensity(:,m), [], nCols);
        I_smooth = (smoothdata(I_grid, 1, 'movmean', window) + smoothdata(I_grid, 2, 'movmean', window)) / 2;
        intensity_smooth(:,m) = I_smooth(:);
    end
else
    intensity_smooth = [];
end

end