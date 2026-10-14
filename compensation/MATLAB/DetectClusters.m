function [edges]=DetectClusters(XYZ,Curvature)

P=[XYZ(:,1:2),Curvature(:,1)];

% Assume P is Nx3 where:
% P(:,1) = X, P(:,2) = Y, P(:,3) = grayscale value (not normalized)

x = P(:,1);
y = P(:,2);
v = P(:,3);  % grayscale value

% Get unique grid coordinates
x_unique = unique(x);
y_unique = unique(y);

% Create grid
[Xq, Yq] = meshgrid(x_unique, y_unique);

% Reshape into 2D image
% Use scatteredInterpolant to fill the values properly on the grid
F = scatteredInterpolant(x, y, v, 'linear', 'none');
Z = F(Xq, Yq);

% Optional: Normalize for display
Z = mat2gray(Z);  % scales to [0, 1]
Z=flipud(Z);

% Number of regions to segment into
k = 6;  % replace N with your desired number

% Flatten grayscale image to 1D vector
pixelVals = Z(:);

% Run K-means clustering on grayscale values
labels = kmeans(double(pixelVals), k);

% Reshape clustered labels back to 2D
segmented = reshape(labels, size(Z));

% Visualize segmented regions
imshow(label2rgb(segmented)); 
title(['K-means Segmentation with ', num2str(k), ' Regions']);

end