function [Triangular]=STL_Triangulation(XYZ)
%2D TRIANGULAR MESHING, Translated into 3D mesh
%Input: Pointcloud
%Output: Triangulation matrix, each row is index of the vertices

% Let's say you have Nx2 data
xy = XYZ(:, 1:2);  % or just your 2D array of points

% Create 2D triangulation
DT = delaunayTriangulation(xy);

Triangular=DT.ConnectivityList;

%% Filter Triangular points outside the distance threshold

%{
% threshold=5;

% Get vertex coordinates for each triangle
V1 = XYZ(Triangular(:,1), :);  % Nx3
V2 = XYZ(Triangular(:,2), :);
V3 = XYZ(Triangular(:,3), :);

% Compute edge lengths
edge1 = sqrt(sum((V1 - V2).^2, 2));  % Edge from V1 to V2
edge2 = sqrt(sum((V2 - V3).^2, 2));  % Edge from V2 to V3
edge3 = sqrt(sum((V3 - V1).^2, 2));  % Edge from V3 to V1

% Check if all edges are within threshold
keepMask = edge1 <= threshold & edge2 <= threshold & edge3 <= threshold;

% Filter Triangular
%Triangular = Triangular(keepMask, :);
%}
% DT.ConnectivityList is an Mx3 list of triangle indices into DT.Points
%{
figure(10)

scatter3(XYZ(:,1),XYZ(:,2),XYZ(:,3),10,'filled')
hold on
trisurf(Triangular, XYZ(:,1), XYZ(:,2), XYZ(:,3), ...
    'FaceColor', 'cyan', 'EdgeColor', 'black');
axis equal;
xlabel('X'); ylabel('Y'); zlabel('Z');
title('Filtered Triangle Mesh');
%}
a=min(Triangular,[],2);
[~,I] = sort(a);
Triangular=Triangular(I,:);
end