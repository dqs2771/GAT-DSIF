function [P_shifted] = ToolpathXStart(P)

P = [P; P(1,:)];

% Ensure contour is closed
if ~isequal(P(1,1:2), P(end,1:2))
    P = [P; P(1,:)];
end%INSERTXMAXANDSHIFT Inserts the x-axis intersection point with maximum X
% into the closed contour P (Nx2), then shifts all points so that this
% intersection becomes the first point.
%
% Inputs:
%   P - Nx2 array of points defining a closed, sorted contour
%
% Outputs:
%   P_shifted   - Updated contour with Xmax inserted and shifted
%   Xmax_point  - [x, y] coordinates of the intersection with maximum X

% Always translate to bounding box center
[~, centroid] = minBoundingBox(P(:,1:2));
P(:,1:2) = P(:,1:2) - centroid;

x_intersections = [];
segment_indices = [];

% Loop through all segments (using XY only)
for i = 1:size(P,1)-1
    p1 = P(i,1:2);
    p2 = P(i+1,1:2);
    y1 = p1(2);
    y2 = p2(2);

    if (y1 == 0 && y2 == 0)
        continue
    elseif (y1 == 0)
        x_intersections(end+1) = p1(1);
        segment_indices(end+1,:) = [i i];
    elseif (y2 == 0)
        x_intersections(end+1) = p2(1);
        segment_indices(end+1,:) = [i i+1];
    elseif (y1 * y2 < 0)
        t = -y1 / (y2 - y1);
        x_intersections(end+1) = p1(1) + t * (p2(1) - p1(1));
        segment_indices(end+1,:) = [i i+1];
    end
end

if isempty(x_intersections)
    error('No x-axis intersections found even after translating to bounding box center.');
end

% Find maximum x intersection and corresponding segment
[~, idx_max] = max(x_intersections);
seg = segment_indices(idx_max,:);
p1 = P(seg(1),:);
p2 = P(seg(2),:);

% Interpolate exact intersection point (XY + Z)
y1 = p1(2);
y2 = p2(2);
t = -y1 / (y2 - y1);
Xmax_point = [ ...
    p1(1) + t*(p2(1) - p1(1)), ...
    0, ...
    p1(3) + t*(p2(3) - p1(3)) ...
];

% Insert Xmax_point between its segment endpoints
insert_idx = seg(1) + 1;
P_new = [P(1:insert_idx-1,:); Xmax_point; P(insert_idx:end,:)];

% Shift so Xmax_point is the first point
idx_Xmax = find(ismembertol(P_new, Xmax_point, 1e-9, 'ByRows', true));
P_shifted = circshift(P_new, -(idx_Xmax-1), 1);

% Re-close contour
if ~isequal(P_shifted(1,1:2), P_shifted(end,1:2))
    P_shifted = [P_shifted; P_shifted(1,:)];
end

% Undo bounding box translation
P_shifted(:,1:2) = P_shifted(:,1:2) + centroid;

end