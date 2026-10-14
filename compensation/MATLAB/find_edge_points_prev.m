function [DensConv,IndiceMatConv,idx]=find_edge_points(XYZ1)

%INput:Nx3 Matrix of poincloud aligned to XY plane
%Output: DensConv: Mx3 matrix of Edgepoints, Indices of edgepoints, clustering of different edges;
ll=length(XYZ1);
IndiceMat=(1:1:ll)';
%% Find Edge 

% Load your 2D point cloud (Assume P is an Nx2 matrix of (x,y) points)
P = XYZ1(:,1:2); % Example random point cloud


% Set number of nearest neighbors
k = round(size(P,1)/100); % Adjust based on density of points
floor=min(XYZ1(:,3));
flooridx=XYZ1(:,3)==floor;

% Compute k-NN
[idx, ~] = knnsearch(P, P, 'K', k+1); % k+1 because first is the point itself

idx = mat2cell(idx, ones(size(idx,1),1), size(idx,2));

% Find neighbors within a given radius
[idx2, ~] = rangesearch(P, P, 2);

idxnew=cell(length(P(:,1)),1);
idxnew(~flooridx)=idx(~flooridx);
idxnew(flooridx)=idx2(flooridx);

%% Find Outer edge
% Preallocate edge mask
edge_points = false(size(P,1),1);

for i = 1:size(P,1)
    % Get the k nearest neighbors (excluding itself)
    neighbors_idx = idxnew{i,1}; % Exclude first index (self)
    neighbors_idx = neighbors_idx(1,2:end);
    
    % Compute angles of neighbors relative to the current point
    angles = atan2(P(neighbors_idx,2) - P(i,2), P(neighbors_idx,1) - P(i,1));
    angles = sort(mod(angles, 2*pi)); % Sort angles in [0, 2π]

    % Compute angular gaps
    angle_gaps = diff([angles; angles(1) + 2*pi]); % Circular wrap-around
    max_gap = max(angle_gaps);
    
    % Define threshold for an edge point (e.g., gap > 90 degrees)
    if max_gap > pi/2
        edge_points(i) = true;
    end

end


%% Edge Matrix

DensConv=XYZ1(edge_points,:);
IndiceMatConv=IndiceMat(edge_points);

%% Check for multiple edges

% Step 2: Set the parameters for DBSCAN
epsilon = 4; % Distance threshold for neighbors (tune this according to your point cloud)
minPts = 10; % Minimum number of points in a cluster

% Step 3: Perform DBSCAN clustering
[idx, ~] = dbscan(DensConv, epsilon, minPts);

oulier=idx>0;
idx=idx(oulier);
DensConv=DensConv(oulier,:);
IndiceMatConv=IndiceMatConv(oulier,:);
llDens=length(DensConv(:,1));

mult=unique(idx);
numEdge=length(mult);

%% Sort indx one after other

    IndiceMat2=double.empty(0,1);
    DensConv2=double.empty(0,3);
    idx2=double.empty(0,1);

for i=1:numEdge

    DensConv2=[DensConv2;DensConv(idx==mult(i),1:3)];
    IndiceMat2=[IndiceMat2;IndiceMatConv(idx==mult(i),1:1)];
    idx2=[idx2;mult(i)*ones(sum(idx==mult(i)),1)];
    
end

DensConv=DensConv2;
IndiceMatConv=IndiceMat2;
idx=idx2;

%% Create Sorted Polygon

    IndiceMat2=double.empty(0,1);
    DensConv2=double.empty(0,3);
newidxmat=[1:llDens]';    

for i=1:numEdge

    points = DensConv(idx==mult(i),1:2);
    indmat2=newidxmat(idx==mult(i),:);

    
    % Step 1: Compute the centroid

N = size(points,1);
sorted_points = zeros(N,2);

% Step 1: Start from the topmost (max Y, min X) point to ensure consistency
[~, start_idx] = max(points(:,2));  % topmost
sorted_points(1,:) = points(start_idx, :);

% Step 2: Track which points we've visited
visited = false(N,1);
visited(start_idx) = true;
sort_order = zeros(N,1);     % to store the order of original indices
sort_order(1) = start_idx;   % index of first point
% Step 3: Iteratively add the nearest unvisited neighbor
for i = 2:N
    current_point = sorted_points(i-1,:);
    
    % Find unvisited points
    candidates = points(~visited,:);
    
    % Compute Euclidean distances
    distances = vecnorm(candidates - current_point, 2, 2);
    
    % Select the nearest neighbor
    [~, min_idx_local] = min(distances);
    
    % Get global index of selected point
    global_idx = find(~visited);
    selected_idx = global_idx(min_idx_local);
    
    sorted_points(i,:) = points(selected_idx,:);
    sort_order(i) = selected_idx;    % <- record the index
    visited(selected_idx) = true;
end

    % Plot to verify
    %plot(sorted_points(:,1), sorted_points(:,2), '-o');
    %axis equal;

%title('Counterclockwise Sorted Point Cloud (Greedy Walk)');

    DensConv2 = [DensConv2;DensConv(indmat2(sort_order,:), :)];
    IndiceMat2=[IndiceMat2;IndiceMatConv(indmat2(sort_order,:),:)];

end

DensConv=DensConv2;
IndiceMatConv=IndiceMat2;

%% Find outer edge

%h=0;
%{

if numEdge>1

    IndiceMat2=[];
    DensConv2=[];

for i=1:numEdge
    h=h+1;
        indx=idx==h;
        Inside=false((numEdge-1),1);

        for j=1:(numEdge-1)

            %Find outter edge
            indx2=idx~=indx;
            mult=unique(indx2);
            indx2=idx==mult(j);
            [in,on] = inpolygon(DensConv(indx,1),DensConv(indx,2), DensConv(indx2,1), DensConv(indx2,2));
            inon=in|on;

            %Test if all points indx2 are within indx
            if sum(inon)==length(DensConv(indx2,1))
                Inside(j)=true;
            end

        end
        
        %if all edge points are within indx

        if sum(Inside)==(numEdge-1)

            neworder=[h;mult(j)];

            for k=1:numEdge

                DensConv2=[DensConv2;DensConv(idx==neworder(k),:)];
                IndiceMat2=[IndiceMat2;IndiceMatConv(idx==neworder(k),:)];
                
            end
        
        end

end

end

%}
%DensConv=DensConv2;
%IndiceMatConv=IndiceMat2;
%{
figure (1); hold on; axis equal;
scatter3(XYZ1(~edge_points,1), XYZ1(~edge_points,2),XYZ1(~edge_points,3), 'g'); % Non-edge points
hold on
for i=1:max(idx)
plot3(DensConv(idx==i,1), DensConv(idx==i,2),DensConv(idx==i,3)); % Edge points
end
title('Edge Detection in 2D Point Cloud');
legend('Interior Points', 'Edge Points');
%}

end