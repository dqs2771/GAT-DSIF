function [XYZ_sorted,sort_idx] = sortPointsCCW_improved(XYZ)

% Sort Nx3 points counter-clockwise in XY
% preserving Z. Visualization shows the path construction.

XY = XYZ(:,1:2);
N  = size(XY,1);
indmat2=[1:1:N]';
%% Create Sorted Polygon

    points = XY;
    k=15;
    
    [closeidx, ~] = knnsearch(points, points, 'K', k);
    closeidx=closeidx(:,2:end);

sorted_points = zeros(N,2);

% --- Starting point: closest to X-axis (small +Y), pick max X if multiple ---
tol=2;

mask = XY(:,2) > 0 & XY(:,2) < tol;

if any(mask)
    [~, idx] = max(XY(mask,1));
    candidates = find(mask);
    start_idx = candidates(idx);
else
    [~, start_idx] = max(XY(:,1));
end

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

    if ~ismember(selected_idx,closeidx(sort_order(i-1),:))
        kk=0;
        bump=[];

        while isempty(bump)
            kk=kk+1;
            if kk>k-1
                bump=1;
                break
            end
            
            bump=ismember(sort_order,closeidx(selected_idx,kk));
            bump=find(bump);

            if length(bump)>1
            bump=bump(1);
            end
            

        end
        
        sorted_points= [sorted_points(1:bump,:);points(selected_idx,:);sorted_points(bump+1:end,:)];
        sorted_points=sorted_points(1:end-1,:);
        sort_order = [sort_order(1:bump,:);selected_idx;sort_order(bump+1:end,:)];    % <- record the index
        sort_order=sort_order(1:end-1,:);
        visited(selected_idx) = true;

    else
    
        sorted_points(i,:) = points(selected_idx,:);
        sort_order(i) = selected_idx;    % <- record the index
        visited(selected_idx) = true;
    end
end

    % Plot to verify
    %plot(sorted_points(:,1), sorted_points(:,2), '-o');
    %axis equal;

    %title('Counterclockwise Sorted Point Cloud (Greedy Walk)');
    XYZ_sorted = XYZ(indmat2(sort_order,:), :);
    sort_idx   = indmat2(sort_order,:);
    
    XYs = XYZ_sorted(:,1:2);
    
    % signed area (shoelace) for orientation
    A = 0.5 * sum( XYs(:,1).*XYs([2:end 1],2) - XYs([2:end 1],1).*XYs(:,2) );
    
    if A < 0
        XYZ_sorted = flipud(XYZ_sorted);
        sort_idx   = flipud(sort_idx);
    end

        %{
        if length(sort_idx)>length(XYZ(:,1))
            disp('ErrorTownUSA, repeat idx')

        end
        %}
end