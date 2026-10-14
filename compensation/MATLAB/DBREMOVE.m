function idx=DBREMOVE(XYZ1,ST)

    %% Split into Two
    
% Step 2: Set the parameters for DBSCAN
epsilon = ST; % Distance threshold for neighbors (tune this according to your point cloud)
minPts = 1; % Minimum number of points in a cluster

% Step 3: Perform DBSCAN clustering
[idx, ~] = dbscan(XYZ1, epsilon, minPts);

MainSt=mode(idx);

% Step 5: Separate clusters (surfaces)
idx=(idx == MainSt);

end