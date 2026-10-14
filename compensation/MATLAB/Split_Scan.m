function    [XYZ1,XYZ2]=Split_Scan(XYZUVW,ST,MINTHICK)
%FUNCTION SPLITS A SCAN OF SHEET CONTAINING BOTH SIDES
%SCAN MUST BE CROPPED TO INCLUDE THE FLAT PART OF THE PLATE SURROUNDING GEO
%INPUT:XYZUVW-Nx3 matrix of point cloud data,ST- Sheet thickness
%MINTHICK-ESTIMATED Minimum thickness
%OUTPUT: TWO POINTCLOUDS, XYZ1 forming face, XYZ2 supporting face.

%% Split into Two
    
% Step 2: Set the parameters for DBSCAN
epsilon = MINTHICK-.05; % Distance threshold for neighbors (tune this according to your point cloud)
minPts = 4; % Minimum number of points in a cluster

% Step 3: Perform DBSCAN clustering
[idx, ~] = dbscan(XYZUVW, epsilon, minPts);

% Step 5: Separate clusters (surfaces)
Surf1 = XYZUVW(idx == 1, :); % Points in the first cluster
Surf2 = XYZUVW(idx == 2, :); % Points in the second cluste


%% Plot

%{
% Step 4: Visualize the results
figure(1);
scatter3(XYZUVW(:,1), XYZUVW(:,2), XYZUVW(:,3), 10, idx, 'filled');
title('DBSCAN clustering of the point cloud');
xlabel('X');
ylabel('Y');
zlabel('Z');
axis equal

hold off
%}

%% Fit Plane
Sheet_Thick=ST;

[XYZ1,H]=Fit_Plane_2PC(Surf1,Sheet_Thick);

%% Transform 2nd Surface

XYZ2=[Surf2,ones(length(Surf2(:,1)),1);0,0,0,1];
XYZ2=XYZ2*H';
XYZ2=XYZ2(1:end-1,1:3);

%% Make Top surface XYZ1

max1=max(XYZ1(:,3));
max2=max(XYZ2(:,3));

if max2>max1

    Holder1=XYZ1;
    XYZ1=XYZ2;
    XYZ2=Holder1;

end

end