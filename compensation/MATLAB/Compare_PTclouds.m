function rmse=Compare_PTclouds(AA,BB,ST)

%COMPARE TWO SETS OF SCANS
%INPUT: AA&BB-Locations of scan xyz files (.txt/.csv), St-sheet Thickness
%OUTPUT-RMSE OF ICP BEST FIT FUNCTION

[XYZ,~]=Process_PointCloud(AA,1,.5);         %process and downsample

[UVW,~]=Process_PointCloud(BB,1,.5);

%% CENTER PARTS AT ZERO AND ALIGN XY

[XYZ,~]=Fit_Plane_2PC(XYZ,ST);
[UVW,~]=Fit_Plane_2PC(UVW,ST);

XYZp=pointCloud(XYZ);
UVWp=pointCloud(UVW);

[~,loc,rmse]=pcregistericp(XYZp,UVWp);

xyzp=loc.Location;

figure(1)
scatter3(UVW(:,1),UVW(:,2),UVW(:,3))
hold on
scatter3(xyzp(:,1),xyzp(:,2),xyzp(:,3))
axis equal
title({"SCAN COMPARISON";""})

legend("Scan1","Scan2",'Location','southeast')

end
