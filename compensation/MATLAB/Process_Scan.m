function [UVW,UVW2]=Process_Scan(AA,dg,DS)

%Processes XYZ SCAN DATA
%INPUT:AA- FILE LOCATION, dg=1 for downsample,
%DS-  downsample grid averagenumber
%OUTPUT: Point NORMALS and downsampled XYZ DATA

%% Process Point Cloud

PC=readtable(AA);
PCA=table2array(PC);

UVW=PCA(:,1:3);

UVWp=pointCloud(UVW);

if dg==1
    UVWp=pcdownsample(UVWp,'gridAverage',DS);
    UVW=UVWp.Location;
end

end
