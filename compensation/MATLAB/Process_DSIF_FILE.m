function [xyz1,xyz2,F1,F2]=Process_DSIF_FILE(AA)

%INPUT LOCATION OF DSIF FILE FROM NU MACHINE(.XLS)
%EXTRACT DOWNSAMPLED COORDINATES AND 

AMPL=readtable(AA);
AMPLA=table2array(AMPL);
xyz1=[AMPLA(:,2:4)];
xyz2=[AMPLA(:,5:7)];
F1=[AMPLA(:,14:16)];
F2=[AMPLA(:,17:19)];


%% Remove Stationary and Repetative Points
%remove repeats
[~, indx] = unique(xyz1, 'rows', 'stable');
xyz1=xyz1(indx,:);
F1=F1(indx,:);
xyz2=xyz2(indx,:);
F2=F2(indx,:);

%downsample
%xyz1p=pointCloud(xyz1);
%xyz1ds=pcdownsample(xyz1p,'nonuniformGridSample', 6);


gridSize=.5;
[~, indx] = grid_average_nearest(xyz1, gridSize);



% Find the indices of the removed rows
% Create a logical array that marks which rows from originalPoints were kept
%indx = ismember(xyz1p.Location, xyz1ds.Location, 'rows');

xyz1=xyz1(indx,:);
F1=F1(indx,:);
xyz2=xyz2(indx,:);
F2=F2(indx,:);


%% Filter Forming points

F1p=sqrt(sum(F1.^2,2));
threshold=0;

indx=xyz1(:,3)<threshold;
xyz1=xyz1(indx,:);
xyz2=xyz2(indx,:);
F1=F1(indx,:);
F2=F2(indx,:);
F1p=sqrt(sum(F1.^2,2));

%%
%{


%% Plot

figure(1); 
scatter3(xyz1(:,1),xyz1(:,2),xyz1(:,3),10,F1p,'filled')
title({"F Magnitude on Leading Tool (N)",""}, 'FontSize', 14, 'FontName', 'Georgia', 'FontWeight', 'bold', 'Color', 'black');
colormap default
colorbar
legend("T:75 C, WA:40 deg",'Location','southwest')
view(0, 90)
axis equal
xlim([-32.5 32.5]) % Set X-axis limits from 0 to 1
ylim([-32.5 32.5]) % Set Y-axis limits from 0 to 1
zlim([-40 10]) % Set Z-axis limits from 0 to 1

figure(2); 
scatter3(xyz2(:,1),xyz2(:,2),xyz2(:,3),10,F2p,'filled')
title({"F Magnitude on Supporting Tool (N)",""}, 'FontSize', 14, 'FontName', 'Georgia', 'FontWeight', 'bold', 'Color', 'black')
colormap parula(5)
colorbar
legend("T:75 C, WA:40 deg",'Location','southwest');
view(0, 90)
axis equal
xlim([-32.5 32.5]) % Set X-axis limits from 0 to 1
ylim([-32.5 32.5]) % Set Y-axis limits from 0 to 1
zlim([-40 10]) % Set Z-axis limits from 0 to 1

frac=min(xyz1(:,3));
fprintf('The Fracture Occurs at: %3.4f mm Z \r\n',frac')
%}
end
