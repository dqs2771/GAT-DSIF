clear all
close all
Partnames=["OVAL","Pyramid","FUNN","ABOWL"];
foldernames=["1","3","4","5",];

for j=1:1
    partname=Partnames(j);
    foldername=foldernames(j);
for i=1:1

numb=num2str(i);

filename=[partname+numb];
load("C:\Users\brett\Desktop\Northwestern\Research\ML Machina Labs\NU Data Aquistition Round "+foldername+"\MATLABDATA\"+filename+".mat")

XYZ1=DSIF_Forces(:,1:3);
F1=DSIF_Forces(:,4:6);
XYZ2=DSIF_Forces(:,7:9);
F2=DSIF_Forces(:,10:12);
[XYZ1,I]=unique(XYZ1,"rows");
[XYZ2,I2]=unique(XYZ2,"rows");
F1=F1(I,:);
F2=F2(I2,:);

N=Point_Normals_Rev2(XYZ1);
N2=Point_Normals_Rev2(XYZ2);

[~,V2_funcArrayXYZ]=PC_Surf_Fit(XYZ1,N); 
pause(10)
[~,V2_funcArrayXYZ2]=PC_Surf_Fit(XYZ2,N2); 
pause(10)
%%


[XYZ1,xlimt,ylimt]=pixleize_ContactPoints(XYZ1,V2_funcArrayXYZ,2);

pause(10)

[XYZ2,~,~]=pixleize_ContactPoints(XYZ2,V2_funcArrayXYZ2,xlimt,ylimt,2);
% Pixleize UVW
pause(10)

%%
N=Point_Normals_Rev2(XYZ1);
N2=Point_Normals_Rev2(XYZ2);

[~,V2_funcArrayXYZ]=PC_Surf_Fit(XYZ1,N);
pause(10)
[Curvature_PixXYZ]=PC_Curvature_Calc(XYZ1,V2_funcArrayXYZ);
pause(10)


[DeltaZ]=DeltaZ_Calc(XYZ1,UVW,V2_funcArrayUVW);
pause(10)

%% Forces
pause(10)
[F1,F2]=ConsolidateForce(DSIF_Forces,XYZ1,XYZ2);
%[F1]=Interpolate_Force(XYZ1,F1);
%[F2]=Interpolate_Force(XYZ2,F2);

F1Mag=sqrt(sum((F1.^2),2));

F2Mag=sqrt(sum((F2.^2),2));
pause(10)


%% Fix THickness

[~, sortIdx] = ismember(XYZ1(:,1:2), UVW(:,1:2), 'rows');

%SORT REST OF UVW PARAMETERS

if any(sortIdx == 0)
    error('Some rows in A are not found in B.');
end

% Reorder B to match A
UVW= UVW(sortIdx, :);
Thickness=Thickness(sortIdx,:);
V2_funcArrayUVW=V2_funcArrayUVW(sortIdx,:);
Curvature_PixUVW=Curvature_PixUVW(sortIdx,:);
Nu=Nu(sortIdx,:);

%Fix Bottom Tool Force


[~, sortIdx] = ismember(XYZ1(:,1:2), XYZ2(:,1:2), 'rows');

%SORT REST OF UVW PARAMETERS

if any(sortIdx == 0)
    error('Some rows in A are not found in B.');
end

XYZ2=XYZ2(sortIdx,:);
N2=N2(sortIdx,:);
F2=F2(sortIdx,:);

[~, sortIdx] = ismember(XYZ1(:,1:2), UVW2(:,1:2), 'rows');

%SORT REST OF UVW PARAMETERS

if any(sortIdx == 0)
    error('Some rows in A are not found in B.');
end

UVW2=UVW2(sortIdx,:);
Nu2=Nu2(sortIdx,:);



%% Diffuse Forces

F2 = diffuse_forces(XYZ1,Triangular2,F2);
F1 = diffuse_forces(XYZ1,Triangular2,F1);

F1Mag=sqrt(sum((F1.^2),2));

F2Mag=sqrt(sum((F2.^2),2));

%% Index Formed Points
outter=2;
if j==4
    outter=1;
end
idx=Index_Formed_Points(DSIF_Forces(:,1:3),XYZ1,outter);

%% Plot
%% DISPLAY

% Display curvature
figure(1)
scatter3(XYZ1(:, 1), XYZ1(:, 2), XYZ1(:, 3), 10, Curvature_PixXYZ(:,1), 'filled');
%colormap(gray)
colorbar;
clim([cmin,cmax]);
title('Mean Curvature Target Part');
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal
%xlim(xlimt)
%ylim(ylimt)

pause(2)

figure(2)
scatter3(XYZ1(:, 1), XYZ1(:, 2), XYZ1(:, 3), 10, Curvature_PixXYZ(:,2), 'filled');
colorbar;
title('X Curvature Target Part');
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal
pause(2)

figure(3)
scatter3(XYZ1(:, 1), XYZ1(:, 2), XYZ1(:, 3), 10, Curvature_PixXYZ(:,3), 'filled');
colorbar;
title('Y Curvature Target Part');
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal
pause(2)

figure(4)
scatter3(UVW(:, 1), UVW(:, 2), UVW(:, 3), 10, Curvature_PixUVW(:,1), 'filled');
colorbar;
clim([cmin,cmax]);
title('Mean Curvature Formed Part');
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal
pause(2)

figure(5)
scatter3(UVW(:, 1), UVW(:, 2), UVW(:, 3), 10, Curvature_PixUVW(:,2), 'filled');
colorbar;
title('X Curvature Formed Part');
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal
pause(2)

figure(6)
scatter3(UVW(:, 1), UVW(:, 2), UVW(:, 3), 10, Curvature_PixUVW(:,3), 'filled');
colorbar;
title('Y Curvature Formed Part');
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal
pause(2)


figure(7)
scatter3(XYZ1(:, 1), XYZ1(:, 2), XYZ1(:, 3), 20, DeltaZ, 'filled');
colorbar;
title('DeltaZ (mm)','FontSize',16);
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal
pause(2)

figure(8)
scatter3(XYZ1(:, 1), XYZ1(:, 2), XYZ1(:, 3), 20, F1Mag, 'filled');
colorbar;
title('Top Tool Force (N)','FontSize',16);
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal
pause(2)

figure(9)
scatter3(XYZ2(:, 1), XYZ2(:, 2), XYZ2(:, 3), 20, F2Mag, 'filled');
colorbar;
title('Bottom Tool Force (N)','FontSize',16);
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal

pause(2)

figure(10)
scatter3(UVW(:, 1), UVW(:, 2), UVW(:, 3), 10, Thickness, 'filled');
colorbar;
title('Thickness of Formed Part');
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal

pause(2)

figure(11)
scatter3(XYZ1(:, 1), XYZ1(:, 2), XYZ1(:, 3), 20, idx, 'filled');
colorbar;
title('Forming Points','FontSize',16);
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal
pause(2)

%% Save

%%      Write to CSV FILE

PATHNAMES1=["x1_path","y1_path","z1_path","Nx1_path","Ny1_path","Nz1_path","x_cur","y_cur","mean_cur","boundary1","boundary2","boundary3","boundary4","FormingIDX"];
PATHNAMES2=["x2_path","y2_path","z2_path","Nx2_path","Ny2_path","Nz2_path"];
SCANNAMES1=["x_scan1","y_scan1","z_scan1","Nx_scan1","Ny_scan1","Nz_scan1"];
SCANNAMES2=["x_scan2","y_scan2","z_scan2","Nx_scan2","Ny_scan2","Nz_scan2"];
FORCE=["fx1","fy1","fz1","fx2","fy2","fz2"];
OUTPUT=["DELTA_Z","THICKNESS"];
Triangles=["Triangle Vertex 1","Triangle Vertex 2","Triangle Vertex 3"];

Varnam=[PATHNAMES1,PATHNAMES2,FORCE,SCANNAMES1,SCANNAMES2,OUTPUT];
DPack=[XYZ1,N,Curvature_PixXYZ(:,2),Curvature_PixXYZ(:,3),Curvature_PixXYZ(:,1),BOUND,idx,XYZ2,N2,F1,F2,UVW,Nu,UVW2,Nu2,DeltaZ,Thickness];

tabe=array2table(DPack,'VariableNames',Varnam);
file="C:\Users\brett\Desktop\Northwestern\Research\ML Machina Labs\NU Data Aquistition Round "+foldername+"\GNN_DATA\"+filename+".csv";
writetable(tabe,file);
fileattrib(file,'+w');

tabe2=array2table(Triangular,'VariableNames',Triangles);
file2="C:\Users\brett\Desktop\Northwestern\Research\ML Machina Labs\NU Data Aquistition Round "+foldername+"\GNN_DATA\"+filename+"Triangles.csv";
writetable(tabe2,file2);
fileattrib(file2,'+w');

save("C:\Users\brett\Desktop\Northwestern\Research\ML Machina Labs\NU Data Aquistition Round "+foldername+"\MATLABDATA\"+filename+"F.mat")

clearvars -except partname foldernames i j Partnames foldername

pause(30)
end
end
