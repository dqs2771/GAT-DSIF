close all
clear all

AA="C:\Users\brett\Desktop\Northwestern\Research\ML Machina Labs\Find Delta\sensor2_Toolpath.csv";
BB="C:\Users\brett\Desktop\Northwestern\Research\ML Machina Labs\Find Delta\Trimmed_Scan2.txt";

[XYZ1,N,F1,XYZ2,N2,F2]=Process_Sensor(AA);

%% CONVERT FROM PATH TO CONTACT POINTS

toolr=7.9375;           %Radius of Tool
ST=3;           %Sheet thickness
[XYZ1,XYZ2]=PATH_TO_CONTACTPTS(XYZ1,XYZ2,N,N2,toolr);

%% Process Scan
dg=1;                                           %DOWNSAMPLE
DS=2;                                           %Downsample by Grid AVG Value % MAKE DEPENDANT ON PC PROPERTY                                                     
[UVW,Nu]=Process_Scan(BB,dg,DS);

%% Align Point Clouds

[XYZ1,UVW]=Align_PointClouds(XYZ1,UVW,ST);

%% GET DENSITY

[DensoUVW]=PC_Density(UVW);
[DensoXYZ]=PC_Density(XYZ1);

%% Fit Surface

[funcArrayUVW,V2_funcArrayUVW]=PC_Surf_Fit(UVW,DensoUVW,Nu); 
[funcArrayXYZ,V2_funcArrayXYZ]=PC_Surf_Fit(XYZ1,DensoXYZ,N); 

%% Get DELTA Z

[DeltaZ]=DeltaZ_Calc(XYZ1,UVW,V2_funcArrayUVW);

%% Compute Curvature and Density

[curvature]=PC_Curvature_Calc(XYZ1,V2_funcArrayXYZ);

%% Cluster

%[ClusterIdx, curvature,Denso,funcArray]=Geometry_Cluster(XYZ);

%% DISPLAY

figure(1)
scatter3(XYZ1(:, 1), XYZ1(:, 2), XYZ1(:, 3), 20, DensoXYZ, 'filled');
colorbar;
title('Density of Points');
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal

% Display curvature
figure(2)
scatter3(XYZ1(:, 1), XYZ1(:, 2), XYZ1(:, 3), 20, curvature(:,1), 'filled');
colorbar;
title('Mean Curvature');
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal

figure(3)
scatter3(XYZ1(:, 1), XYZ1(:, 2), XYZ1(:, 3), 20, curvature(:,2), 'filled');
colorbar;
title('X Curvature');
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal

figure(4)
scatter3(XYZ1(:, 1), XYZ1(:, 2), XYZ1(:, 3), 20, curvature(:,3), 'filled');
colorbar;
title('Y Curvature');
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal


figure(5)
scatter3(XYZ1(:, 1), XYZ1(:, 2), XYZ1(:, 3), 20, curvature(:,4), 'filled');
colorbar;
title('Min Normal Curvature');
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal

figure(6)
scatter3(XYZ1(:, 1), XYZ1(:, 2), XYZ1(:, 3), 20, curvature(:,5), 'filled');
colorbar;
title('Max Normal Curvature');
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal


figure(7)
scatter3(XYZ1(:, 1), XYZ1(:, 2), XYZ1(:, 3), 20, DeltaZ, 'filled');
colorbar;
title('DeltaZ (mm)');
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal

%%      Write to CSV FILE

PATHNAMES1=["x1_path","y1_path","z1_path","Nx1_path","Ny1_path","Nz1_path","x_cur","y_cur","mean_cur","minnorm_cur","maxnorm_cur"];
PATHNAMES2=["x2_path","y2_path","z2_path","Nx2_path","Ny2_path","Nz2_path"];
%SCANNAMES=["x_scan","y_scan","z_scan","Nx_scan","Ny_scan","Nz_scan"];
FORCE=["fx1","fy1","fz1","fx2","fy2","fz2"];
OUTPUT=["DELTA_Z"];

Varnam=[PATHNAMES1,PATHNAMES2,FORCE,OUTPUT];
DPack=[XYZ1,N,curvature(:,2),curvature(:,3),curvature(:,1),curvature(:,4),curvature(:,5),XYZ2,N2,F1,F2,DeltaZ];
c=length(DPack(1,:));

Varty=strings(1,c);
Varty(1:end)="double";

tabe=array2table(DPack,'VariableNames',Varnam);
file="C:\Users\brett\Desktop\Northwestern\Research\ML Machina Labs\Find Delta\Data_For_MLR3\ALGN1_14839930056641155566.csv";
writetable(tabe,file);
fileattrib(file,'+w');

