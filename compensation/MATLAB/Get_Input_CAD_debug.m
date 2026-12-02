% GET DSIF INPUT GEOMETRY
clear all
% close all  % <-- commented out to avoid closing figures in headless
clc

dsif_id = 41;

data_suite = 'NU_DATA_061826_brett';
base_data_dir = fullfile('NU_data', data_suite);

if dsif_id <= 5
    NU_DATA_ID = 1;
elseif dsif_id > 5 && dsif_id <= 10
    NU_DATA_ID = 2;
elseif dsif_id > 10 && dsif_id <= 15
    NU_DATA_ID = 3;
elseif dsif_id > 15 && dsif_id <= 20
    NU_DATA_ID = 4;
elseif dsif_id > 20 && dsif_id <= 25
    NU_DATA_ID = 5;

elseif dsif_id > 30 && dsif_id <= 35
    NU_DATA_ID = 7;

elseif dsif_id > 35 && dsif_id <= 40
    NU_DATA_ID = 8;

elseif dsif_id > 40 && dsif_id <= 45
    NU_DATA_ID = 9;

elseif dsif_id > 50 && dsif_id <=55
    NU_DATA_ID = 11;

elseif dsif_id >55 && dsif_id <=60
    NU_DATA_ID = 12;

elseif dsif_id >60 && dsif_id <=65
    NU_DATA_ID = 13;

end

if NU_DATA_ID == 1
    %PRED = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('deltaz_pred_%d.csv', dsif_id));
    CAD = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Gogg%d.STL', dsif_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Part%d', dsif_id), 'iterations');
elseif NU_DATA_ID == 2
    part_id = dsif_id - 5;
    %PRED = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('deltaz_pred_%d.csv', cone_id));
    CAD = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Cone%d.STL', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');
elseif NU_DATA_ID == 3
    part_id = dsif_id - 10;
    %PRED = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('deltaz_pred_%d.csv', pyramind_id));
    CAD = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Pyramid%d.STL', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');
elseif NU_DATA_ID == 4
    part_id = dsif_id - 15;
    %PRED = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('deltaz_pred_%d.csv', funn_id));
    CAD = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Funn%d.STL', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');
elseif NU_DATA_ID == 5
    part_id = dsif_id - 20;
    %PRED = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('deltaz_pred_%d.csv', part_id));
    %filePath = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('ABOWL%d.csv', abowl_id));
    CAD = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID+1), sprintf('Oval%d.STL', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');
elseif NU_DATA_ID == 6
    part_id = dsif_id - 25;
    %PRED = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('deltaz_pred_%d.csv', oval_id));
    CAD = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('OVAL%d.STL', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');

elseif NU_DATA_ID == 7
    part_id = dsif_id - 30;
    CAD = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), 'GNN_DATA', sprintf('Bird%d.STL', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');

elseif NU_DATA_ID == 8
    part_id = dsif_id - 35;
    CAD = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), 'GNN_DATA', sprintf('Triangle%d.STL', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');

elseif NU_DATA_ID == 9
    part_id = dsif_id - 40;
    CAD = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), 'GNN_DATA', sprintf('Machina%d.stl', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');

elseif NU_DATA_ID == 11
    part_id = dsif_id-50
    CAD = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), 'GNN_DATA', sprintf('Hexagon%d.STL', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');

elseif NU_DATA_ID == 12
    part_id = dsif_id-55;
    %PRED = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('deltaz_pred_%d.csv', oval_id));
    CAD = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), 'GNN_DATA', sprintf('GOGG%d.STL', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');

elseif NU_DATA_ID == 13
    part_id = dsif_id - 60
    CAD = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), 'GNN_DATA', sprintf('MachinaPart%d.stl', part_id));
    WorkingFolder = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations');

end



fprintf(['Using NU_Data_ID is ' num2str(NU_DATA_ID) ' and dsif_id is ' num2str(dsif_id) ' \n'])

ptCloud = cadToPointCloud(CAD, .5);

%PRED="/home/dqs2771/Graph_Modeling/matlab_R2025b_Linux/code/brett_v3/delta_pred_6_1.csv";

%WorkingFolder="/home/dqs2771/Graph_Modeling/matlab_R2025b_Linux/code/brett_v3/";
%WorkingFolder = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), 'iterations');

if ~exist(WorkingFolder, 'dir')
    mkdir(WorkingFolder);
end
folder_name="InputGuess";
FullFolder = fullfile(WorkingFolder, folder_name);

%fprintf(FullFolder)

if ~exist(FullFolder, 'dir')
    mkdir(FullFolder);
end

matfile_name = fullfile(FullFolder, 'InputGuess.mat');  % Single .mat file to save all variables

%% Check if precomputed data exists
if isfile(matfile_name)
    fprintf('Loading precomputed InputGuess data from %s...\n', matfile_name);
    load(matfile_name);  % Loads all variables saved previously
else
    fprintf('Precomputed InputGuess data not found, performing calculations...\n');

    %% Step 0: Load/initialize point cloud
    XYZ1 = ptCloud.Location;

    zmax = max(XYZ1(:,3))
    % XYZ1(XYZ1(:,3) > 0, 3) = 0;
    XYZ1(:,3) = XYZ1(:,3)-zmax; % replaced this with proper
    zmax = max(XYZ1(:,3))
    if mean(XYZ1(:,3)) > 0
        R = [1  0   0;     % 180° about x flips Y and Z
             0 -1   0;
             0  0 -1];
        XYZ1 = (R * XYZ1')';           % apply rotation
    end

    % Compute min bounding box centroid and center XY
    [B, centroid] = minBoundingBox(XYZ1(:,1:2));
    XYZ1 = [XYZ1(:,1:2)-centroid, XYZ1(:,3)];

    DSIFXYZ=XYZ1;

    %% Step 1: Initial normals & surface fit
    N = Point_Normals_Rev2(XYZ1);
    [~, V2_funcArrayXYZ] = PC_Surf_Fit(XYZ1, N);

    XYZ1 = SmoothXYZ(XYZ1, V2_funcArrayXYZ); % 0617 - NEW SMOOTH
    
    %% Step 2: Pixelize contact points
    [XYZ1, xlimt, ylimt] = pixleize_ContactPoints(XYZ1, V2_funcArrayXYZ, 2);

    %% Step 3: Recompute normals and surface fit
    N = Point_Normals_Rev2(XYZ1);
    [~, V2_funcArrayXYZ] = PC_Surf_Fit(XYZ1, N);

    %% Step 4: Curvature calculation
    Curvature_PixXYZ = PC_Curvature_Calc(XYZ1, V2_funcArrayXYZ);

    %% Step 4.1: Smoothing!
    [XYZ1, Curvature_PixXYZ] = ...
        SmoothPointCloudPixleOrder( ...
            XYZ1, ...
            Curvature_PixXYZ, ...
            10);

    % Lift smoothed CAD so highest sheet plane is exactly Z = 0
    zmax_after_smooth = max(XYZ1(:,3));
    fprintf('zmax after smoothing before lift = %.12f\n', zmax_after_smooth);
    
    XYZ1(:,3) = XYZ1(:,3) - zmax_after_smooth;
    
    fprintf('zmax after lift = %.12f\n', max(XYZ1(:,3)));

    %% Step 4.2: Re-calc the Normals
    N = Point_Normals_Rev2(XYZ1);

    %% Step 5: Forming idx

    idx=Index_Formed_Points(DSIFXYZ,XYZ1,2);

    %% Step 6: Node index
    % node_index = (1:size(XYZ1, 1))';
    node_index = (0:size(XYZ1, 1)-1)'; % node 0 is set! (python)


    %% Step 7: Save all variables to .mat for future use
    save(matfile_name, 'XYZ1', 'V2_funcArrayXYZ', 'xlimt', 'ylimt', 'Curvature_PixXYZ', 'N', 'centroid', 'B','idx', 'node_index', 'dsif_id');

    fprintf('DONE Initial Calc and saved to %s\n', matfile_name);
end

%% Triangulation

[Triangular]=STL_Triangulation(XYZ1);
a=min(Triangular,[],2);
[~,I] = sort(a);
Triangular2=Triangular(I,:);

[BOUND]=Min_Boundary_Distance(XYZ1);


%%      Write to CSV FILE
PATHNAMES1=["x1_path","y1_path","z1_path","Nx1_path","Ny1_path","Nz1_path","x_cur","y_cur","mean_cur","minnorm_cur","maxnorm_cur","FormingIDX","node_index", "x1_path_norm", 'y1_path_norm', 'z1_path_norm'];
%SCANNAMES=["x_scan","y_scan","z_scan","Nx_scan","Ny_scan","Nz_scan"];
Triangles=["Triangle Vertex 1","Triangle Vertex 2","Triangle Vertex 3"];

Varnam=[PATHNAMES1];
DPack=[XYZ1,N,Curvature_PixXYZ(:,2),Curvature_PixXYZ(:,3),Curvature_PixXYZ(:,1),Curvature_PixXYZ(:,4),Curvature_PixXYZ(:,5),idx,node_index, XYZ1(:,1), XYZ1(:,2), XYZ1(:,3)];

%filename="InputGuess";

tabe=array2table(DPack,'VariableNames',Varnam);
%file=WorkingFolder+filename+".csv";
file=FullFolder+"/Node_feat.csv";

writetable(tabe,file);
fileattrib(file,'+w');

tabe2=array2table(Triangular2,'VariableNames',Triangles);
%file2=WorkingFolder+filename+"Triangles.csv";
file2=FullFolder+"/Triangles.csv";

writetable(tabe2,file2);
fileattrib(file2,'+w');

%{

%Read Predictions

PRED = fullfile(base_data_dir, sprintf('NU_DATASET%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations', sprintf('deltaz_pred_%d.csv', part_id));

AMPL=readtable(PRED, 'VariableNamingRule', 'preserve');
AMPLA=table2array(AMPL);

DELTAZPRED=AMPLA;

[DELTAZPRED]=FakeGNN(XYZ1);
ll=length(XYZ1(:,1));
SF=-ones(ll,1);        %Scale factor for delta Z

% Start Loop to optimize
counter=0;
error=100;
errormax=100;
EROOR=[];
% figure;  % <-- commented out to avoid GUI
ERROR_MEAN_TRACE = nan(10,1);   % mean |Error| per iteration
ERROR_MAX_TRACE  = nan(10,1);   % max  |Error| per iteration
%}



