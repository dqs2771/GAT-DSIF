% GET DSIF INPUT GEOMETRY
clear all
% close all  % <-- commented out to avoid closing figures in headless
clc
% i should make like a meta data loader, baiscally I alter the csv file or
% text that is then read by matlab 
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
    part_id = dsif_id-50;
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



temp_loop_folder = 'temp_loader_MATLAB_loop';
full_temp_loop_folder = fullfile(WorkingFolder, temp_loop_folder);


fprintf(['Using NU_Data_ID is ' num2str(NU_DATA_ID) ' and dsif_id is ' num2str(dsif_id) ' \n'])

matfile_name = fullfile(full_temp_loop_folder, 'iteration.mat');

%matfile_name = fullfile(FullFolder, 'InputGuess.mat');

%% Check if precomputed data exists
if isfile(matfile_name)
    fprintf('Loading previous iteration temp data from %s...\n', matfile_name);
    load(matfile_name);  % Loads all variables saved previously
else
    fprintf('Previous iteration is missing!!')
    return;
end


%% Test

PRED = fullfile(base_data_dir, sprintf('NU_Dataset%d', NU_DATA_ID), sprintf('Part%d', part_id), 'iterations', 'temp_loader_MATLAB', sprintf('deltaz_pred_%d.csv', dsif_id));

%Read Predictions
AMPL=readtable(PRED, 'VariableNamingRule', 'preserve');
AMPLA=table2array(AMPL);

DELTAZPRED=AMPLA;

ll=length(XYZ1(:,1));
SF=ones(ll,1);        %Scale factor for delta Z

% red hering we don't use deltaz here
%[~, DELTAZPRED] = SmoothPointCloudPixleOrder(XYZ1, DELTAZPRED, 2);

matfile_name_itr = fullfile(WorkingFolder, sprintf('iteration_%d.mat', counter));  % Single .mat file to save all variables
matfile_name_temp = fullfile(full_temp_loop_folder, sprintf('iteration.mat'));


if isfile(matfile_name_itr)
    fprintf('Loading precomputed iteration data from %s...\n', matfile_name_itr);
    fprintf('Current iteration count is %s...\n', num2str(counter));
    load(matfile_name_itr);  % Loads all variables saved previously
else
    fprintf('Computing the surface fit for iterations... \n');
    
    XYZGUESS=[XYZ1(:,1:2),ZGuess];          %Guess for optimal geo
    fprintf('ZGuess1 | Min: %.6f | Max: %.6f\n', min(ZGuess), max(ZGuess));
    [~, ZGuess] = SmoothPointCloudPixleOrder(XYZ1, ZGuess, 10);
    fprintf('ZGuess2 | Min: %.6f | Max: %.6f\n', min(ZGuess), max(ZGuess));
    
    XYZGUESS=[XYZ1(:,1:2),ZGuess];          %Guess for optimal geo
    
    [XYZGUESS,idx]=PrepareForGNNLoop(XYZGUESS, XYZ1);
    
    [XYZGUESS, ~] = SmoothPointCloudPixleOrder(XYZGUESS, [], 10);
    
    ZGuess = XYZGUESS(:,3);
    fprintf('ZGuess3 | Min: %.6f | Max: %.6f\n', min(ZGuess), max(ZGuess));

    %% Prepare for GNN
    N = Point_Normals_Rev2(XYZGUESS);
    [~, V2_funcArrayXYZ] = PC_Surf_Fit(XYZGUESS, N);

    %XYZGUESS = SmoothXYZ(XYZGUESS, V2_funcArrayXYZ);

    N = Point_Normals_Rev2(XYZGUESS);

    %%%%% Normally Commented Out %%%%%
    %[XYZGUESS, xlimt, ylimt] = pixleize_ContactPoints(XYZGUESS, V2_funcArrayXYZ, 1);
    %[XYZGUESS,~,~]=pixleize_ContactPoints(XYZGUESS,V2_funcArrayXYZ,1,xlimt,ylimt);
    %N = Point_Normals_Rev2(XYZGUESS);
    %[~,V2_funcArrayXYZ]=PC_Surf_Fit(XYZGUESS, N);
    %%%%% -----------------------%%%%%%
    [Curvature_PixXYZ]=PC_Curvature_Calc(XYZGUESS, V2_funcArrayXYZ);


    [~, Curvature_PixXYZ] = ...
        SmoothPointCloudPixleOrder( ...
            XYZGUESS, ...
            Curvature_PixXYZ, ...
            15);

    [~, Curvature_PixXYZ] = ...
        SmoothPointCloudPixleOrder( ...
            XYZGUESS, ...
            Curvature_PixXYZ, ...
            7);

    [~, N] = ...
        SmoothPointCloudPixleOrder( ...
            XYZGUESS, ...
            N, ...
            15);

    [~, N] = ...
        SmoothPointCloudPixleOrder( ...
            XYZGUESS, ...
            N, ...
            3);


    %idx=Index_Formed_Points(XYZGUESS,XYZ1,2);
    
    idx =idx;

    %node_index = (1:size(XYZGUESS, 1))';
    node_index = (0:size(XYZ1, 1)-1)'; % node 0 is set! (python)

    matfile_name_itr = fullfile(WorkingFolder, sprintf('iteration_%d.mat', counter));  % Single .mat file to save all variables

    save(matfile_name_itr, 'XYZ1', 'XYZGUESS', 'ZGuess', 'V2_funcArrayXYZ', 'xlimt', 'ylimt', 'Curvature_PixXYZ', 'N', 'centroid', 'B','idx', 'node_index', 'counter');
    save(matfile_name_temp, 'XYZ1', 'XYZGUESS', 'ZGuess', 'V2_funcArrayXYZ', 'xlimt', 'ylimt', 'Curvature_PixXYZ', 'N', 'centroid', 'B','idx', 'node_index', 'counter');

end



save(matfile_name_itr, 'XYZ1', 'XYZGUESS', 'ZGuess', 'Z_prev', 'r_prev', 'V2_funcArrayXYZ', 'xlimt', 'ylimt', 'Curvature_PixXYZ', 'N', 'centroid', 'B','idx', 'node_index', 'counter');
save(matfile_name_temp, 'XYZ1', 'XYZGUESS', 'ZGuess', 'Z_prev', 'r_prev', 'V2_funcArrayXYZ', 'xlimt', 'ylimt', 'Curvature_PixXYZ', 'N', 'centroid', 'B','idx', 'node_index', 'counter');


%% Save Results

[Triangular]=STL_Triangulation(XYZGUESS);
a=min(Triangular,[],2);
[~,I] = sort(a);
Triangular2=Triangular(I,:);
[BOUND]=Min_Boundary_Distance(XYZGUESS);


PATHNAMES1=["x1_path","y1_path","z1_path","Nx1_path","Ny1_path","Nz1_path","x_cur","y_cur","mean_cur","minnorm_cur","maxnorm_cur","FormingIDX","node_index", "x1_path_norm", 'y1_path_norm', 'z1_path_norm'];
%SCANNAMES=["x_scan","y_scan","z_scan","Nx_scan","Ny_scan","Nz_scan"];
Triangles=["Triangle Vertex 1","Triangle Vertex 2","Triangle Vertex 3"];

Varnam=[PATHNAMES1];
DPack=[XYZGUESS,N,Curvature_PixXYZ(:,2),Curvature_PixXYZ(:,3),Curvature_PixXYZ(:,1),Curvature_PixXYZ(:,4),Curvature_PixXYZ(:,5),idx,node_index, XYZGUESS];

tabe=array2table(DPack,'VariableNames',Varnam);

%file=WorkingFolder+"/Node_feat_1.csv";
file = fullfile(WorkingFolder, sprintf("Node_feat_%d.csv", counter));
writetable(tabe,file);
fileattrib(file,'+w');
tabe2=array2table(Triangular2,'VariableNames',Triangles);

file2 = fullfile(WorkingFolder, sprintf("Triangles_%d.csv", counter));
writetable(tabe2,file2);
fileattrib(file2,'+w');

% TO PYTHON!!
