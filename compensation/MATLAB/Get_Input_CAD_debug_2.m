% GET DSIF INPUT GEOMETRY
clear all
% close all  % <-- commented out to avoid closing figures in headless
clc

dsif_id = 6;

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
end

if NU_DATA_ID == 1
    %PRED = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/deltaz_pred_%d.csv', NU_DATA_ID, dsif_id);
    CAD = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/Gogg%d.STL', NU_DATA_ID, dsif_id);
    WorkingFolder = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/Part%d/iterations', NU_DATA_ID,dsif_id);
elseif NU_DATA_ID == 2
    part_id = dsif_id - 5;
    %PRED = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/deltaz_pred_%d.csv', NU_DATA_ID, cone_id);
    CAD = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/Cone%d.STL', NU_DATA_ID, part_id);
    WorkingFolder = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/Part%d/iterations', NU_DATA_ID,part_id);
elseif NU_DATA_ID == 3
    part_id = dsif_id - 10;
    %PRED = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/deltaz_pred_%d.csv', NU_DATA_ID, pyramind_id);
    CAD = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/Pyramid%d.STL', NU_DATA_ID, part_id);
    WorkingFolder = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/Part%d/iterations', NU_DATA_ID, part_id);
elseif NU_DATA_ID == 4
    part_id = dsif_id - 15;
    %PRED = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/deltaz_pred_%d.csv', NU_DATA_ID, funn_id);
    CAD = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/Funn%d.STL', NU_DATA_ID, part_id);
    WorkingFolder = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/Part%d/iterations', NU_DATA_ID,part_id);
elseif NU_DATA_ID == 5
    part_id = dsif_id - 20;
    PRED = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/deltaz_pred_%d.csv', NU_DATA_ID, part_id);
    %filePath = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/ABOWL%d.csv', NU_DATA_ID, abowl_id);
    CAD = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/Oval%d.STL', NU_DATA_ID+1, part_id);
    WorkingFolder = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/Part%d/iterations', NU_DATA_ID,part_id);
elseif NU_DATA_ID == 6
    part_id = dsif_id - 25;
    %PRED = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/deltaz_pred_%d.csv', NU_DATA_ID, oval_id);
    CAD = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/OVAL%d.STL', NU_DATA_ID, part_id);
    WorkingFolder = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/Part%d/iterations', NU_DATA_ID,part_id);

end


fprintf(['Using NU_Data_ID is ' num2str(NU_DATA_ID) ' and dsif_id is ' num2str(dsif_id) ' \n'])

folder_name="InputGuess";
FullFolder = fullfile(WorkingFolder, folder_name);


if ~exist(FullFolder, 'dir')
    mkdir(FullFolder);
end

matfile_name = fullfile(FullFolder, 'InputGuess.mat');  % Single .mat file to save all variables

%% Check if precomputed data exists
if isfile(matfile_name)
    fprintf('Loading precomputed InputGuess data from %s...\n', matfile_name);
    load(matfile_name);  % Loads all variables saved previously
else
    fpringf('InputGuess.m is missing!!')
    return;
end


%% Test

PRED = sprintf('NU_data/NU_DATA_081425/NU_DATASET%d/Part%d/iterations/deltaz_pred_%d.csv', NU_DATA_ID, part_id, part_id);

%Read Predictions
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