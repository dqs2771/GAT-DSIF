%% Process NU Dataset GNN Data

clear; clc;

idx = 1;

input_base_dir = '/home/dqs2771/Graph_Modeling/Graph_DSIF_Modeling/Machina_Labs_Data/Sinas_Legacy/deltaz/NU_data/NU_DATA_020326_mc';

output_base_dir = '/home/dqs2771/Graph_Modeling/Graph_DSIF_Modeling/Machina_Labs_Data/Sinas_Legacy/deltaz/NU_data/NU_DATA_061726_MATLAB';

for NU_ID = 12:12
    input_gnn_dir = fullfile( ...
        input_base_dir, ...
        sprintf('NU_Dataset%d', NU_ID), ...
        'GNN_DATA');

    output_gnn_dir = fullfile( ...
        output_base_dir, ...
        sprintf('NU_Dataset%d', NU_ID), ...
        'GNN_DATA');

    if ~exist(output_gnn_dir, 'dir')
        mkdir(output_gnn_dir);
    end

    csv_files = dir(fullfile(input_gnn_dir, '*.csv'));

    % Ignore triangle files if they already exist in source folder
    csv_files = csv_files(~contains({csv_files.name}, 'Triangles'));

    [~, sort_idx] = sort({csv_files.name});
    csv_files = csv_files(sort_idx);

    for dsif_id = 1:length(csv_files)

        csv_name = erase(csv_files(dsif_id).name, '.csv');
        csv_path = fullfile(csv_files(dsif_id).folder, csv_files(dsif_id).name);

        fprintf('Processing NU_Dataset%d | dsif_id = %d/%d | %s\n', ...
            NU_ID, dsif_id, length(csv_files), csv_files(dsif_id).name);

        %% Load CSV

        T = readtable(csv_path);

        x1_path = T.x1_path;
        y1_path = T.y1_path;
        z1_path = T.z1_path;

        % Flatten positive z values to zero
        z1_path(z1_path > 0) = 0;

        XYZ1 = [x1_path, y1_path, z1_path];

        %% Step 1: Initial normals & surface fit

        N = Point_Normals_Rev2(XYZ1);

        [~, V2_funcArrayXYZ] = PC_Surf_Fit(XYZ1, N);

        XYZ1 = SmoothXYZ(XYZ1, V2_funcArrayXYZ);

        N = Point_Normals_Rev2(XYZ1);

        Curvature_PixXYZ = PC_Curvature_Calc(XYZ1, V2_funcArrayXYZ);

        [XYZ1, Curvature_PixXYZ] = ...
            SmoothPointCloudPixleOrder( ...
                XYZ1, ...
                Curvature_PixXYZ, ...
                10);
        
        N = Point_Normals_Rev2(XYZ1);

        node_index = (0:size(XYZ1, 1)-1)'; % node 0 is set! (python)

        Triangular = STL_Triangulation(XYZ1);

        a = min(Triangular, [], 2);
        [~, I] = sort(a);
        Triangular2 = Triangular(I, :);

        BOUND = Min_Boundary_Distance(XYZ1);

        %% Package Node Features

        PATHNAMES1 = [ ...
            "x1_path", ...
            "y1_path", ...
            "z1_path", ...
            "Nx1_path", ...
            "Ny1_path", ...
            "Nz1_path", ...
            "x_cur", ...
            "y_cur", ...
            "mean_cur", ...
            "minnorm_cur", ...
            "maxnorm_cur", ...
            "node_index", ...
            "x1_path_norm", ...
            "y1_path_norm", ...
            "z1_path_norm"];

        Triangles = [ ...
            "Triangle Vertex 1", ...
            "Triangle Vertex 2", ...
            "Triangle Vertex 3"];

        Varnam = PATHNAMES1;

        % idx is assumed to already exist or be created elsewhere
        DPack = [ ...
            XYZ1, ...
            N, ...
            Curvature_PixXYZ(:, 2), ...
            Curvature_PixXYZ(:, 3), ...
            Curvature_PixXYZ(:, 1), ...
            Curvature_PixXYZ(:, 4), ...
            Curvature_PixXYZ(:, 5), ...
            node_index, ...
            XYZ1];

        tabe = array2table(DPack, 'VariableNames', Varnam);

        tabe2 = array2table(Triangular2, 'VariableNames', Triangles);

        %% Save Files

        node_file = fullfile(output_gnn_dir, sprintf('%s.csv', csv_name));
        tri_file  = fullfile(output_gnn_dir, sprintf('%sTriangles.csv', csv_name));

        writetable(tabe, node_file);
        fileattrib(node_file, '+w');

        writetable(tabe2, tri_file);
        fileattrib(tri_file, '+w');

    end

end

disp('Finished processing all NU datasets.');