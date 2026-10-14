function ptCloud = cadToPointCloud(stlFile, spacing)
% stlSurfaceToPointCloud  Sample an STL *surface* into a point cloud.
%   ptCloud = stlSurfaceToPointCloud("model.stl", spacing)
%   spacing (optional): approximate point spacing (default = 1.0)
%
% No PDE Toolbox needed. Uses built-in stlread when available,
% with a binary-ASCII STL fallback parser included below.

if nargin < 2 || isempty(spacing)
    spacing = 1.0;
end

% --- Read STL as surface triangles (F) and vertices (V)
try
    S = stlread(stlFile);  % works in newer MATLAB versions
    if isa(S,'triangulation')
        F = S.ConnectivityList; V = S.Points;
    elseif isstruct(S)
        if isfield(S,'ConnectivityList'), F = S.ConnectivityList; V = S.Points;
        else, F = S.faces; V = S.vertices;
        end
    else
        error('Unrecognized stlread return type.');
    end
catch
    [F,V] = local_readSTL_fallback(stlFile); % binary/ASCII fallback
end

% --- Uniform sampling over surface triangles
v1 = V(F(:,1),:); v2 = V(F(:,2),:); v3 = V(F(:,3),:);
A  = 0.5 * vecnorm(cross(v2 - v1, v3 - v1, 2), 2, 2);   % triangle areas
nPerTri = max(1, round(A / (spacing^2)));               % ~1 pt per spacing^2 area
totalN  = sum(nPerTri);

Q = zeros(totalN,3);
idx = 1;
for i = 1:size(F,1)
    n = nPerTri(i); if n==0, continue; end
    a=v1(i,:); b=v2(i,:); c=v3(i,:);
    u = rand(n,1); v = rand(n,1);
    swap = u+v > 1; u(swap)=1-u(swap); v(swap)=1-v(swap);
    w = 1 - u - v;
    Q(idx:idx+n-1,:) = u.*a + v.*b + w.*c;
    idx = idx + n;
end
if idx <= totalN, Q(idx:end,:) = []; end

% Light dedup
Q = unique(round(Q,9), 'rows');

% Build MATLAB pointCloud
ptCloud = pointCloud(Q);

end

% ---------- Fallback STL reader (binary first, ASCII if needed) ----------
function [F,V] = local_readSTL_fallback(fname)
fid = fopen(fname,'rb');
if fid < 0, error('Cannot open file: %s', fname); end
c = onCleanup(@() fclose(fid));
hdr = fread(fid,80,'*uint8');
if numel(hdr) < 80, error('Invalid STL header.'); end
ntri = fread(fid,1,'*uint32');
if isempty(ntri)
    % ASCII fallback
    fclose(fid);
    [F,V] = local_readSTL_ascii(fname);
    return;
end
% Try binary parse
Vraw = zeros(ntri*3,3,'single');
F    = reshape(1:(ntri*3),3,[])';
for i = 1:ntri
    fseek(fid,12,0);                           % skip normal (3 floats)
    v = fread(fid,9,'*single');                % 3 vertices
    attr = fread(fid,1,'*uint16'); %#ok<NASGU> % skip attribute
    if numel(v) ~= 9
        % fallback to ASCII if binary parse fails mid-file
        [F,V] = local_readSTL_ascii(fname); 
        return;
    end
    Vraw( (3*i-2):(3*i), : ) = reshape(v,3,3)';
end
% Merge duplicate vertices
[V,~,ix] = unique(round(Vraw,9),'rows','stable');
F = reshape(ix,3,[])';
end

function [F,V] = local_readSTL_ascii(fname)
fid = fopen(fname,'r');
if fid<0, error('Cannot open STL: %s',fname); end
c = onCleanup(@() fclose(fid));
Vlist = [];
F = [];
vbuf = zeros(3,3);
vi = 0; ti = 0;
while true
    t = fgetl(fid);
    if ~ischar(t), break; end
    t = strtrim(t);
    if strncmpi(t,'vertex',6)
        vi = vi+1;
        nums = sscanf(t,'vertex %f %f %f');
        vbuf(vi,:) = nums(:)';
        if vi==3
            Vlist = [Vlist; vbuf]; %#ok<AGROW>
            ti = ti+1;
            F(ti,:) = size(Vlist,1)-2:size(Vlist,1); %#ok<AGROW>
            vi = 0;
        end
    end
end
[V,~,ix] = unique(round(Vlist,9),'rows','stable');
F = reshape(ix,3,[])';
end
