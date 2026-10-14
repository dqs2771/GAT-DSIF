function [XYZ,idx]=PrepareForGNNLoop(XYZ,XYZ1)

GridXY = XYZ(:,1:2); 
ST=1.6;
TOOLTIP=10;     %Diameter
dz=0.5;
res=.5;

outter=1;

[XYZ,~]=FilterOutSheet(XYZ,ST);
Z_FILTERED = XYZ(:,3);
fprintf('Z_Filtered | Min: %.6f | Max: %.6f\n', min(Z_FILTERED), max(Z_FILTERED));
idx=DBREMOVE(XYZ,.5);
XYZ=XYZ(idx,:);

[XYZ,~]= Align_PointClouds(XYZ1,XYZ,1.6,0,2);
% [B, centroid] = minBoundingBox(XYZ(:,1:2));
% XYZ = [XYZ(:,1:2)-centroid, XYZ(:,3)];

DSIFXYZ=XYZ;

[Triangular]=STL_Triangulation(XYZ);

%% Filter Triangular points outside the distance threshold

threshold=7;

% Get vertex coordinates for each triangle
V1 = XYZ(Triangular(:,1), :);  % Nx3
V2 = XYZ(Triangular(:,2), :);
V3 = XYZ(Triangular(:,3), :);

% Compute edge lengths
edge1 = sqrt(sum((V1 - V2).^2, 2));  % Edge from V1 to V2
edge2 = sqrt(sum((V2 - V3).^2, 2));  % Edge from V2 to V3
edge3 = sqrt(sum((V3 - V1).^2, 2));  % Edge from V3 to V1

% Check if all edges are within threshold
keepMask = edge1 <= threshold & edge2 <= threshold & edge3 <= threshold;

% Filter Triangular
Triangular = Triangular(keepMask, :);
a=min(Triangular,[],2);
[~,I] = sort(a);
Triangular2=Triangular(I,:);

[Slicepts]=SliceZDirectionMachina(XYZ,Triangular2,dz,res);

%% UNDO BOUNDING BOX

xymove=[0,0;];

zmax=max(Slicepts(:,3));

XYZ=[XYZ(:,1:2)+xymove,XYZ(:,3)-zmax-.01];
Slicepts=[Slicepts(:,1:2)+xymove,Slicepts(:,3)-zmax-.01];
C = flipud(unique(Slicepts(:,3)));
zlevelnumber = numel(C);

N=Point_Normals_Rev2(XYZ);
[~,V2_funcArrayXYZ]=PC_Surf_Fit(XYZ,N);
XYZ = SmoothXYZ(XYZ, V2_funcArrayXYZ);
[XYZ,~,~]=pixleize_ContactPoints_Grid(XYZ,V2_funcArrayXYZ,2,[],[],GridXY);

idx=Index_Formed_Points(DSIFXYZ,XYZ,outter);

%%

function [allPts]=SliceZDirectionMachina(XYZ,Tri,dz,res)
% Inputs:
% XYZ : Nx3 vertex coordinates
% Tri : Mx3 triangle indices

% z-levels to slice at
[minZ, maxZ] = bounds(XYZ(:,3));

% Precompute per-triangle min/max Z (M x 1)
triZ = [XYZ(Tri(:,1),3) XYZ(Tri(:,2),3) XYZ(Tri(:,3),3)];
minZt = min(triZ,[],2);
maxZt = max(triZ,[],2);

allPts = [];
%figure (1); 
k=0;
successSlice=0;
zslice=maxZ;
triggered=0;
dzfine=0.05;
ptptol=2;
zslice=zslice+dz-0.01;

while successSlice<1

    zslice = zslice-dz;

    dBottom = abs(zslice - minZ);
    dTop    = abs(maxZ - zslice);

    % flag: 1 if closer to top, 0 if closer to bottom
    isCloserToTop = dTop < dBottom;

    % --- candidate triangles (filter) ---
    mask = (minZt <= zslice) & (maxZt >= zslice);
    TriC = Tri(mask,:);  % subset of triangles

    if size(TriC,1)<20
        k=k+1;
        if isCloserToTop
            zslice=zslice+dz-dzfine;
        else
            zslice=zslice+2*dz-dzfine;
            triggered=true;            
        end

        if k>10000
            dzfine=dzfine/10;
        end

        continue
    end

    % --- get vertices for candidate triangles ---
    V1 = XYZ(TriC(:,1),:);
    V2 = XYZ(TriC(:,2),:);
    V3 = XYZ(TriC(:,3),:);

    % stack edges [v1-v2; v2-v3; v3-v1]
    E1 = [V1 V2];
    E2 = [V2 V3];
    E3 = [V3 V1];
    Edges = [E1; E2; E3];  % (3*#cand) x 6

% --- compute intersections vectorized ---
v1 = Edges(:,1:3);
v2 = Edges(:,4:6);
z1 = v1(:,3); 
z2 = v2(:,3);

% --- valid if edge actually crosses zslice (avoid near-parallel edges) ---
epsZ = 1e-4;  % tolerance for flat/parallel edges
maskE = ((z1 - zslice).*(z2 - zslice) <= 0) & (abs(z2 - z1) > epsZ);

% apply mask to edges
v1 = v1(maskE,:);
v2 = v2(maskE,:);
z1 = z1(maskE);
z2 = z2(maskE);

% --- intersection points ---
t = (zslice - z1) ./ (z2 - z1);
P = v1 + t.*(v2 - v1);

% optional cleanup to remove duplicates
    P = unique(round(P,4),'rows');
    [P,~] = sortPointsCCW_improved(P);

    %     clf; hold on; axis equal
    % trisurf(Tri, XYZ(:,1), XYZ(:,2), XYZ(:,3), ...
    %     'FaceAlpha',0.05,'EdgeColor','none','FaceColor',[0.7 0.7 0.7])
    % 
    % % Highlight candidate triangles
    % trisurf(TriC, XYZ(:,1), XYZ(:,2), XYZ(:,3), ...
    %     'FaceAlpha',0.3,'EdgeColor','k','FaceColor','cyan')
    % 
    % % Intersection points
    % plot3(P(:,1),P(:,2),P(:,3),'ro','MarkerSize',5,'MarkerFaceColor','r')
    % 
    % 
    % 
    % % Slice plane (optional for visualization)
    % patch('XData',[-1 1 1 -1]*range(XYZ(:,1))/2 + mean(XYZ(:,1)), ...
    %       'YData',[-1 -1 1 1]*range(XYZ(:,2))/2 + mean(XYZ(:,2)), ...
    %       'ZData',zslice*ones(1,4), ...
    %       'FaceAlpha',0.1,'FaceColor','yellow','EdgeColor','none');
    % 
    % xlabel('X'); ylabel('Y'); zlabel('Z')
    % title(sprintf('Slice at Z = %.2f (%d tris)', zslice, size(TriC,1)))
    % drawnow
    % pause(0.2)   % pause so you can watch
    % % Intersection points
    % plot3(P(:,1),P(:,2),P(:,3),'ro','MarkerSize',5,'MarkerFaceColor','r')
    % plot3(P(:,1),P(:,2),P(:,3),'b')

    PtR=[P(2:end,:)-P(1:end-1,:);P(1,:)-P(end,:)];
    PtDist=sqrt(sum(PtR(:,1:2).^2,2));
    step=0.01;

    % Is close to bottom or top

    if any(PtDist>ptptol)

        if isCloserToTop
            zslice=zslice+dz-dzfine;
        else
            zslice=zslice+2*dz-dzfine;
            triggered=true;
        end
        %pause(0.01)
        continue
        
    end
         P(:,1:2) = smoothdata(P(:,1:2), 'movmean', 10);
         allPts = [allPts; P];

         if triggered
            successSlice=successSlice+1;
         end

         triggered=false;
         k=0;

end

Slicepts=allPts;

    C=flipud(unique(Slicepts(:,3)));
    zlevelnumber=length(C);
        allPts = [];
    for i=1:zlevelnumber

        P=Slicepts(Slicepts(:,3)==C(i),:);
        [P] = ToolpathXStart(P);
        p_end=P(end,:);
        P = densifyPoints(P, 'step', res);
        P=[P;p_end];
        allPts = [allPts; P];
        %pause(.01)

    end


end

end