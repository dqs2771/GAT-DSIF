function [XYZ_Pix,xlim,ylim]=pixleize_ContactPoints(XYZ,V2_funcArray,SCANPATH,xlim,ylim)

%CALCULATE pixles from Contact points 
%INPUT:XYZ POINCLOUD SURFACE DATA Nx3,  V2_funcArray containing surface,
%SCANPATH (1 or 2 for scan or path)
%info
%Output: curvature Nx4, mean curvature, x and y curvature, min/max norm curvature
%Output new XYZ

%Remove Points outside of lim

    if nargin < 5 || isempty(xlim)
        minx=min(XYZ(:,1));
        miny=min(XYZ(:,2));

        maxx=max(XYZ(:,1));
        maxy=max(XYZ(:,2));


%% Create Sample region
        Boundary=10;

        xlim=[minx-Boundary,maxx+Boundary];
        ylim=[miny-Boundary,maxy+Boundary];
    end

idxx=XYZ(:,1)>xlim(1);
idxx=idxx.*(XYZ(:,1)<xlim(2));
idxx=idxx.*(XYZ(:,2)>ylim(1));
idxx=idxx.*(XYZ(:,2)<ylim(2));
XYZ=XYZ(logical(idxx),:);
V2_funcArray=V2_funcArray(logical(idxx),:);

d = 10;              % Desired point density (points per unit area)

% Calculate spacing to achieve desired density
spacing = sqrt(1 / d);

% Initialize text-based progress
progressStep = 10;           % print every 10%
nextProgress = progressStep; % next threshold to print

% Generate grid
% Generate grid
x = xlim(1):spacing:xlim(2);
y = ylim(1):spacing:ylim(2);
y = flip(y);                 % top row = largest y
[X, Y] = meshgrid(x, y);

% Flatten in "reading order": top-left → right, then next row
points = [ reshape(X.', [], 1), reshape(Y.', [], 1) ];

%% Filter out center and sheet points
[DensConv,~,idx]=find_edge_points(XYZ);
 
PointCluster=[];
pointscopy=[];

if SCANPATH > 1
    for i=1:max(idx)
        polyedge=DensConv(idx==i,:);
        [in,on] = inpolygon(points(:,1), points(:,2), polyedge(:,1), polyedge(:,2));
        inon=in|on;
        if i>1
            ptdir=inon;
        else
            ptdir=~inon;
        end
        z=mean(polyedge(:,3));
        PointCluster=[PointCluster;points(ptdir,:),z*ones(length(points(ptdir,:)),1)];
        pointscopy=[pointscopy,~ptdir];
    end
end

% For Scan (SCANPATH==1), pointscopy stays empty so all grid points pass through
if ~isempty(pointscopy)
    pointscopy=logical(prod(pointscopy, 2));
    points=points(pointscopy,:);
end


[idx, ~] = knnsearch(XYZ(:,1:2),points);

ll=length(points(:,1));

XYZNew=zeros(ll, 3);                           % Initialize curvature array
    %hh=waitbar(0,'Processing...');

    for i=1:ll

            %Hand Derivations to save comp time
            
            coeffs=V2_funcArray{idx(i),7};

            f=@(x,y) coeffs(1)+coeffs(2).*x+coeffs(3).*y+coeffs(4).*(x.^2)+coeffs(5).*x.*y+coeffs(6).*(y.^2)+coeffs(7).*(x.^3)....
            +coeffs(8).*(x.^2).*y+coeffs(9).*x.*(y.^2)+coeffs(10).*(y.^3)+coeffs(11).*(x.^4)+coeffs(12).*(x.^3).*y+coeffs(13).*(x.^2).*(y.^2)+coeffs(14).*x.*(y.^3)+coeffs(15).*(y.^4);

            Center=V2_funcArray{idx(i),5};
            Centered=[points(i,:),0]-Center;

            z=f(Centered(1),Centered(2));
            XYZNew(i,:)=[points(i,:),z+Center(:,3)];
            %waitbar(i/ll, hh, sprintf('Progress of Pixelization: %.2f%%', (i/ll)*100));

            percentDone = 100 * i / ll;
            if percentDone >= nextProgress
                fprintf('Pixelization Progress: %d%% complete\n', nextProgress);
                nextProgress = nextProgress + progressStep;
            end


    end

    %close(hh)
    %% Surface fit Again
    XYZNew=[XYZNew;PointCluster];
    XYZ_Pix=XYZNew;

    [~, sortIdx] = ismember([X(:), Y(:)], XYZ_Pix(:,1:2), 'rows');
    XYZ_Pix= XYZ_Pix(sortIdx, :);

end
