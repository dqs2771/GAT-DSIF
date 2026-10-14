function [UVW,H]=Fit_Plane_2PC(UVW,ST)

%FOR FORMED SHEET METAL PART SCAN
%FITS PLANE TO UNFORMED GEOMETRY (FLAT PLATE), MUST BE PRESSENT IN SCAN
%TRANFORMS POINTCLOUD SO PLATE IS FLAT ON THE XY PLANE and ROUGHLY CENTERED
%INPUT: XYZ-A Nx3 POINT CLOUD, ST-Sheet thickness
%OUTPUT: XYZ'-A Nx3 POINT CLOUD OF THE TRANSFORMED POINTS, 
% H-TRANSFORMATION MATRIX (4x4)

nn=20;
UVWcell=cell(nn,3);

for kk=1:nn

stdd=10;
planerror=10;
warpvalue=ST/8;
uvw=UVW;
counterfilt=0;
STR=ST; 

while stdd>.01 || planerror>warpvalue
Cloudd=pointCloud(uvw);
              %SHEET THICKNESS TOLERANCE FOR PLANE FIT
[model,inlierindx,~,planerror]=pcfitplane(Cloudd,STR);           % FIT PLANE
planecoef=model.Parameters;
n=[planecoef(1),planecoef(2),planecoef(3)];
n=n/norm(n);            %PLANE NORMAL



%% PLOT
inliers = select(Cloudd, inlierindx);
inliers2=inliers.Location;
%{
% Extract inlier and outlier point clouds
inliers = select(Cloudd, inlierindx);
outliers = select(Cloudd, setdiff(1:Cloudd.Count, inlierindx));

% Plot
figure;
pcshow(outliers, 'MarkerSize', 50); hold on;             % Original point cloud minus inliers
pcshow(inliers.Location, [1 0 0], 'MarkerSize', 50);     % Plane inliers in red
title('Plane Fit: Inliers (Red) and Remaining Points');
legend('Outliers', 'Plane Inliers');
%}

%% Create Planes for rotation and alignment

xyspace=200;                %Number of POINTS FOR BAse PLANE 2D
xyzspace=ceil(xyspace^(2/3));   %number of points for Grid projected onto best fit plane 3D
minx=min(UVW(:,1));
[miny,Iminy]=min(UVW(:,2));            
[maxx,Imaxx]=max(UVW(:,1));
maxy=max(UVW(:,2));
minz=min(UVW(:,3));
[maxz,Imaxz]=max(UVW(:,3));
xmean=mean(UVW(:,1));
ymean=mean(UVW(:,2));
zmean=mean(UVW(:,3));
meanpoint=[xmean,ymean,zmean];
planepoint=(-planecoef(1) * UVW(Imaxx,1) - planecoef(2) * UVW(Imaxx,2) - planecoef(4)) / planecoef(3);
planepoint=[UVW(Imaxx,1),UVW(Imaxx,2),planepoint];
planepoint2=(-planecoef(1) * UVW(Iminy,1) - planecoef(2) * UVW(Iminy,2) - planecoef(4)) / planecoef(3);
planepoint2=[UVW(Iminy,1),UVW(Iminy,2),planepoint2];
planepoint3=(-planecoef(1) * UVW(Imaxz,1) - planecoef(2) * UVW(Imaxz,2) - planecoef(4)) / planecoef(3);
planepoint3=[UVW(Imaxz,1),UVW(Imaxz,2),planepoint3];
planepoints=[planepoint;planepoint2;planepoint3];
Rplanepoint=meanpoint-planepoints;
Rplanepoint=sqrt(sum(Rplanepoint.^2,2));
[~,I]=min(Rplanepoint);                                   %WHich of 3 option provides plane point closest to mean
planepoint=planepoints(I,:);

%%

[planepoint,~] = line_plane_intersection(n, meanpoint, n, planepoint);

x=linspace(minx,maxx,xyzspace);
y=linspace(miny,maxy,xyzspace);
z=linspace(minz,maxz,xyzspace);
[xx,yy,zz]=meshgrid(x,y,z);
xyzlist=[xx(:),yy(:),zz(:)];

planeSquare=ones(xyspace^2,3);                      %Initialize Square for Best Fit Plane

counter=0;

%Project Points created from grid onto best-fit plane
for i=1:xyspace

    for j=1:xyspace

        counter=counter+1;
        [I,~] = line_plane_intersection(n, xyzlist(counter,:), n, planepoint);
        planeSquare(counter,:)=I;               %pointcloud containing coordinates of best fit plane

    end
end

%% Find rotation for plane 

z_target=[0,0,1];
rotation_axis=cross(n,z_target);
rotation_axis=rotation_axis/norm(rotation_axis);
    rot_angle=acos(dot(n,z_target));

if norm(rotation_axis)<0.000001
    
    FirstRot=eye(3);
    disp('Plane is already aligned with XY plane')

else

    ux=rotation_axis(1);
    uy=rotation_axis(2);
    uz=rotation_axis(3);
    c=cos(rot_angle);
    s=sin(rot_angle);
    C=1-c;
    FirstRot=[ c + ux^2*C   ux*uy*C - uz*s   ux*uz*C + uy*s;
          uy*ux*C + uz*s   c + uy^2*C   uy*uz*C - ux*s;
          uz*ux*C - uy*s   uz*uy*C + ux*s   c + uz^2*C ];

end


BaseSquare=(FirstRot*planeSquare')';
Planepts=UVW(inlierindx,:);
Planepts=(FirstRot*Planepts')';

TranScan=(FirstRot*UVW')';                        %Rotate Point cloud to Align with XY PLANE   

[boundingBox,~] = minBoundingBox(TranScan(:,1:2));

%% Line-Based BB rotation
indi=boundingBox(2:4,:)-boundingBox(1:3,:);
[~,maxbb]=max(sum(indi.^2,2));                          %FIND THE LARGEST EDGE OF BOX, indx
maxbb=maxbb+1;
line1=boundingBox(maxbb-1:maxbb,:);
%ang1=atan((line1(2,2)-line1(1,2))/(line1(2,1)-line1(1,1)));         %angle of largest edge
ang1=-atan2((line1(2,2)-line1(1,2)),(line1(2,1)-line1(1,1)));         %angle of largest edge

SecondRot=[cos(ang1),-sin(ang1),0;sin(ang1),cos(ang1),0;0,0,1];        %Rotation to bounding box

CentXY=[mean(boundingBox(:,1)),mean(boundingBox(:,2))];

FirstTrans=[-CentXY,-mean(BaseSquare(:,3))];                    %Translation based on bounding box center and Z
BaseSquare=BaseSquare+FirstTrans;
BaseSquare=(SecondRot*BaseSquare')';

%Rotate plane pts
Planepts=Planepts+FirstTrans;
Planepts=(SecondRot*Planepts')';


%%  Rotate Plane and Scan so plane XY Planes are Aligned


%Move to Approx Origin and align xy planes

TranScan=TranScan+FirstTrans;                      %Roughly Center Scan on XYZ

TranScan=(SecondRot*TranScan')';                   %Rotate to bounding box alignment angle

zdir=mean(TranScan(:,3));                       %Is the forming in the negative Z?

if zdir>0

    ThirdRot=[1,0,0;0,-1,0;0,0,-1];
    TranScan=ThirdRot*TranScan';                   %FLip if Scan was Aligned with forming up
    
else

    ThirdRot=eye(3);
    TranScan=ThirdRot*TranScan';

end

Planepts=(ThirdRot*Planepts')';                   %FLip if Scan was Aligned with forming up
planezoff=[0,0,-min(Planepts(:,3))]';

TranScan=TranScan';

H=[ThirdRot*SecondRot*FirstRot,(ThirdRot*SecondRot*FirstTrans');0,0,0,1];

stdd=std(BaseSquare(:,3));

if ~(stdd>.01 || planerror>1)

    if counterfilt>0
        STR=STR/1.05;
        if length(inliers2(:,1)) < 0.99*length(uvw(:,1))
            planerror=10;
            STR=STR*1.1025;
            warpvalue=warpvalue*1.05;
        end

        continue
    end

        uvw1=TranScan;
        Nu=Point_Normals_Rev2(uvw1);
        filer=Nu(:,3)>.98;
        filer2=uvw1(:,3)>-5;
        filter=filer.*filer2;
        filter=logical(filter);
        uvw=uvw(filter,:);
        STR=STR/1.1;

        counterfilt=counterfilt+1;

end

end
UVWcell{kk,1}=TranScan;
UVWcell{kk,2}=planerror;
UVWcell{kk,3}=H;
end
[~,indx]=min(cell2mat(UVWcell(:,2)));

UVW=cell2mat(UVWcell(indx,1));
H=cell2mat(UVWcell(indx,3));


end