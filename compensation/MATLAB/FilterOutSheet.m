function [UVW,H]=FilterOutSheet(UVW,ST)

UVW_input = UVW;   % preserve original (untransformed/unrotated) point cloud

ST=ST*.2;
nn=20;
UVWcell=cell(nn,4);

for kk=1:nn

    stdd=10;
    planerror=10;
    warpvalue=ST/8;
    uvw=UVW;
    counterfilt=0;
    STR=ST;

    while stdd>.01 || planerror>warpvalue

        Cloudd = pointCloud(uvw);
        [model,inlierindx,~,planerror]=pcfitplane(Cloudd,STR);

        planecoef=model.Parameters;
        n=[planecoef(1),planecoef(2),planecoef(3)];
        n=n/norm(n);

        inliers = select(Cloudd, inlierindx);
        inliers2 = inliers.Location;

        xyspace=200;
        xyzspace=ceil(xyspace^(2/3));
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
        planepoint=(-planecoef(1)*UVW(Imaxx,1)-planecoef(2)*UVW(Imaxx,2)-planecoef(4))/planecoef(3);
        planepoint=[UVW(Imaxx,1),UVW(Imaxx,2),planepoint];
        planepoint2=(-planecoef(1)*UVW(Iminy,1)-planecoef(2)*UVW(Iminy,2)-planecoef(4))/planecoef(3);
        planepoint2=[UVW(Iminy,1),UVW(Iminy,2),planepoint2];
        planepoint3=(-planecoef(1)*UVW(Imaxz,1)-planecoef(2)*UVW(Imaxz,2)-planecoef(4))/planecoef(3);
        planepoint3=[UVW(Imaxz,1),UVW(Imaxz,2),planepoint3];
        planepoints=[planepoint;planepoint2;planepoint3];
        Rplanepoint=meanpoint-planepoints;
        Rplanepoint=sqrt(sum(Rplanepoint.^2,2));
        [~,I]=min(Rplanepoint);
        planepoint=planepoints(I,:);

        [planepoint,~] = line_plane_intersection(n, meanpoint, n, planepoint);

        x=linspace(minx,maxx,xyzspace);
        y=linspace(miny,maxy,xyzspace);
        z=linspace(minz,maxz,xyzspace);
        [xx,yy,zz]=meshgrid(x,y,z);
        xyzlist=[xx(:),yy(:),zz(:)];
        planeSquare=ones(xyspace^2,3);
        counter=0;
        for i=1:xyspace
            for j=1:xyspace
                counter=counter+1;
                [I,~] = line_plane_intersection(n, xyzlist(counter,:), n, planepoint);
                planeSquare(counter,:)=I;
            end
        end

        z_target=[0,0,1];
        rotation_axis = cross(n, z_target);
        rot_angle = acos(dot(n, z_target));

        if norm(rotation_axis) < 0.000001
            FirstRot = eye(3);
        else
            rotation_axis = rotation_axis / norm(rotation_axis);
            ux=rotation_axis(1); uy=rotation_axis(2); uz=rotation_axis(3);
            c=cos(rot_angle); s=sin(rot_angle); C=1-c;
            FirstRot=[ c+ux^2*C,      ux*uy*C-uz*s,  ux*uz*C+uy*s;
                       uy*ux*C+uz*s,  c+uy^2*C,      uy*uz*C-ux*s;
                       uz*ux*C-uy*s,  uz*uy*C+ux*s,  c+uz^2*C ];
        end

        BaseSquare=(FirstRot*planeSquare')';
        Planepts=UVW(inlierindx,:);
        Planepts=(FirstRot*Planepts')';
        TranScan=(FirstRot*UVW')';

        [boundingBox,~] = minBoundingBox(TranScan(:,1:2)');

        indi=boundingBox(2:4,:)-boundingBox(1:3,:);
        [~,maxbb]=max(sum(indi.^2,2));
        maxbb=maxbb+1;
        line1=boundingBox(maxbb-1:maxbb,:);
        ang1=-atan2((line1(2,2)-line1(1,2)),(line1(2,1)-line1(1,1)));
        SecondRot=[cos(ang1),-sin(ang1),0;sin(ang1),cos(ang1),0;0,0,1];
        CentXY=[mean(boundingBox(:,1)),mean(boundingBox(:,2))];
        FirstTrans=[-CentXY,-mean(BaseSquare(:,3))];

        BaseSquare=BaseSquare+FirstTrans;
        BaseSquare=(SecondRot*BaseSquare')';
        Planepts=Planepts+FirstTrans;
        Planepts=(SecondRot*Planepts')';
        TranScan=TranScan+FirstTrans;
        TranScan=(SecondRot*TranScan')';

        zdir=mean(TranScan(:,3));
        if zdir>0
            ThirdRot=[1,0,0;0,-1,0;0,0,-1];
            TranScan=ThirdRot*TranScan';
        else
            ThirdRot=eye(3);
            TranScan=ThirdRot*TranScan';
        end

        Planepts=(ThirdRot*Planepts')';
        TranScan=TranScan';
        H=[ThirdRot*SecondRot*FirstRot,(ThirdRot*SecondRot*FirstTrans');0,0,0,1];
        stdd=std(BaseSquare(:,3));

        % Save inlier coordinates every iteration
        last_inliers2 = inliers2;

if ~(stdd>.01 || planerror>1)

    if counterfilt > 0
        STR = STR / 1.05;
        if length(inliers2(:,1)) < 0.99 * length(uvw(:,1))
            planerror = 10;
            STR = STR * 1.1025;
            warpvalue = warpvalue * 1.05;
        end
        continue
    end

    uvw1 = TranScan;
    Nu = Point_Normals_Rev2(uvw1);
    filer  = Nu(:,3) > .98;
    filer2 = uvw1(:,3) > -5;
    filter = logical(filer .* filer2);
    uvw = uvw(filter,:);
    STR = STR / 1.1;
    counterfilt = counterfilt + 1;

end

    end  % end while

    % Transform last inlier coordinates using H and match against TranScan
    tol = 1e-4;
    last_inliers2_h = [last_inliers2, ones(size(last_inliers2,1),1)]';
    inliers2_transformed = (H * last_inliers2_h)';
    inliers2_transformed = inliers2_transformed(:,1:3);
    mask = ismembertol(TranScan, inliers2_transformed, tol, 'ByRows', true);

    UVWcell{kk,1} = TranScan;
    UVWcell{kk,2} = planerror;
    UVWcell{kk,3} = H;
    UVWcell{kk,4} = mask;

end  % end kk loop

[~,indx]=min(cell2mat(UVWcell(:,2)));
mask_best = UVWcell{indx,4};            % true = plane/sheet points (removed)
H = cell2mat(UVWcell(indx,3));          % leveling transform, used only internally to build the mask

% TranScan (and therefore mask_best) is just a rigid transform of the FULL
% original input cloud, so it lines up row-for-row with UVW_input. That lets
% us apply the mask directly to the original, unrotated points -> no
% leveling rotation (or translation) is imposed on the output.
UVW = UVW_input(~mask_best,:);          % kept = filtered-out-sheet result, original orientation



end


% older version before Brett Triangle
% function [UVW,H]=FilterOutSheet(UVW,ST)
% 
% nn=20;
% 
% ST=ST*0.2;
% 
% UVWcell=cell(nn,4);
% 
% for kk=1:nn
% 
%     stdd=10;
%     planerror=10;
%     warpvalue=ST/8;
%     uvw=UVW;
%     counterfilt=0;
%     STR=ST;
% 
%     while stdd>.01 || planerror>warpvalue
% 
%         Cloudd = pointCloud(uvw);
%         [model,inlierindx,~,planerror]=pcfitplane(Cloudd,STR);
% 
%         planecoef=model.Parameters;
%         n=[planecoef(1),planecoef(2),planecoef(3)];
%         n=n/norm(n);
% 
%         inliers = select(Cloudd, inlierindx);
%         inliers2 = inliers.Location;
% 
%         xyspace=200;
%         xyzspace=ceil(xyspace^(2/3));
%         minx=min(UVW(:,1));
%         [miny,Iminy]=min(UVW(:,2));
%         [maxx,Imaxx]=max(UVW(:,1));
%         maxy=max(UVW(:,2));
%         minz=min(UVW(:,3));
%         [maxz,Imaxz]=max(UVW(:,3));
%         xmean=mean(UVW(:,1));
%         ymean=mean(UVW(:,2));
%         zmean=mean(UVW(:,3));
%         meanpoint=[xmean,ymean,zmean];
%         planepoint=(-planecoef(1)*UVW(Imaxx,1)-planecoef(2)*UVW(Imaxx,2)-planecoef(4))/planecoef(3);
%         planepoint=[UVW(Imaxx,1),UVW(Imaxx,2),planepoint];
%         planepoint2=(-planecoef(1)*UVW(Iminy,1)-planecoef(2)*UVW(Iminy,2)-planecoef(4))/planecoef(3);
%         planepoint2=[UVW(Iminy,1),UVW(Iminy,2),planepoint2];
%         planepoint3=(-planecoef(1)*UVW(Imaxz,1)-planecoef(2)*UVW(Imaxz,2)-planecoef(4))/planecoef(3);
%         planepoint3=[UVW(Imaxz,1),UVW(Imaxz,2),planepoint3];
%         planepoints=[planepoint;planepoint2;planepoint3];
%         Rplanepoint=meanpoint-planepoints;
%         Rplanepoint=sqrt(sum(Rplanepoint.^2,2));
%         [~,I]=min(Rplanepoint);
%         planepoint=planepoints(I,:);
% 
%         [planepoint,~] = line_plane_intersection(n, meanpoint, n, planepoint);
% 
%         x=linspace(minx,maxx,xyzspace);
%         y=linspace(miny,maxy,xyzspace);
%         z=linspace(minz,maxz,xyzspace);
%         [xx,yy,zz]=meshgrid(x,y,z);
%         xyzlist=[xx(:),yy(:),zz(:)];
%         planeSquare=ones(xyspace^2,3);
%         counter=0;
%         for i=1:xyspace
%             for j=1:xyspace
%                 counter=counter+1;
%                 [I,~] = line_plane_intersection(n, xyzlist(counter,:), n, planepoint);
%                 planeSquare(counter,:)=I;
%             end
%         end
% 
%         z_target=[0,0,1];
%         rotation_axis = cross(n, z_target);
%         rot_angle = acos(dot(n, z_target));
% 
%         if norm(rotation_axis) < 0.000001
%             FirstRot = eye(3);
%         else
%             rotation_axis = rotation_axis / norm(rotation_axis);
%             ux=rotation_axis(1); uy=rotation_axis(2); uz=rotation_axis(3);
%             c=cos(rot_angle); s=sin(rot_angle); C=1-c;
%             FirstRot=[ c+ux^2*C,      ux*uy*C-uz*s,  ux*uz*C+uy*s;
%                        uy*ux*C+uz*s,  c+uy^2*C,      uy*uz*C-ux*s;
%                        uz*ux*C-uy*s,  uz*uy*C+ux*s,  c+uz^2*C ];
%         end
% 
%         BaseSquare=(FirstRot*planeSquare')';
%         Planepts=UVW(inlierindx,:);
%         Planepts=(FirstRot*Planepts')';
%         TranScan=(FirstRot*UVW')';
% 
%         [boundingBox,~] = minBoundingBox(TranScan(:,1:2)');
% 
%         indi=boundingBox(2:4,:)-boundingBox(1:3,:);
%         [~,maxbb]=max(sum(indi.^2,2));
%         maxbb=maxbb+1;
%         line1=boundingBox(maxbb-1:maxbb,:);
%         ang1=-atan2((line1(2,2)-line1(1,2)),(line1(2,1)-line1(1,1)));
%         SecondRot=[cos(ang1),-sin(ang1),0;sin(ang1),cos(ang1),0;0,0,1];
%         CentXY=[mean(boundingBox(:,1)),mean(boundingBox(:,2))];
%         FirstTrans=[-CentXY,-mean(BaseSquare(:,3))];
% 
%         BaseSquare=BaseSquare+FirstTrans;
%         BaseSquare=(SecondRot*BaseSquare')';
%         Planepts=Planepts+FirstTrans;
%         Planepts=(SecondRot*Planepts')';
%         TranScan=TranScan+FirstTrans;
%         TranScan=(SecondRot*TranScan')';
% 
%         zdir=mean(TranScan(:,3));
%         if zdir>0
%             ThirdRot=[1,0,0;0,-1,0;0,0,-1];
%             TranScan=ThirdRot*TranScan';
%         else
%             ThirdRot=eye(3);
%             TranScan=ThirdRot*TranScan';
%         end
% 
%         Planepts=(ThirdRot*Planepts')';
%         TranScan=TranScan';
%         H=[ThirdRot*SecondRot*FirstRot,(ThirdRot*SecondRot*FirstTrans');0,0,0,1];
%         stdd=std(BaseSquare(:,3));
% 
%         % Save inlier coordinates every iteration
%         last_inliers2 = inliers2;
% 
% if ~(stdd>.01 || planerror>1)
% 
%     if counterfilt > 0
%         STR = STR / 1.05;
%         if length(inliers2(:,1)) < 0.90 * length(uvw(:,1))
%             planerror = 10;
%             STR = STR * 1.1025;
%             warpvalue = warpvalue * 1.05;
%         end
%         continue
%     end
% 
%     uvw1 = TranScan;
%     Nu = Point_Normals_Rev2(uvw1);
%     filer  = Nu(:,3) > .98;
%     filer2 = uvw1(:,3) > -5;
%     filter = logical(filer .* filer2);
%     uvw = uvw(filter,:);
%     STR = STR / 1.1;
%     counterfilt = counterfilt + 1;
% 
% end
% 
%     end  % end while
% 
%     % Transform last inlier coordinates using H and match against TranScan
%     tol = 1e-4;
%     last_inliers2_h = [last_inliers2, ones(size(last_inliers2,1),1)]';
%     inliers2_transformed = (H * last_inliers2_h)';
%     inliers2_transformed = inliers2_transformed(:,1:3);
%     mask = ismembertol(TranScan, inliers2_transformed, tol, 'ByRows', true);
% 
%     UVWcell{kk,1} = TranScan;
%     UVWcell{kk,2} = planerror;
%     UVWcell{kk,3} = H;
%     UVWcell{kk,4} = mask;
% 
% end  % end kk loop
% 
% [~,indx]=min(cell2mat(UVWcell(:,2)));
% UVW = cell2mat(UVWcell(indx,1));
% mask_best = UVWcell{indx,4};
% UVW = UVW(~mask_best,:);
% H = cell2mat(UVWcell(indx,3));
% UVW = UVW - H(1:3,4)';   % undo translation, keep rotation/leveling
% 
% end