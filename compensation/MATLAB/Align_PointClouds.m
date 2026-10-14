function [UVW,H]=Align_PointClouds(XYZ,UVW,ST,MultSymmetry,Method)

%ALIGNS PATH TO SCAN BASED ON BOUNDING BOX AND PLANE FIT
%Input: XYZ-CONTACT POINTS OF TARGET GEOM Nx3 matrix
%UVW-SCAN OF FINAL GEOM Nx3 matrix, ST-Sheet thickness


%% Get Sheet Plane

        % [UVW,H1]=Fit_Plane_2PC(UVW,ST); %remove this
        
        Xrange=[min(XYZ(:,1)),max(XYZ(:,1))];
        Xcenter=(Xrange(2)+Xrange(1))/2;
        Yrange=[min(XYZ(:,2)),max(XYZ(:,2))];
        Ycenter=(Yrange(2)+Yrange(1))/2;


%% PLOT

%{
figure(1)

scatter3(UVW(:,1),UVW(:,2),UVW(:,3),"MarkerEdgeColor",[0 0.4470 0.7410])
hold on
scatter3(XYZ(:,1),XYZ(:,2),XYZ(:,3),"MarkerEdgeColor",[0.8500 0.3250 0.0980])
axis equal
title({"Unmodified Path and Scan";""})
xlabel('X')
ylabel('Y')
zlabel('Z')
legend('Scan','Path', "Location","southwest")
hold off
%}

%% Isolate z height for alignment

        bottom=min(UVW(:,3));
        top=max(UVW(:,3));
        bottom2=min(XYZ(:,3));
        top2=max(XYZ(:,3));

%% Loop through bounding box and XY alignment

        minper=50;
        maxper=90;
        step=5;
        steps=200;
        topstp=linspace(minper,maxper-step,steps)';
        botstp=topstp+step;
        
        Hmat=ones(steps,5);

for i=1:steps



%% TAKE CHUNK OF Z

        ubj=topstp(i);     %Bottom percent of z
        ubg=botstp(i);     %Top % of Z
        nop=(top-bottom)*(100-ubj)/100; 
        upperbound=bottom+nop;%value at upper bound
        nog=(top-bottom)*(100-ubg)/100;
        lowerbound=bottom+nog;%Value at 0% of Z range
        
        
        nop2=(top2-bottom2)*(100-ubj)/100;
        upperbound2=bottom2+nop2;
        nog2=(top2-bottom2)*(100-ubg)/100;
        lowerbound2=bottom2+nog2;
        
        %Scan
        mask=(UVW(:,3)>lowerbound) & (UVW(:,3)<upperbound);     %Because Z is negative
        IsoScanChunk=UVW(mask,:);
        
        %Path
        mask2=(XYZ(:,3)>lowerbound2) & (XYZ(:,3)<upperbound2);
        IsoPathChunk=XYZ(mask2,:);

%% Align Centroids XY

            XY=IsoPathChunk(:,1:2);       %In Plane Points
            UV=IsoScanChunk(:,1:2);
            
            [boundingBox, centroid1] = minBoundingBox(XY);                         %COORDINATES OF 4 CORNERS OF BOUNDING BOX
                              
            [boundingBox2, centroid2] = minBoundingBox(UV);

            %% Plot
            %{
            figure(2)
            
            scatter(XY(:,1),XY(:,2),'filled','o')
            hold on
            scatter(UV(:,1),UV(:,2),'filled','r')
            axis equal
            xlabel('X')
            ylabel('Y')
            title({"Cross-section at 90% Z Range (Before)";""},'FontSize',16)
            grid on
            plot([boundingBox(:,1);boundingBox(1,1)],[boundingBox(:,2);boundingBox(1,2)],'b')
            hold on
            plot([boundingBox2(:,1);boundingBox2(1,1)],[boundingBox2(:,2);boundingBox2(1,2)],'y')
            hold off
        %}
%% Line-Based BB rotation

        CentXY=centroid1;
        CentUV=centroid2;
        
        %Center the Data about the bounding box center
        Centrans=CentXY-CentUV;     %Diff between BB Centers
        hometrans=-CentXY;   %move bounding box centers to zero
        UV=UV+Centrans;     %Center UV onto XY
        UV=UV+hometrans;    %Center to Home
        XY=XY+hometrans;
        

    if Method==0

        edgeAngles=linspace(-pi,pi,720);
   
        rmse=1000;

        R11=cos(edgeAngles);
        R12=-sin(edgeAngles);
        R21=sin(edgeAngles);
        R22=cos(edgeAngles);

        Rmat=reshape([R11;R12;R21;R22],2,2,[]);

        UVcan=pagemtimes(Rmat,UV');
        UVcan=permute(UVcan,[2,1,3]);
        
            for ppp = 1:length(edgeAngles)
        
                % Get rmse
                rmse1 = get2Drmse(UVcan(:,:,ppp),XY);
        
                if rmse1 < rmse
                    rmse = rmse1;
                    R=Rmat(:,:,ppp);
                    Rdeg=edgeAngles(ppp);
        
                end
            end

        Rdeg=mod(Rdeg + pi, 2*pi) - pi;

    end

    if Method==1
        
        indi=boundingBox(2:4,:)-boundingBox(1:3,:);
        [~,maxbb]=max(sum(indi.^2,2));                          %FIND THE LARGEST EDGE OF BOX, indx
        indi2=boundingBox2(2:4,:)-boundingBox2(1:3,:);
        [~,maxbb2]=max(sum(indi2.^2,2));

        maxbb2=maxbb2+1;
        maxbb=maxbb+1;
        
        line1=boundingBox(maxbb-1:maxbb,:);
        line2=boundingBox2(maxbb2-1:maxbb2,:);
        
        ang1=atan2((line1(2,2)-line1(1,2)),(line1(2,1)-line1(1,1)));         %angle of largest edge
        ang2=atan2((line2(2,2)-line2(1,2)),(line2(2,1)-line2(1,1)));
        angdiff=-ang2;
        angdiff = mod(angdiff + pi, 2*pi) - pi;                   %wrap angle to pi-pi range
        
        ANGDIFF=[angdiff,angdiff+pi,angdiff+pi/2,angdiff+(3*pi)/2];


        R1=[cos(ANGDIFF(1)),-sin(ANGDIFF(1));sin(ANGDIFF(1)),cos(ANGDIFF(1))];        %Transformation of 
        R2=[cos(ANGDIFF(2)),-sin(ANGDIFF(2));sin(ANGDIFF(2)),cos(ANGDIFF(2))];
        R3=[cos(ANGDIFF(3)),-sin(ANGDIFF(3));sin(ANGDIFF(3)),cos(ANGDIFF(3))];        %Transformation of 
        R4=[cos(ANGDIFF(4)),-sin(ANGDIFF(4));sin(ANGDIFF(4)),cos(ANGDIFF(4))];

                %Rotate Scan to Align With Path
        UVcan1=R1*UV';          %First Alignment Candidate
        UVcan1=UVcan1';
        UVcan2=R2*UV';
        UVcan2=UVcan2';     %Second Candidate
        UVcan3=R3*UV';          %First Alignment Candidate
        UVcan3=UVcan3';
        UVcan4=R4*UV';
        UVcan4=UVcan4';     %Second Candidate 

                % Step 3: Compute RMSE
        rmse1 = get2Drmse(UVcan1,XY);
        rmse2 = get2Drmse(UVcan2,XY);
        rmse3 = get2Drmse(UVcan3,XY);
        rmse4 = get2Drmse(UVcan4,XY);

        RMSE=[rmse1,rmse2,rmse3,rmse4];
        Rcel={R1,R2,R3,R4};

        [~,minrmse]=min(RMSE);
        Rdeg=ANGDIFF(minrmse);
            if minrmse==3
                Rdeg=Rdeg+pi/2;
            end
            if minrmse==4
                Rdeg=Rdeg+(3*pi)/2;
            end


        Rdeg=mod(Rdeg + pi, 2*pi) - pi;

        R=Rcel{minrmse};

    end

    if Method==2
        
        [R, Rdeg] = alignOffsetPointcloud(XY, UV);

    end

%% rotate bounding box for graph
        boundingBox2=boundingBox2+Centrans;     %Center UV onto XY
        boundingBox2=boundingBox2+hometrans;    %Center to Home
        boundingBox2=R*boundingBox2';          %First Alignment Candidate
        boundingBox2=boundingBox2';
        UV=R*UV';          %First Alignment Candidate
        UV=UV';        

        %% Plot
%{
        figure(3)
        
        scatter(XY(:,1),XY(:,2),'filled','o')
        hold on
        scatter(UV(:,1),UV(:,2),'filled','r')
        
        xlabel('X')
        ylabel('Y')
        title({"Cross-section at 90% Z Range (After)";""},'FontSize',16)
        axis equal
        grid on
        plot([boundingBox(:,1);boundingBox(1,1)],[boundingBox(:,2);boundingBox(1,2)],'b')
        hold on
        plot([boundingBox2(:,1);boundingBox2(1,1)],[boundingBox2(:,2);boundingBox2(1,2)],'y')
        hold off
%}
        %% TRansform Scan to final configuration
        
        Hmat(i,1)=Rdeg;
        Hmat(i,2:3)=Centrans;
        Hmat(i,4:5)=hometrans;

end
%% Check multiple symmetry and filter out 
       
symtol=.087;

       if MultSymmetry
                        
            [~, angle_rad] = DrawXAxis(UVW);
                symdiff=0;

            while sum(symdiff)<20

                angdiff = abs(mod(Hmat(:,1) - angle_rad+pi, 2*pi) - pi);
                symdiff = angdiff < symtol;

                symtol=symtol+.01;
                Hmean=Hmat(symdiff,1);
                % Average angles
                xr = cos(Hmean(:,1));
                yr = sin(Hmean(:,1));
                
                % Average the vectors
                x_avg = mean(xr);
                y_avg = mean(yr);
                
                % Compute the average angle
                angle_avg = atan2(y_avg, x_avg);
                
                % Ensure angle is in [0, 2*pi)
                if angle_avg < 0
                    angle_avg = angle_avg + 2*pi;
                end

                if sum(symdiff)<20
                    symtol=symtol+.01;
                    continue
                end

                Hnumb=sum(symdiff);
                fprintf('Number of Similar Angles: %d\n',Hnumb)
                fprintf('Mean of Similar Angles: %f\n', angle_avg)

                 

            end

            Hmat=Hmat(symdiff,:);

       end


        % Average angles
        xr = cos(Hmat(:,1));
        yr = sin(Hmat(:,1));
        
        % Average the vectors
        x_avg = mean(xr);
        y_avg = mean(yr);
        
        % Compute the average angle
        angle_avg = atan2(y_avg, x_avg);
        
        % Ensure angle is in [0, 2*pi)
        if angle_avg < 0
            angle_avg = angle_avg + 2*pi;
        end

        avgTrans=mean(Hmat,1);
        angdiff=angle_avg;
        Centrans=avgTrans(2:3);
        hometrans=avgTrans(4:5);

        %% Clamp rotation to a max of 5 degrees
        maxRotDeg = 0.000000000000001;
        maxRotRad = deg2rad(maxRotDeg);
        angdiff = mod(angdiff + pi, 2*pi) - pi;
        if angdiff > maxRotRad
            angdiff = maxRotRad;
        elseif angdiff < -maxRotRad
            angdiff = -maxRotRad;
        end

        R=[cos(angdiff),-sin(angdiff);sin(angdiff),cos(angdiff)]; 
        R=[R(1,1:2),0;R(2,1:2),0;0,0,1];
        H2=[R,R*[Centrans+hometrans,0]'-[hometrans,0]';0,0,0,1];

%%

        UVW=[UVW,ones(length(UVW(:,1)),1);0,0,0,1];
        UVW=UVW*H2';
        UVW=UVW(1:end-1,1:3);


%%
% Bounds
Xmin=min(XYZ(:,1));
Xmax=max(XYZ(:,1));
XRange=Xmax-Xmin;
Ymin=min(XYZ(:,2));
Ymax=max(XYZ(:,2));
YRange=Ymax-Ymin;
Zmin=min(XYZ(:,3));
Zmax=max(XYZ(:,3));
ZRange=Zmax-Zmin;
Rmax=sqrt(XRange^2+YRange^2+ZRange^2);
SliceRange=Rmax/150;
%
mask=(UVW(:,1)>(Xcenter-SliceRange)) & (UVW(:,1)<(Xcenter+SliceRange));
indices=mask==1;
UVSliceplot=UVW.*indices;

mask=(XYZ(:,1)>(Xcenter-SliceRange)) & (XYZ(:,1)<(Xcenter+SliceRange));
indices=mask==1;
XYSliceplot=XYZ.*indices;

mask=(UVW(:,2)>(Ycenter-SliceRange)) & (UVW(:,2)<(Ycenter+SliceRange));
indices=mask==1;
WUSliceplot=UVW.*indices;

mask=(XYZ(:,2)>(Ycenter-SliceRange)) & (XYZ(:,2)<(Ycenter+SliceRange));
indices=mask==1;
ZXSliceplot=XYZ.*indices;

WUSliceplot=WUSliceplot(sum(WUSliceplot,2)~=0,:);
ZXSliceplot=ZXSliceplot(sum(ZXSliceplot,2)~=0,:);
XYSliceplot=XYSliceplot(sum(XYSliceplot,2)~=0,:);
UVSliceplot=UVSliceplot(sum(UVSliceplot,2)~=0,:);

% figure(1)
% 
% scatter3(XYSliceplot(:,1),XYSliceplot(:,2),XYSliceplot(:,3),'filled','r')
% axis equal
% title({"ZY Cross-Sectional View";""},'FontSize',20)
% hold on
% scatter3(UVSliceplot(:,1),UVSliceplot(:,2),UVSliceplot(:,3),'filled', 'b')
% grid on
% view(90,0)
% set(gca, 'FontSize', 16);  % Affects numbers on all axes
% xlabel('X', 'FontSize', 16);
% ylabel('Y', 'FontSize', 16);
% zlabel('Z', 'FontSize', 16);
% legend('Target','Formed')
% hold off
% 
% figure(2)
% 
% scatter3(XYZ(:,1),XYZ(:,2),XYZ(:,3),'filled','r')
% axis equal
% title({"XYZ and UVW";""})
% hold on
% scatter3(UVW(:,1),UVW(:,2),UVW(:,3),'filled', 'b')
% grid on
% view(90,0)
% 
% xlabel('X');
% ylabel('Y');
% zlabel('Z');
% hold off
% 
% figure(3)
% 
% scatter3(ZXSliceplot(:,1),ZXSliceplot(:,2),ZXSliceplot(:,3),'filled','r')
% title({"ZX Cross-Sectional View";""})
% hold on
% scatter3(WUSliceplot(:,1),WUSliceplot(:,2),WUSliceplot(:,3),'filled', 'b')
% grid on
% axis equal
% view(0,0)
% 
% xlabel('X');
% ylabel('Y');
% zlabel('Z');
% legend('Target','Formed')
% hold off

%% Combine Transformation Matrices
H=H2;%*H1;

end
