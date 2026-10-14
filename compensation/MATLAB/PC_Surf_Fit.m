function [funcArray,V2_funcArray]=PC_Surf_Fit(XYZ,N)

%Input Point Cloud with XY Plane aligned,forming in Z direction
%OUTPUT Mean Curvature, Gaussian Curvature, MIN Normal Curvature, MAX Normal Curvature
%OUTPUT ARRAY OF GOVERNING EQUATIONS
% Oct. 29th

XYZ1=XYZ;
ll=length(XYZ1);

%% INITIALIZE

funcArray=cell(ll,8);                               %Initialize array of surface functions
Queue=false(ll,1);%initialize Queue for Test Values
FitLoop=true;
Round=ones(ll,1);
%Residual TOlerance
ResTol=.1;
ResMat=ResTol*ones(ll,1);
counter=0;

%Bounds
Xmin=min(XYZ1(:,1));
Xmax=max(XYZ1(:,1));
XRange=Xmax-Xmin;
Ymin=min(XYZ1(:,2));
Ymax=max(XYZ1(:,2));
YRange=Ymax-Ymin;
Zmin=min(XYZ1(:,3));
Zmax=max(XYZ1(:,3));
ZRange=Zmax-Zmin;

Rmax=sqrt(XRange^2+YRange^2+ZRange^2);

Scalef=2;                                           %ScaleF=1 equals approx 1 mm^3 plane radius

NeighBase=round(Scalef*ll/Rmax);                    %Base number of Neighbors for Curve Fitting
%NeighRange=round(.25*NeighBase);                           %Maximum number of Neighbors to be added

%{
[~,Dmin]=min(Denso);
[~,Dmax]=max(Denso);

kdtree=KDTreeSearcher(XYZ1);
[~,kdmaxpts]=knnsearch(kdtree,XYZ1(Dmin,:),'K',NeighBase+NeighRange);
knmaxrange=kdmaxpts(end);
knmaxrange=knmaxrange+5;

kdtree=KDTreeSearcher(XYZ1);
[~,kdminpts]=knnsearch(kdtree,XYZ1(Dmax,:),'K',NeighBase);
knminrange=kdminpts(end);
knminrange=knminrange-5;                                         %Initial Search Radius for neighbors
%DenseDiff=.6;                                      %DESNITY INCREASE THRESHOLD FOR SURFACE FITTING
%}

Steps=1000;
Rstep=linspace(0,Rmax,Steps);

IndiceMat=(1:1:ll)';

%% Find EdgePoints

[DensConv,IndiceMatConv,idx]=find_edge_points(XYZ1);


%% Find Inferred Edge Points
Rsphere=10;                 %Approximate radius of inferred points
Ptsphere=Rsphere*2;                %Density of Inferred points

[EdgePtsInferred]=infer_edge_points(XYZ1,N,IndiceMatConv,Rsphere,Ptsphere,idx);
      
%% Compute surface fit for each point

%hh=waitbar(0,'Processing...');                      %Initialize Progress Bar
i=0;

%% Optimized Speed
loopdaloop=0;
% Assume XYZ1 is an N×3 double

% Build KD-tree and query for neighbors
[Neigidx,~] = knnsearch(XYZ1, XYZ1, 'K', NeighBase+1);

% The first neighbor is always the point itself (distance = 0)
% So remove it:
%Neigidx  = Neigidx(:, 2:end);

progressStep = 10;           % Print every 10%
nextProgress = progressStep; % Next threshold to print


while sum(Queue)<ll

    if mod(i/ll, 1) == 0
            i=0;                            %Reset Loop
            loopdaloop=loopdaloop+1;

            if loopdaloop<2 
                [Neigidx,~] = knnsearch(XYZ1, XYZ1, 'K', round(NeighBase/loopdaloop)+1);
            end
    end

            i=i+1;

            if ~any(IndiceMatConv==i) && loopdaloop<2
                   continue

                elseif loopdaloop<2 && any(Queue(Neigidx(i,:)))
                
                    continue

                elseif Queue(i)
                
                    continue
            end  

        r=0;
        P=0;                         %will never be less than minpts
        minpts=NeighBase;       %Minimum Amount of Points for Fit: Base + a % of Range
        minpts=round(minpts*Round(i));                         %Add Shrinkage due to Residuals fit
        currad=round(minpts/3);                         %Points to Include in Curvature Calculation
        Rcor=XYZ1(i,:)-XYZ1;                        %Radius of All Points
        Rval=sqrt(sum(Rcor.^2,2));                  %Distance R between selected point and all points
    
        %Find Radius
        while P<minpts
            r=r+1;

            indices=Rval<Rstep(r);                       %index of Points within SRadius
            indices=IndiceMat(indices);
    
            UTD_INDEX=indices;                   %UP_TO_DATE Index
    
            P=length(XYZ(UTD_INDEX,:));                 %Number of points within radius
    
            if Rstep(r)==Rmax
                fprintf('There was a probelm');                    %The Search Radius did not converge Not enough points found
                return
            end

        end

        counter=counter+1;
        Neighborhood=XYZ1(UTD_INDEX,:)-XYZ(i,:);               %Neighborhood of Points that meet criteria
        Uncentered_Neighborhood=XYZ1(UTD_INDEX,:);              %Uncentered Neighborhood

%% Find Out if point is edge point

%Rcor=XYZ1(i,:)-DensConv;
%Rval=sqrt(sum(Rcor.^2,2));
%[minv,indx]=min(Rval);
%Threshold for edgepoint
%t=10;
edgeRel=ismember(IndiceMatConv,UTD_INDEX);

if any(edgeRel)

    Rcor=XYZ1(i,:)-DensConv;
    Rval=sqrt(sum(Rcor.^2,2));
    [~,indx]=min(Rval);
    bonuspts=EdgePtsInferred{indx};

    Rcor=XYZ1(i,:)-bonuspts;
    Rval=sqrt(sum(Rcor.^2,2));
    indx=Rval<Rstep(r);
    bonuspts=bonuspts(indx,:);
    bonuspts=bonuspts-XYZ(i,:);

else
    bonuspts=[];

end

                %%  Find Radius of Points for Curvature Calculation (currad)
                    
                            while P>currad && r>1
                
                                r=r-1;
                                Rcor=Uncentered_Neighborhood-XYZ1(i,:);
                                Rval=sqrt(sum(Rcor.^2,2));
                                indices=Rval<Rstep(r);                       %index of Points within SRadius
                                Rnew=Uncentered_Neighborhood(indices,:);
                                P=length(Rnew); 
                        
                                if r==0
                                    disp('There was a probelm with radius shrink');
                                    return
                                end
                                
                            end

%% Polynomial Fitting

        FITOPTIONS=fittype('poly44');                                    %CURVE FITTING MODEL
        outliers=false(length(Neighborhood(:,1)),1);

                while FitLoop
                        % Fit Polynomial to  XYZ points
                        Fitpts=[Neighborhood(~outliers,:);bonuspts];

                        % Alternate fit for flat points
                        if all(N(UTD_INDEX,3)>.99)
                            
                        % --- Perform the lower-order fit (e.g., poly22) ---
                        sf = fit([Fitpts(:,1), Fitpts(:,2)], Fitpts(:,3), 'poly22');
                        
                        % --- Extract its coefficients and names ---
                        coeffs_low = coeffvalues(sf);
                        names_low = coeffnames(sf);
                        
                        % --- Build a full zero vector for poly44 terms ---
                        sf_full = fittype('poly44');
                        allNames = coeffnames(sf_full);
                        coeffs_full = zeros(1, numel(allNames));
                        
                        % --- Fill matching coefficients from the lower-order fit ---
                        for j = 1:numel(allNames)
                            idx = find(strcmp(allNames{j}, names_low));
                            if ~isempty(idx)
                                coeffs_full(j) = coeffs_low(idx);
                            end
                        end
                        
                        % --- Build formula string with all terms present ---
                        fchar = formula(sf_full);
                        for j = 1:length(allNames)
                            fchar = strrep(fchar, allNames{j}, sprintf('%.5g', coeffs_full(j)));
                        end
                        
                        % --- Store consistent output ---
                        coeffs = coeffs_full;
                   
                        else

                        sf = fit([Fitpts(:,1), Fitpts(:,2)], Fitpts(:,3),FITOPTIONS);  
                    
                        coeffs = coeffvalues(sf);                               %Coefficients of Equation
                        fchar = formula(sf);
                        coeffNames = coeffnames(sf);
                        for j = 1:length(coeffNames)
                            fchar = strrep(fchar, coeffNames{j}, sprintf('%.5g', coeffs(j)));
                        end
                        end
                                       
                        %% Fit Analysis
                    
                        fmat=@(x,y) coeffs(1) + coeffs(2).*x + coeffs(3).*y + coeffs(4).*(x.^2) + coeffs(5).*x.*y + coeffs(6).*(y.^2) + ...
                            coeffs(7).*(x.^3) + coeffs(8).*(x.^2).*y + coeffs(9).*x.*(y.^2) + coeffs(10).*(y.^3) + ...
                            coeffs(11).*(x.^4) + coeffs(12).*(x.^3).*y + coeffs(13).*(x.^2).*(y.^2) + coeffs(14).*x.*(y.^3) + coeffs(15).*(y.^4);

                        ZApprox=fmat(Neighborhood(indices,1),Neighborhood(indices,2));
                        SS_res = sum((Neighborhood(indices,3) - ZApprox).^2); % Residual sum of squares
                        SS_tot = sum((Neighborhood(indices,3) - mean(Neighborhood(indices,3))).^2); % Total sum of squares
                        R2 = 1 - (SS_res / SS_tot);
                    
                        RMSE=sqrt(sum((Neighborhood(indices,3) - ZApprox).^2) / length(Neighborhood(indices,3)));
                        Residuals=Neighborhood(indices,3)-ZApprox;
                    
                        FitMetric=abs(Residuals)+RMSE;
                
                %% Check for outliers
                                
                        ZApprox=fmat(Neighborhood(:,1),Neighborhood(:,2));
                        ResidualsTOTAL=Neighborhood(:,3)-ZApprox;
                        % lower threshold leads to sharper curvatures!
                        %threshold = 0.5;   % e.g., 5 microns
                        threshold = 1.25;
                        outliers = abs(ResidualsTOTAL) > threshold;

                            if any(outliers)

                                    ZApprox = fmat(Neighborhood(outliers,1), Neighborhood(outliers,2));
                                    Neighborhood(outliers,3) = ZApprox;

                            else
                                    FitLoop=false;
                            end
                
                end
FitLoop=true;
UTD_INDEX=UTD_INDEX(indices);                      %Index the neighboring parts

    %% Save Fit Data

            funcArray{counter,1}=fchar;
            funcArray{counter,2}=R2;
            funcArray{counter,3}=RMSE;
            funcArray{counter,4}=Residuals;
            funcArray{counter,5}=coeffs;        
            funcArray{counter,6}=UTD_INDEX;
            funcArray{counter,7}=XYZ1(i,:);
            funcArray{counter,8}=i;
            funcArray{counter,9}=ones(length(UTD_INDEX),1)*counter;
            funcArray{counter,10}=FitMetric;

            %Mark Fit points
            ResidualTolerance=ResMat(i);
            Shrinkage=.85;
            Growth=1.1;

            resindx=abs(Residuals)>ResidualTolerance;       %Find points with residuals larger than tolerance
            RMSEidx=RMSE>.1;
            resindx=resindx*RMSEidx;

            %%

            if minpts > NeighBase/5                            %Min number of points required for surf fit

                Queue(UTD_INDEX(~resindx))=true;        %Mark points that have been fit well
                Round(i)=Round(i).*Shrinkage;           %Shink surface radius for unsuccessfully fit points
                ResMat(i)=ResMat(i).*Growth;

            else
                fprintf('Error sphere got too small')
                break
            end

        %% unmark points that are poorly fit

            if any(Round<.01)
                fprintf('There is an issue with min residual convergence')
                continue
            end

        %% pdate Waitbar and plot

            %waitbar(sum(Queue)/ll, hh, sprintf('Progress of Surface Fit: %.2f%%', (sum(Queue)/ll)*100));
            

            percentDone = 100*sum(Queue)/ll;
            if percentDone >= nextProgress
                fprintf('Surface Fit Progress: %.0f%% complete\n', round(nextProgress));
                nextProgress = nextProgress + progressStep;
            end
%{      
figure(1)
        plot(sf, [Fitpts(:,1),Fitpts(:,2)], Fitpts(:,3));
        title('Polynomial Surface Fit (44)',"");
        xlabel('X');
        ylabel('Y');
        zlabel('Z');
        view(-45,35)
        axis equal
%}

end

%close(hh);

funcArray=funcArray(1:counter,:);

%% Preprocess Final Surf Array


AllFunc=[cell2mat(funcArray(:,6)),cell2mat(funcArray(:,4)),cell2mat(funcArray(:,9)),cell2mat(funcArray(:,10))];         %True Index, Function index in FuncArray, Residuals
[~,Indices]=sort(AllFunc(:,1));
AllFunc=AllFunc(Indices,:);
    
 %%

[uniqueIndx, ~, grpix] = unique(AllFunc(:,1));  % Unique designators and group indices
[minValues, ~] = splitapply(@(x) min(abs(x)), AllFunc(:,4), grpix); % Min values per group

% Find global indices corresponding to these min values
minIdxGlobal = arrayfun(@(g, v) find(grpix == g & abs(AllFunc(:,4)) == v, 1, 'first'), (1:numel(uniqueIndx))', minValues);

FinalFunc=AllFunc(minIdxGlobal,:);

%Rebuild The Function Array

V2_funcArray=cell(ll,7);
V2_funcArray(:,1)=funcArray(FinalFunc(:,3),1);
V2_funcArray(:,2)=funcArray(FinalFunc(:,3),2);
V2_funcArray(:,3)=funcArray(FinalFunc(:,3),3);
V2_funcArray(:,4)=num2cell(FinalFunc(:,2));
V2_funcArray(:,5)=funcArray(FinalFunc(:,3),7);
V2_funcArray(:,6)=funcArray(FinalFunc(:,3),8);
V2_funcArray(:,7)=funcArray(FinalFunc(:,3),5);


%funcArray=V2_funcArray;

end