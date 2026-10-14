function [EdgePtsInferred]=infer_edge_points(XYZ1,N,IndiceMatConv,Rsphere,Ptsphere,idx)



%% Loop through Edge pts and make neightbors

%ll=length(XYZ1);
%Edge Criteria
%Distance in order to be inferred

DensConv=XYZ1(IndiceMatConv,:);

convll=length(DensConv(:,1));

%Create Sphere of pts

[x, y, z] = sphere(Ptsphere);           %Unit Sphere
Sphered=Rsphere*[x(:),y(:),z(:)];

EdgePtsInferred=cell(convll,1);
Spherell=length(Sphered);


%% Loop and find inferred points
for i=1:convll

        edgenum=idx(i);
        Denst=XYZ1(IndiceMatConv(i),:);
        Sphere=Sphered+Denst;
        Normplane=N(IndiceMatConv(i),:);
        FlattenSphere=zeros(Ptsphere,3);
        %Filter points outside of edge
        polyedge=DensConv(edgenum==idx,:);
        polyedge=[polyedge;polyedge(1,:)];

        for j=1:Spherell
        %Projectonto plane
        pt=Sphere(j,:);
        [I,~] = line_plane_intersection([0,0,1], pt, Normplane, Denst);

                FlattenSphere(j,:)=I;

        end
        %Filter out points not within convex hull
        [in,on] = inpolygon(FlattenSphere(:,1), FlattenSphere(:,2), polyedge(:,1), polyedge(:,2));
        inon=in|on;
        if edgenum>1
            ptdir=inon;
        else
            ptdir=~inon;
        end
        FlattenSphere=FlattenSphere(ptdir,:);

        FlattenSphered=FlattenSphere;
        Rval=sum(FlattenSphered,2);
        FlattenSphered(Rval == 0,:) = [];           %Rmove points that are zero.
        EdgePtsInferred{i}=FlattenSphered;
      %{
figure(1)
plot3(polyedge(:,1),polyedge(:,2),polyedge(:,3),'r');
hold on
axis equal
scatter3(FlattenSphered(:,1),FlattenSphered(:,2),FlattenSphered(:,3),'b');
hold on
plot3(XYZ1(:,1),XYZ1(:,2),XYZ1(:,3),'g');  
      %}
end
%EdgePtsInferredMat=cell2mat(EdgePtsInferred);

 %{
figure (2); hold on; axis equal;
scatter3(XYZ1(:,1), XYZ1(:,2),XYZ1(:,3), 'g'); % ALL points
hold on
for i=1:max(idx)
plot3(DensConv(idx==i,1), DensConv(idx==i,2),DensConv(idx==i,3)); % Edge points
hold on
end
hold on
scatter3(EdgePtsInferredMat(:,1), EdgePtsInferredMat(:,2),EdgePtsInferredMat(:,3),'b'); % Edge points
title('Edge Detection in 2D Point Cloud');
legend('Interior Points', 'Edge Points');
%}
end