function [BOUND]=Min_Boundary_Distance(XYZ)


SampleN=length(XYZ(:,1));
BOUND=ones(SampleN,4);

%Boundary Dimensions
Xdim=300;
Xbound=Xdim/2;
Ydim=300;
Ybound=Ydim/2;

%% Find Sample Points

TTV=ones(SampleN,1);

for j=1:SampleN

        XYZN=XYZ(j,:);

        top=Ybound-XYZN(2);
        right=Xbound-XYZ(1);
        bot=-Ybound-XYZN(2);
        left=-Xbound-XYZN(1);
        BOUND(j,:)=[top,right,bot,left];

end

end
