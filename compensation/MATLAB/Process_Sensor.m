function [XYZ1,N,F1,XYZ2,N2,F2]=Process_Sensor(AA)

%READS DSIF TOOLPATH AND OUTPUTS DATA
%INPUT: File location of toolpath and data
%Output: PATH, Normals, Forces for bottom and top tools

%SENSOR DATA
AMPL=readtable(AA);
AMPLA=table2array(AMPL);
XYZ1=[AMPLA(:,1:3)];
XYZ2=[AMPLA(:,7:9)];
F1=[AMPLA(:,13:15)];
F2=[AMPLA(:,19:21)];


%% filter tool moving points
Diff=XYZ1(2:end,:)-XYZ1(1:end-1,:);
zdiff=abs(Diff(:,3));

indices=find(zdiff>1);
indiff=indices(2:end,:)-indices(1:end-1,:);
indiciff=find(indiff>500);

if length(indiciff)==2
int1=[1:indices(indiciff(1))+1,indices(indiciff(1)+1)-1:indices(indiciff(2))+1,indices(indiciff(2)+1)-1:indices(end)+1];
else
int1=[1:indices(indiciff(1))+1,indices(indiciff(1)+1)-1:indices(end)];
end

XYZ1(int1,:)=[];
F1(int1,:)=[];
XYZ2(int1,:)=[];
F2(int1,:)=[];

%% Calculate point normals
N=Point_Normals_Rev2(XYZ1);

N2=Point_Normals_Rev2(XYZ2);

end

