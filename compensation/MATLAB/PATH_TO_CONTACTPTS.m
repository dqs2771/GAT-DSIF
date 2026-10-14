function [XYZ1,XYZ2]=PATH_TO_CONTACTPTS(XYZ1,XYZ2,N1,N2,toolr)

%CONVERTS PATH TO CONTACT POINTS FROM TOOL TIP 

%Convert to Contact Points
SS=-1*N1*toolr;
XYZ1(:,3)=XYZ1(:,3)+toolr;
XYZ1=XYZ1+SS;

%Convert to Contact Points
SS=N2*toolr;
XYZ2(:,3)=XYZ2(:,3)-toolr;
XYZ2=XYZ2+SS;

end