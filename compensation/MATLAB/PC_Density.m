function [Denso]=PC_Density(XYZ)
%INPUT A XYZ N*3 POINT CLOUD
%OUTPUT A N*1 LIST OF POINT DENSITY OF REGION

pcxyz=pointCloud(XYZ);
XYZ1=pcxyz.Location;
ll=length(XYZ1);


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
Locrange=Rmax/10;

Steps=round(Rmax/50);                %Approximately .25 increase in R every step

RStep=linspace(0,Locrange,Steps);
        hh=waitbar(0,'Processing...');                      %Initialize Progress Bar
        
Denso=ones(ll,1);

for i = 1:pcxyz.Count

        Dval=0;
        P=0;
        r=1;
        Rcor=XYZ1(i,:)-XYZ1;
        Rval=sqrt(sum(Rcor.^2,2));

    while P<Locrange

        r=r+1;
        R=RStep(r);
        indices=Rval<R;
        P=length(XYZ1(indices,1));
        Dval=Dval+(P/((4/3)*pi*R^3));
        
    end
    
    Denso(i)=Dval;
    
    if mod(i/20, 1) == 0
            waitbar(i/ll, hh, sprintf('Progress of Density Calculation: %.2f%%', (i/ll)*100));
    end

end

%% NORMALIZE DENSITY
Dmin=min(Denso);
Denso=Denso-Dmin;
Dmax=max(Denso);
Denso=Denso/Dmax;
close(hh);

end