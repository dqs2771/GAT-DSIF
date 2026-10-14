function N=Point_Normals_Rev2(XYZ1)

Xmean=mean(XYZ1(:,1));
Ymean=mean(XYZ1(:,2));
Zmean=mean(XYZ1(:,3));

XYZ1Center=[Xmean,Ymean,Zmean+100];

%Find Normals
%nn=15; % leads to sharp normal values
nn = 100;
pcxyz=pointCloud(XYZ1);
N=pcnormals(pcxyz,nn);
i=0;
while i<length(XYZ1)
    i=i+1;

        [I,~] = line_plane_intersection(N(i,:),XYZ1(i,:), [0,0,1], XYZ1Center);

        if length(I)~=3
            nn=nn+10;
            NN=pcnormals(pcxyz,nn);
            N(i,:)=NN(i,:);
            i=i-1;
            continue

        else

        end
        
        R=XYZ1(i,:)-I;
        R2=R+N(i,:);

        mag=sqrt(sum(R.^2));
        mag2=sqrt(sum(R2.^2));

        if mag2>mag
        
            N(i,:)=-N(i,:);
    
        end

end

end