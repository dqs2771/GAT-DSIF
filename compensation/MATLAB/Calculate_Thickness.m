function thickness=Calculate_Thickness(XYZ1,XYZ2)

ll=length(XYZ1(:,1));
thickness=zeros(ll,1);
hh=waitbar(0,'Processing...');

for i=1:ll

        Rcor=XYZ1(i,:)-XYZ2;                        %Radius of All Points
        Rval=sqrt(sum(Rcor.^2,2));                  %Distance R between selected point and all points
        [Rmin,I]=min(Rval);

        %[I,Rc]=line_plane_intersection(N(i,:),XYZ1(i,:),N2(I,:),XYZ2(I,:));

        %thickness(i)=sqrt(sum((XYZ1(i,:)-I).^2));
        thickness(i)=Rmin;

        %if Rc==0
            %disp('ERROR NO INTERSECTION FOUND')
            %break
        %end
        waitbar(i/ll, hh, sprintf('Progress of Thickness Calculation: %.2f%%', (i/ll)*100));

end
close(hh);
end