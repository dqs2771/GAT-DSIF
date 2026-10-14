function [DeltaZ]=DeltaZ_Calc(XYZ1,UVW,V2_funcArray)


    ll=length(XYZ1);
    DeltaZ=ones(ll,1);


hh=waitbar(0,'Processing...');

    for i=1:ll

            %Hand Derivations to save comp time
            
            Rcor=XYZ1(i,1:2)-UVW(:,1:2);
            Rval=sqrt(sum(Rcor.^2,2));
            [~,indx]=min(Rval);


            coeffs=V2_funcArray{indx,7};

            f=@(x,y) coeffs(1)+coeffs(2).*x+coeffs(3).*y+coeffs(4).*(x.^2)+coeffs(5).*x.*y+coeffs(6).*(y.^2)+coeffs(7).*(x.^3)....
            +coeffs(8).*(x.^2).*y+coeffs(9).*x.*(y.^2)+coeffs(10).*(y.^3)+coeffs(11).*(x.^4)+coeffs(12).*(x.^3).*y+coeffs(13).*(x.^2)*(y.^2)+coeffs(14).*x.*(y.^3)+coeffs(15).*(y.^4);
            
            Center=V2_funcArray{indx,5};
            Centered=XYZ1(i,:)-Center;

            Zapprox=f(Centered(1),Centered(2));
            Zapprox=Zapprox+Center(3);
            DeltaZ(i)=Zapprox-XYZ1(i,3);

            
            waitbar(i/ll, hh, sprintf('Progress of DeltaZ Calculation: %.2f%%', (i/ll)*100));

    end

close(hh);

%Delta Z normalization
%deltoff=min(DeltaZ);
%DeltaZ=DeltaZ-deltoff;

end