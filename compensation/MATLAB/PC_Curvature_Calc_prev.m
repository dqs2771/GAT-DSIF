function curvature=PC_Curvature_Calc(XYZ,V2_funcArray)

%CALCULATE CURVATURE 
%INPUT:XYZ POINCLOUD SURFACE DATA Nx3,  V2_funcArray containing surface
%info
%Output: curvature Nx4, mean curvature, x and y curvature, min/max norm curvature

XYZ1=XYZ;
ll=length(XYZ1);
curvature = zeros(ll, 5);                           % Initialize curvature array

% Initialize text-based progress
progressStep = 10;           % print every 10%
nextProgress = progressStep; % next threshold to print

%% Loop
%hh=waitbar(0,'Processing...');
    for i=1:ll

            %Hand Derivations to save comp time
            
            coeffs=V2_funcArray{i,7};

            f=@(x,y) coeffs(1)+coeffs(2).*x+coeffs(3).*y+coeffs(4).*(x.^2)+coeffs(5).*x.*y+coeffs(6).*(y.^2)+coeffs(7).*(x.^3)....
            +coeffs(8).*(x.^2).*y+coeffs(9).*x.*(y.^2)+coeffs(10).*(y.^3)+coeffs(11).*(x.^4)+coeffs(12).*(x.^3).*y+coeffs(13).*(x.^2)*(y.^2)+coeffs(14).*x.*(y.^3)+coeffs(15).*(y.^4);
            %fraw=formula(f(x,y));
            %fraw = matlabFunction(fraw, 'Vars', [x, y]);

            fx=@(x,y) coeffs(2)+2.*coeffs(4).*x+coeffs(5).*y+3.*coeffs(7).*(x.^2)....
            +2.*coeffs(8).*x.*y+coeffs(9).*(y.^2)+4.*coeffs(11).*(x.^3)+3.*coeffs(12).*y.*(x.^2)+2.*coeffs(13).*x.*(y.^2)+coeffs(14).*(y.^3);
            %fxraw=formula(fx(x,y));
            %%fxraw = matlabFunction(fxraw, 'Vars', [x, y]);

            fy=@(x,y) coeffs(3)+coeffs(5).*x+2.*coeffs(6).*y+....
            +coeffs(8).*(x.^2)+2.*coeffs(9).*x.*y+3.*coeffs(10).*(y.^2)+coeffs(12).*(x.^3)+2.*coeffs(13).*(x.^2).*y+3.*coeffs(14).*x.*(y.^2)+4.*coeffs(15).*(y.^3);
            %fyraw=formula(fy(x,y));
            %fyraw = matlabFunction(fyraw, 'Vars', [x, y]);

            fxy=@(x,y) coeffs(5)+2.*coeffs(8).*x+2.*coeffs(9).*y+3.*coeffs(12).*(x.^2)+4.*coeffs(13).*x.*y+3.*coeffs(14).*(y.^2);
            %fxyraw=formula(fxy(x,y));
            %fxyraw = matlabFunction(fxyraw, 'Vars', [x, y]);

            fxx=@(x,y) 2.*coeffs(4)+6.*coeffs(7).*x+2.*coeffs(8).*y+12.*coeffs(11).*(x.^2)+6.*coeffs(12).*x.*y+2.*coeffs(13).*(y.^2);
            %fxxraw=formula(fxx(x,y));
            %fxxraw = matlabFunction(fxxraw, 'Vars', [x, y]);

            fyy=@(x,y) 2.*coeffs(6)+2.*coeffs(9).*x+6.*coeffs(10).*y+2.*coeffs(13).*(x.^2)+6.*coeffs(14).*x.*y+12.*coeffs(15).*(y.^2);
            %fyyraw=formula(fyy(x,y));
            %fyyraw = matlabFunction(fyyraw, 'Vars', [x, y]);
          
            %Derivatives of f symbolic
            %{
            f=string(V2_funcArray{i,1});
            f="@(x,y)"+f;
            f=str2func(f);
            f=formula(f(x,y));
                
            fx1=diff(f,x,1);
            %fx1 = matlabFunction(fx1, 'Vars', [x, y]); 
            fy1=diff(f,y,1);
            %fy1 = matlabFunction(fy1, 'Vars', [x, y]); 
            fxx1=diff(f,x,2);
            %fxx1 = matlabFunction(fxx1, 'Vars', [x, y]); 
            fyy1=diff(f,y,2);
            %fyy1 = matlabFunction(fyy1, 'Vars', [x, y]);
            fxy1=diff(diff(f,x,1),y,1);
            %fxy1 = matlabFunction(fxy1, 'Vars', [x, y]);

            %}
            
            %fy=fyy;
            
            Center=V2_funcArray{i,5};
            Centered=XYZ1(i,:)-Center;

            fx=fx(Centered(1),Centered(2));
            fy=fy(Centered(1),Centered(2));
            fxx=fxx(Centered(1),Centered(2));
            fyy=fyy(Centered(1),Centered(2));
            fxy=fxy(Centered(1),Centered(2));
    
            %Curvature Variables
    
            E=1+fx^2;
            F=fx*fy;
            G=1+fy^2;
            L=fxx/sqrt(1+(fx^2)+(fy^2));
            M=fxy/sqrt(1+(fx^2)+(fy^2));
            N=fyy/sqrt(1+(fx^2)+(fy^2));
    
            H=(E*N-2*F*M+G*L)/(2*(E*G-F^2));        %Mean Curvatures
            K=(L*N-M^2)/(E*G-F^2);                  %Gaussian Curvatures
            kk=[H+sqrt(H^2-K),H-sqrt(H^2-K)];       %principal Curvatures
            kk=sort(kk,2);
    
            kx=fxx/(1+fx^2);
            ky=fyy/(1+fy^2);
    
            %ASSIGN CURVATURES
            curvature(i,1)=H;               
            curvature(i,2:3)=[kx,ky];                
            curvature(i,4:5)=kk;
            
            %waitbar(i/ll, hh, sprintf('Progress of Curvature Calculation: %.2f%%', (i/ll)*100));
            percentDone = 100 * i / ll;
            if percentDone >= nextProgress
                fprintf('Curvature Calculation Progress: %d%% complete\n', nextProgress);
                nextProgress = nextProgress + progressStep;
            end
    
    end
%close(hh);
end