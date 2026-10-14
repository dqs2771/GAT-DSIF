function curvature = PC_Curvature_Calc(XYZ, V2_funcArray)

Centers = vertcat(V2_funcArray{:,5});
Coeffs  = vertcat(V2_funcArray{:,7});

Centered = XYZ - Centers;
x = Centered(:,1);
y = Centered(:,2);

% Derivatives directly vectorized
fx  = Coeffs(:,2) + 2.*Coeffs(:,4).*x + Coeffs(:,5).*y + 3.*Coeffs(:,7).*(x.^2) + ...
      2.*Coeffs(:,8).*x.*y + Coeffs(:,9).*(y.^2) + 4.*Coeffs(:,11).*(x.^3) + ...
      3.*Coeffs(:,12).*y.*(x.^2) + 2.*Coeffs(:,13).*x.*(y.^2) + Coeffs(:,14).*(y.^3);

fy  = Coeffs(:,3) + Coeffs(:,5).*x + 2.*Coeffs(:,6).*y + Coeffs(:,8).*(x.^2) + ...
      2.*Coeffs(:,9).*x.*y + 3.*Coeffs(:,10).*(y.^2) + Coeffs(:,12).*(x.^3) + ...
      2.*Coeffs(:,13).*(x.^2).*y + 3.*Coeffs(:,14).*x.*(y.^2) + 4.*Coeffs(:,15).*(y.^3);

fxx = 2.*Coeffs(:,4) + 6.*Coeffs(:,7).*x + 2.*Coeffs(:,8).*y + 12.*Coeffs(:,11).*(x.^2) + ...
      6.*Coeffs(:,12).*x.*y + 2.*Coeffs(:,13).*(y.^2);

fyy = 2.*Coeffs(:,6) + 2.*Coeffs(:,9).*x + 6.*Coeffs(:,10).*y + 2.*Coeffs(:,13).*(x.^2) + ...
      6.*Coeffs(:,14).*x.*y + 12.*Coeffs(:,15).*(y.^2);

fxy = Coeffs(:,5) + 2.*Coeffs(:,8).*x + 2.*Coeffs(:,9).*y + 3.*Coeffs(:,12).*(x.^2) + ...
      4.*Coeffs(:,13).*x.*y + 3.*Coeffs(:,14).*(y.^2);

% Fundamental forms
E = 1 + fx.^2;
F = fx .* fy;
G = 1 + fy.^2;
L = fxx ./ sqrt(1 + fx.^2 + fy.^2);
M = fxy ./ sqrt(1 + fx.^2 + fy.^2);
N = fyy ./ sqrt(1 + fx.^2 + fy.^2);

% Curvatures
H = (E.*N - 2.*F.*M + G.*L) ./ (2*(E.*G - F.^2));
K = (L.*N - M.^2) ./ (E.*G - F.^2);

kk1 = H + sqrt(H.^2 - K);
kk2 = H - sqrt(H.^2 - K);

kx = fxx ./ (1 + fx.^2);
ky = fyy ./ (1 + fy.^2);

curvature = [H, kx, ky, kk1, kk2];
end
