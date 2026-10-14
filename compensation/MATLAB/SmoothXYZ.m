function XYZNew = SmoothXYZ(XYZ, V2_funcArray)

% Ensure V2_funcArray contains centers (col 5) and coeffs (col 7)
Centers = vertcat(V2_funcArray{:,5});   % Nx3
Coeffs  = vertcat(V2_funcArray{:,7});   % Nx15

% Center the coordinates
Centered = XYZ - Centers;
x = Centered(:,1);
y = Centered(:,2);

% Evaluate polynomial surface (same equation as f)
z = Coeffs(:,1) + Coeffs(:,2).*x + Coeffs(:,3).*y + Coeffs(:,4).*(x.^2) + ...
    Coeffs(:,5).*x.*y + Coeffs(:,6).*(y.^2) + Coeffs(:,7).*(x.^3) + ...
    Coeffs(:,8).*(x.^2).*y + Coeffs(:,9).*x.*(y.^2) + Coeffs(:,10).*(y.^3) + ...
    Coeffs(:,11).*(x.^4) + Coeffs(:,12).*(x.^3).*y + Coeffs(:,13).*(x.^2).*(y.^2) + ...
    Coeffs(:,14).*x.*(y.^3) + Coeffs(:,15).*(y.^4);

% Reapply the z-center shift
XYZNew = [XYZ(:,1:2), z + Centers(:,3)];

end
