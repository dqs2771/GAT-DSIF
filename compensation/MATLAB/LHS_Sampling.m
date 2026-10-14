%Latin Hypercube Sampling

a=[40,60];
b=[40,60];
c=[0,360];
d=[8,12];
e=[20,45];

param_ranges=[a;b;c;d;e];

n_samples = 5;
n_params = 5;

% Latin Hypercube Sampling in unit cube [0,1]^5
lhs_unit = lhsdesign(n_samples, n_params);
%MLDA_R2_Cone1__

% Scale to parameter ranges
samples = zeros(n_samples, n_params);

for i = 1:n_params
    lb = param_ranges(i,1);
    ub = param_ranges(i,2);
    samples(:,i) = lb + (ub - lb) * lhs_unit(:,i);
end

wall_angles=tan(samples(:,n_params)./360).*2.*pi;
offset=samples(:,3).*(tan(wall_angles));

