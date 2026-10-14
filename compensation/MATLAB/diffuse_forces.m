function EmptyF = diffuse_forces(XYZ,tri,F)
% X, Y     - column vectors of coordinates for each point (N x 1)
% F_known  - column vector of force values (N x 1), 0 means unknown
%
% Returns:
% F - full force field (N x 1) after equilibrium redistribution
% Mark unformed points
    N = numel(XYZ(:,1));
EmptyF=zeros(N,3);

for i=1:3

    Findi=F(:,i);
    X=XYZ(:,1);
    Y=XYZ(:,2);
    knownMask = (Findi ~= 0);
    unknownMask = ~knownMask;

    % Extract edges from triangulation
    edges = [tri(:, [1 2]);
             tri(:, [2 3]);
             tri(:, [3 1])];
    
    % Remove duplicate edges
    edges = sort(edges, 2);
    edges = unique(edges, 'rows');

    % Compute distances
    dist = sqrt((X(edges(:,1)) - X(edges(:,2))).^2 + ...
                (Y(edges(:,1)) - Y(edges(:,2))).^2);

    % Spring weights = 1/d^2 (can adjust exponent if needed)
    w = 1 ./ (dist.^2 + eps);

    % Build sparse Laplacian
    rows = [edges(:,1); edges(:,2)];
    cols = [edges(:,2); edges(:,1)];
    vals = [-w; -w];
    L = sparse(rows, cols, vals, N, N);

    % Set diagonal entries
    L = L + spdiags(-sum(L, 2), 0, N, N);

    % Partition Laplacian
    Luu = L(unknownMask, unknownMask);
    Luk = L(unknownMask, knownMask);

    % Solve equilibrium system
    Fu = -Luk * Findi(knownMask);
    F_unknown = Luu \ Fu;

    EmptyF(unknownMask,i) = F_unknown;
    EmptyF(knownMask,i)=Findi(knownMask);

end