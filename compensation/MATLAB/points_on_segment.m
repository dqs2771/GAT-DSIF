function on_segment = points_on_segment(A, p)
% A: Nx3 array of points
% p: 2x3 array, line segment from p1 to p2
% tol: distance tolerance
% Returns logical array on_segment of size Nx1

tol=.2;
eps_tol=.0001;

p1 = p(1, :);
p2 = p(2, :);
v = p2 - p1;               % direction of the segment
v_norm_sq = dot(v, v);     % squared length of the segment

on_segment = false(size(A, 1), 1);

for i = 1:size(A,1)
    q = A(i, :) - p1;
    t = dot(q, v) / v_norm_sq;

    % Check if projection falls within segment (0 <= t <= 1)
    if t >= -eps_tol && t <= 1 + eps_tol
            % Clamp t to [0, 1] to ensure projection stays within the segment
        t = max(0, min(1, t));

        % Closest point on the segment
        proj = p1 + t * v;

        dist = norm(A(i,:) - proj);
        if dist <= tol
            on_segment(i) = true;
        end
    end
end
end
