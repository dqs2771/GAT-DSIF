function P_new = densifyPoints(P, mode, param)
    % Densify an ordered 2D or 3D path
    % 
    % Inputs:
    %   P     - Nx2 or Nx3 ordered points
    %   mode  - 'between' or 'step'
    %   param - if 'between': number of points to interpolate between each pair
    %           if 'step'   : spacing between output points
    %
    % Output:
    %   P_new - resampled point set

    dim = size(P,2);

    switch mode
        case 'between'
            % Interpolate fixed number of points between each consecutive pair
            numInterp = param;
            P_new = [];
            for i = 1:size(P,1)-1
                p1 = P(i,:);
                p2 = P(i+1,:);
                % interpolation parameters
                t = linspace(0,1,numInterp+2); 
                pts = (1-t')*p1 + t'*p2;
                % drop the last point to avoid duplication
                P_new = [P_new; pts(1:end-1,:)];
            end
            % include final point
            P_new = [P_new; P(end,:)];

        case 'step'
            % Enforce exact spacing along the path
            step = param;
            
            % Ensure closed path
            if ~isequal(P(1,:), P(end,:))
                P = [P; P(1,:)];  
            end
            
            P_new = P(1,:);
            accumDist = 0;
            prevPt = P(1,:);

            for i = 2:size(P,1)
                currPt = P(i,:);
                edgeVec = currPt - prevPt;
                edgeLen = norm(edgeVec);

                while accumDist + edgeLen >= step
                    % Distance along this edge for next point
                    remain = step - accumDist;
                    t = remain / edgeLen;
                    newPt = prevPt + t*edgeVec;

                    P_new = [P_new; newPt]; %#ok<AGROW>
                    
                    % Reset accumDist
                    accumDist = 0;

                    % Continue along edge from new point
                    prevPt = newPt;
                    edgeVec = currPt - prevPt;
                    edgeLen = norm(edgeVec);
                end

                accumDist = accumDist + edgeLen;
                prevPt = currPt;
            end
    end
end
