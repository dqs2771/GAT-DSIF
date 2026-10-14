function [scoreidxt]=ScoreNeighbors(XYZ,N,Curvature,i,idx)


    %% Establish Weights

    W_dist=.25;

    W_curv=5;

    W_sign=2;

    W_Norm=1;

    score_threshold=4;

    %% Clustering

            % Get the k nearest neighbors (excluding itself)
            neighbors_idx = idx(i,2:end)';                  % Exclude first index (self)
        
            Neighb=XYZ(neighbors_idx,:);
                
            %Distance of neighbors
                Rcor=XYZ(i,:)-Neighb;                            %Radius of neighbor points
                Rval=sqrt(sum(Rcor.^2,2));                  %Distance R between selected point and all points
            
            %curvature difference of neighbors
                Curvdiff=Curvature(i,1)-Curvature(neighbors_idx,1);
            
            %Sign of neighbors
                sign=Curvature(i,1)>0;
                signchange=Curvature(neighbors_idx,1)>0;
                signchange=sign~=signchange;
            
            %Normals of neighbors
                dotprod=N(neighbors_idx,:)*N(i,:)';
                dotprod=max(min(dotprod,1),-1);
                anglesrad=acos(dotprod);
            
            %Likeness score of neighbors
                score=(Rval*W_dist)+(Curvdiff*W_curv)+(signchange*W_sign)+(anglesrad*W_Norm);
            
            %index of like pts
                scoreidx=score<score_threshold;
                scoreidxt=neighbors_idx(scoreidx,:);

end