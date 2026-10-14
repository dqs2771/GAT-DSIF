function [ClustId]=Cluster_Geometry(XYZ,N,Curvature)

ll=length(XYZ(:,1));

Finished=false(ll,1);

ClustId=zeros(ll,1);

    % Set number of nearest neighbors
    k = round(ll/200); % Adjust based on density of points

%% Loop

clustnumb=0;
i=0;
curvDiffSeed=.03;

    % Compute k-NN
    [idx, ~] = knnsearch(XYZ, XYZ, 'K', k); % k+1 because first is the point itself

while sum(Finished)<ll
    
    %Initial Loop Conditions
    i=i+1;

    if Finished(i)      
        continue                                    %If point has already been fit      
    end

    if mod(i/ll, 1) == 0
            i=1;
    end

            clustnumb=clustnumb+1;

            [scoreidxt]=ScoreNeighbors(XYZ,N,Curvature,i,idx);

            %Filter out points already clustered
                unfit_pts= ~Finished(scoreidxt);
                unfit_pts=scoreidxt(unfit_pts,:);

                Finished(i)=true;
                ClustId(i,:)=clustnumb;
                Queue=unfit_pts;

                if isempty(Queue)
                    disp('there was a problem')
                    break
                end

         while ~isempty(Queue)
                
                j=Queue(1);

                [scoreidxt]=ScoreNeighbors(XYZ,N,Curvature,j,idx);

                %Check Curvature difference between seed
                CurvdiffM=Curvature(i,1)-Curvature(scoreidxt,1);

                scoreidx=abs(CurvdiffM)<curvDiffSeed;
                scoreidxt=scoreidxt(scoreidx,:);

                %Filter out points already clustered
                unfit_pts= ~Finished(scoreidxt);
                unfit_pts=scoreidxt(unfit_pts,:);

                Queue(1)=[];
                Queue=[Queue;unfit_pts];
                Queue=unique(Queue);
                
                
                ClustId(j,:)=clustnumb;
                Finished(j,:)=true;

         end

end

clusternumbers=max(ClustId);

% Define colors (colormap with enough distinct colors)
colors = lines(clusternumbers);  % 10 distinct colors

figure;
hold on;
grid on;
axis equal;
title('Point Cloud Clusters');
xlabel('X');
ylabel('Y');
zlabel('Z');

% Plot each cluster with a different color
unique_clusters = unique(ClustId);
for i = 1:length(unique_clusters)
    idx = ClustId == unique_clusters(i);
    scatter3(XYZ(idx,1), XYZ(idx,2), XYZ(idx,3), clusternumbers, ...
             colors(i,:), 'filled');
end

legend(arrayfun(@(x) sprintf('Cluster %d', x), unique_clusters, 'UniformOutput', false));
hold off;

end