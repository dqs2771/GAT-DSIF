function [B, centroid] = minBoundingBox(Pu)
%FITS MINIMUM AREA BOUNDING BOX TO DATA
%INPUT: Pu - Nx2 point cloud
%OUTPUT: B - Bounding Box Corners 4x2, centroid of BB

% Accept either Nx2 or 2xN input
if size(Pu,1) == 2 && size(Pu,2) ~= 2
    Pu = Pu';   % convert 2xN to Nx2
end

UV = Pu';   % work internally as 2xN

K = convhull([UV(1,:)', UV(2,:)']);
P = UV(:,K);

edgeAngles = linspace(-pi, pi, 5000);
tol = 0.0001;

minArea = inf;
B = [];
for i = 1:length(edgeAngles)
    R = [cos(edgeAngles(i)), cos(edgeAngles(i)+pi/2);
         sin(edgeAngles(i)), sin(edgeAngles(i)+pi/2)];
    rotPoints = R * P;

    minX = min(rotPoints(1,:));
    maxX = max(rotPoints(1,:));
    minY = min(rotPoints(2,:));
    maxY = max(rotPoints(2,:));

    area = (maxX - minX) * (maxY - minY);
    if area < minArea
        minArea = area;
        B = R \ [minX-tol, maxX+tol, maxX+tol, minX-tol;
                 minY-tol, minY-tol, maxY+tol, maxY+tol];
    end
end

B = B';
centroid = mean(B, 1);

end