clear all
%close all

Partnames=["GOGG","CONE","Pyramid","FUNN","ABOWL","OVAL"];
foldernames=["1","2","3","4","5","1"];

for j=1

    partname=Partnames(j);
    foldername=foldernames(j);

for i=5

    %if j<2 && i<4

        %continue
    %end

numb=num2str(i);

filename=[partname+numb];
load("C:\Users\brett\Desktop\Northwestern\Research\ML Machina Labs\NU Data Aquistition Round "+foldername+"\MATLABDATA\"+filename+"F.mat")

F1Mag=sqrt(sum((F1.^2),2));

F2Mag=sqrt(sum((F2.^2),2));

%%
%% DISPLAY
xlimt=[min(XYZ1(:,1)),max(XYZ1(:,1))];
ylimt=[min(XYZ1(:,2)),max(XYZ1(:,2))];
% Display curvature
figure(1)
scatter3(XYZ1(:, 1), XYZ1(:, 2), XYZ1(:, 3), 10, Curvature_PixXYZ(:,1), 'filled');
%colormap(gray)
cb = colorbar;              % Get handle to colorbar
cb.FontSize = 16;           % Make colorbar text larger
title('Mean Curvature of Target','FontSize',18);
set(gca, 'FontSize', 16);  % Affects numbers on all axes
% Axis labels
xlabel('X', 'FontSize', 16);
ylabel('Y', 'FontSize', 16);
zlabel('Z', 'FontSize', 16);
view(0,90)
axis equal
xlim(xlimt)
ylim(ylimt)
pause(2)

figure(4)
scatter3(UVW(:, 1), UVW(:, 2), UVW(:, 3), 10, Curvature_PixUVW(:,1), 'filled');
colorbar;
clim([cmin,cmax]);
title('Mean Curvature Formed Part');
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal
pause(2)

figure(7)
scatter3(XYZ1(:, 1), XYZ1(:, 2), XYZ1(:, 3), 20, DeltaZ, 'filled');
%colormap(gray)
cb = colorbar;              % Get handle to colorbar
cb.FontSize = 16;           % Make colorbar text larger
title({'Springback (mm)';''},'FontSize',20);
set(gca, 'FontSize', 16);  % Affects numbers on all axes
% Axis labels
xlabel('X', 'FontSize', 16);
ylabel('Y', 'FontSize', 16);
zlabel('Z', 'FontSize', 16);
view(45,25)
axis equal
xlim(xlimt)
ylim(ylimt)
pause(2)

figure(8)
scatter3(XYZ1(:, 1), XYZ1(:, 2), XYZ1(:, 3), 20, F1Mag, 'filled');
colorbar;
title('Top Tool Force (N)','FontSize',16);
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal
pause(2)

figure(9)
scatter3(XYZ2(:, 1), XYZ2(:, 2), XYZ2(:, 3), 20, F2Mag, 'filled');
colorbar;
title('Bottom Tool Force (N)','FontSize',16);
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal

pause(2)

figure(10)
scatter3(UVW(:, 1), UVW(:, 2), UVW(:, 3), 10, Thickness, 'filled');
cb = colorbar;              % Get handle to colorbar
cb.FontSize = 16;           % Make colorbar text larger
title({'Thickness (mm)';''},'FontSize',20);
set(gca, 'FontSize', 16);  % Affects numbers on all axes
% Axis labels
xlabel('X', 'FontSize', 16);
ylabel('Y', 'FontSize', 16);
zlabel('Z', 'FontSize', 16);
axis equal
xlim(xlimt)
ylim(ylimt)
view(0,90)


pause(2)

figure(11)
scatter3(XYZ1(:, 1), XYZ1(:, 2), XYZ1(:, 3), 20, idx, 'filled');
colorbar;
title('Forming Points','FontSize',16);
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal
pause(10)

figure(12)

scatter3(XYZ1(:,1),XYZ1(:,2),XYZ1(:,3),10,'filled')
hold on
trisurf(Triangular, XYZ1(:,1), XYZ1(:,2), XYZ1(:,3), ...
    'FaceColor', 'cyan', 'EdgeColor', 'black', 'LineWidth', 0.00001); % Thinner edges
axis equal;
xlabel('X'); ylabel('Y'); zlabel('Z');
title('Filtered Triangle Mesh');
view(45,25)
pause(2)
%clearvars -except partname foldernames i j Partnames foldername

end
end