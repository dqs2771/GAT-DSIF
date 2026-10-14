close all
clear all


numberr=4;
numb=num2str(numberr);

AA="C:\Users\brett\Desktop\Northwestern\Research\ML Machina Labs\NU Data Aquistition Round 5\Scan\Processed\ABOWL"+numb+".txt";

[XYZUVW]=Process_Scan(AA,0,0);          %NO DOWNSAMPLING

%% Plot Original
%{
figure(1)
scatter3(XYZUVW(:,1),XYZUVW(:,2),XYZUVW(:,3),"MarkerEdgeColor",[0 0.4470 0.7410])
axis equal
xlabel('X'); % Label for x-axis
ylabel('Y'); % Label for y-axis
zlabel('Z'); % Label for z-axis
view(135,30);
title('Original Points')
%}
%% Split Scan
ST=1.6;
[XYZ1,XYZ2]=Split_Scan(XYZUVW,ST,.65);

%% Plot

figure(numberr)
scatter3(XYZ1(:,1), XYZ1(:,2), XYZ1(:,3), 10, 'r', 'filled');
title('Surface 1');
xlabel('X');
ylabel('Y');
zlabel('Z');
hold on
axis equal
scatter3(XYZ2(:,1), XYZ2(:,2), XYZ2(:,3), 10, 'b', 'filled');
legend('Surface 1','Surface 2');

%% Downsample

    xyzp=pointCloud(XYZ1);
    xyzp=pcdownsample(xyzp,'gridAverage',.5);
    XYZ1=xyzp.Location;
    uvwp=pointCloud(XYZ2);
    uvwp=pcdownsample(uvwp,'gridAverage',.5);
    XYZ2=uvwp.Location;

%% Get Normals

N=Point_Normals_Rev2(XYZ1);
N2=Point_Normals_Rev2(XYZ2);

%% Calculate Thickness

thickness=Calculate_Thickness(XYZ1,XYZ2);

figure(numberr*2); 
scatter3(XYZ1(:,1),XYZ1(:,2),XYZ1(:,3),20, thickness, 'filled')
colorbar
axis equal
title({"Thickness of "+numb+" (mm)";""})
clim([0,ST]);
xlabel('X'); % Label for x-axis
ylabel('Y'); % Label for y-axis
zlabel('Z'); % Label for z-axis
view(135,30);
hold off

%% Write Thickness Data

writematrix(XYZ1,"C:\Users\brett\Desktop\Northwestern\Research\ML Machina Labs\NU Data Aquistition Round 5\Scan\ScanSplit\TopScan_ABOWL"+numb+".txt");
writematrix(XYZ2,"C:\Users\brett\Desktop\Northwestern\Research\ML Machina Labs\NU Data Aquistition Round 5\Scan\ScanSplit\BotScan_ABOWL"+numb+".txt");

disp("Round "+numb+" Complete")
