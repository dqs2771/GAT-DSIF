function [XYZnew,Forcenew,XYZ2new,Force2new]=mapTool2Contact(TOP_TIP,TOP_XYZ,BOT_TIP,BOT_XYZ,XYZ1,XYZ2,F1,F2)

CTll=length(TOP_XYZ(:,1));
CONTACTMAPPED=[];
FORCEMAPPED=[];
CONTACTMAPPED2=[];
FORCEMAPPED2=[];
%{
figure(1)
scatter3(XYZ1(:, 1), XYZ1(:, 2), XYZ1(:, 3),2, 'filled');
title('Path');
xlabel('X');
ylabel('Y');
zlabel('Z');
view(0,90)
axis equal
hold on
h = plot3(NaN, NaN,NaN, 'r'); % blue line with circle markers
x_path = [];
y_path = [];
z_path = [];
%}

Checkcheck=false(length(XYZ1(:,1)),1);

for i=1:CTll-1

    p=[TOP_TIP(i,:);TOP_TIP(i+1,:)];
    p2=[BOT_TIP(i,:);BOT_TIP(i+1,:)];
    on_segment = points_on_segment(XYZ1, p);
        
        %Filter already checked points
        INon=on_segment.*Checkcheck;
        if any(INon)
    
                on_segment(INon==1,:)=0;

        end

    Checkcheck(on_segment,:)=true;
    x=XYZ1(on_segment,:);
    f=F1(on_segment,:);
    x2=XYZ2(on_segment,:);
    f2=F2(on_segment,:);

    d=x-p(1,:);
    d=sqrt(sum(d.^2,2));
    totd=p(2,:)-p(1,:);
    totd=sqrt(sum(totd.^2,2));
    ratio=d./totd;
    
    CPdistv=TOP_XYZ(i+1,:)-TOP_XYZ(i,:);

    distonv=ratio.*CPdistv;
    interpts=TOP_XYZ(i,:)+distonv;
    CONTACTMAPPED=[CONTACTMAPPED;interpts];
    FORCEMAPPED=[FORCEMAPPED;f];

    d=x2-p2(1,:);
    d=sqrt(sum(d.^2,2));
    totd=p2(2,:)-p2(1,:);
    totd=sqrt(sum(totd.^2,2));
    ratio=d./totd;
    
    CPdistv=BOT_XYZ(i+1,:)-BOT_XYZ(i,:);

    distonv=ratio.*CPdistv;
    interpts=BOT_XYZ(i,:)+distonv;

    CONTACTMAPPED2=[CONTACTMAPPED2;interpts];
    FORCEMAPPED2=[FORCEMAPPED2;f2];

    %PLot
    %{
    x_path(end+1,:) = TOP_TIP(i+1,1);
    y_path(end+1,:) = TOP_TIP(i+1,2);
    z_path(end+1,:) = TOP_TIP(i+1,3);

    % Update plot
    set(h, 'XData', x_path, 'YData', y_path,'ZData',z_path);
    drawnow;
    %}

end

XYZnew=CONTACTMAPPED;
Forcenew=FORCEMAPPED;
XYZ2new=CONTACTMAPPED2;
Force2new=FORCEMAPPED2;
end