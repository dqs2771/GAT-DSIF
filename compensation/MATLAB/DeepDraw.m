function [XYZUVW]=DeepDraw(ST,ToolR,Z_Step)

    %Define Top Tool
    Zpts=[0:-Z_Step:-20]';
    zz=length(Zpts);
    XYZOG=[zeros(zz,1),zeros(zz,1),Zpts];

    %Define Bottom Tool
    numpts=200;
    radial=linspace(0,2*pi,numpts);
    radius=2*ToolR+ST;
    U=radius.*sin(radial)';
    V=radius.*cos(radial)';
    W=zeros(numpts,1);
    UVWOG=[U,V,W];
    UVW=[];
    XYZ=[];

    %Rotation of starting points
    rotation=(2/3)*pi;
    rotationStep=linspace(rotation,rotation*zz,zz);

    clearance=2+ST;

    for i=1:zz

        Rz=[cos(rotationStep(i)),-sin(rotationStep(i)),0;sin(rotationStep(i)),cos(rotationStep(i)),0;0,0,1];
        newpts=(Rz*UVWOG')';
        prefix=[newpts(1,1:2),XYZOG(i,3)]-[0,0,clearance];
        suffix=[newpts(end,1:2),XYZOG(i,3)]-[0,0,clearance];
        UVW=[UVW;prefix;newpts;suffix];
        XYZtemp=repmat(XYZOG(i,:),numpts+2,1);
        XYZ=[XYZ;XYZtemp];


    end

    XYZUVW=[XYZ,UVW];


end