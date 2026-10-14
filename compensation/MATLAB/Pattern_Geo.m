clc
clear
close all

[file,location,S,savloc]=File_Source_and_Save();         %Get file names&directory, savlocation for new files, and Number of files S


toolpathTrans=char(file(1));
toolpathTrans=toolpathTrans(1:end-6);
toolpathTrans=string(toolpathTrans);
toolpathTrans=append(savloc,'\',toolpathTrans,'_PATTERN_');

XYZUVW=Combine_GCODE2ARRAY(S,file,location);      %Combines and denominates GCODE into one Array
    
    CORE=XYZUVW(3:end-1,:);
   
    Bottom=min(CORE(:,6));                  %Base for reset after each pattern
    Top=max(CORE(:,3));                     %Top for reset after each pattern
    Top=Top+.5;
    Bottom=Bottom-.5;
    RESET=[CORE(end,1:2),Top,CORE(end,1:2),Bottom;0,0,Top,0,0,Bottom];          %Core reset


    %% PATTERN
XPat=13.48528137;       %Pattern in MM
YPat=23.35719249;       
Circ=(2*pi)*60/360;

Xrep=[CORE(:,1)+XPat,CORE(:,2:3),CORE(:,4)+XPat,CORE(:,5:6)];
Xrep2=[CORE(:,1)+2*XPat,CORE(:,2:3),CORE(:,4)+2*XPat,CORE(:,5:6)];
Yrep=[CORE(:,1),CORE(:,2)+YPat,CORE(:,3),CORE(:,4),CORE(:,5)+YPat,CORE(:,6)];

s=length(CORE(:,1));
FirstRot=ones(1,6);
SecRot=ones(1,6);
ThirdRot=ones(1,6);

%Circular Pattern X-Offset
for i=1:6

    Rz=[cos(i*Circ),-sin(i*Circ),0;sin(i*Circ),cos(i*Circ),0;0,0,1];
    Talk=Rz*Xrep(:,1:3)';
    Talk=Talk';
    Talk2=Rz*Xrep(:,4:6)';
    Talk2=Talk2';
    Talky=[Talk,Talk2;Talk(end,1:2),Top,Talk2(end,1:2),Bottom;0,0,Top,0,0,Bottom];
    FirstRot=[FirstRot;Talky];


end
FirstRot=FirstRot(2:end,:);


%Circular Pattern Y-Offset
for i=1:6

    Rz=[cos(i*Circ),-sin(i*Circ),0;sin(i*Circ),cos(i*Circ),0;0,0,1];
    Talk=Rz*Yrep(:,1:3)';
    Talk=Talk';
    Talk2=Rz*Yrep(:,4:6)';
    Talk2=Talk2';
    Talky=[Talk,Talk2;Talk(end,1:2),Top,Talk2(end,1:2),Bottom;0,0,Top,0,0,Bottom];
    SecRot=[SecRot;Talky];


end

SecRot=SecRot(2:end,:);

%Circular Pattern 2nd X-Offset
for i=1:6

    Rz=[cos(i*Circ),-sin(i*Circ),0;sin(i*Circ),cos(i*Circ),0;0,0,1];
    Talk=Rz*Xrep2(:,1:3)';
    Talk=Talk';
    Talk2=Rz*Xrep2(:,4:6)';
    Talk2=Talk2';
    Talky=[Talk,Talk2;Talk(end,1:2),Top,Talk2(end,1:2),Bottom;0,0,Top,0,0,Bottom];
    ThirdRot=[ThirdRot;Talky];


end

ThirdRot=ThirdRot(2:end,:);

FINALRIP=[0,0,80,0,0,-80;XYZUVW(2:3,:);CORE;RESET;FirstRot;SecRot;ThirdRot;0,0,80,0,0,-80];

Make_ARRAY2GCODE(FINALRIP,toolpathTrans);


figure(1)
Graph_G_Code()