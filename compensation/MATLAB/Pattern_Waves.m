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
    RESET=[CORE(end,1:2),Top,CORE(end,4:5),Bottom;0,0,Top,0,0,Bottom];          %Core reset


    %% PATTERN
XPat=22;       %Pattern in MM

Xrep=[CORE(:,1)+XPat,CORE(:,2:3),CORE(:,4)+XPat,CORE(:,5:6)];


s=length(CORE(:,1));

numbpattern=6;

%Pattern X-Offset
for i=1:numbpattern



end





ThirdRot=ThirdRot(2:end,:);

FINALRIP=[0,0,80,0,0,-80;XYZUVW(2:3,:);CORE;RESET;FirstRot;SecRot;ThirdRot;0,0,80,0,0,-80];

Make_ARRAY2GCODE(FINALRIP,toolpathTrans);


figure(1)
Graph_G_Code()