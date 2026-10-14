[file,location,S,savloc]=File_Source_and_Save();

[XYZUVW]=Combine_GCODE2ARRAY(S,file,location);

%% Rotate Coordinates


toolpathTrans=[location,file{1,1}];
toolpathTrans=toolpathTrans(1:end-4);
toolpathTrans=[toolpathTrans,'_Rot_'];
A=XYZUVW;
s=length(A(:,1));

%For M Anomoly
%A=A([1:948,950:s],:);

Make_ARRAY2GCODE(A,toolpathTrans)


