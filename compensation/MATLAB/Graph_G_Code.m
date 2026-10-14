function Graph_G_Code()

[file,location]=uigetfile('*.*',  'All Files (*.*)','MultiSelect','on');

    if iscell(file)==0

        file={file};

    end

    S=length(file(1,:));

    file=file';


[XYZUVW]=Combine_GCODE2ARRAY(S,file,location);

    NEWCOR=XYZUVW;

    plot3(NEWCOR(:,1),NEWCOR(:,2),NEWCOR(:,3),'r-')

    hold on

    plot3(NEWCOR(:,4),NEWCOR(:,5),NEWCOR(:,6),'b-')

    hold on

    title('Contact Points')
    axis equal
    hold off
end