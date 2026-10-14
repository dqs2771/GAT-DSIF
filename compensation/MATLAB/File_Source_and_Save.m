function [file,location,S,savloc]=File_Source_and_Save()

[file,location]=uigetfile('*.*',  'All Files (*.*)','MultiSelect','on');

    if iscell(file)==0

        file={file};

    end

    S=length(file(1,:));

    file=file';

    savloc=uigetdir;


end