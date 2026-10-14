function [XYZUVW]=Combine_GCODE2ARRAY(S,file,location)

XYZUVW=ones(1,6);

for i=1:S
    
    filed=char(file(i));
    D=append(location,filed);
    A=string(D);

    AMPL=readtable(A,'Delimiter',' ');
    GCOR=AMPL(19:end-1,:);
    COR=[GCOR(:,2),GCOR(:,4),GCOR(:,6),GCOR(:,8),GCOR(:,10),GCOR(:,12)];
    NEWCOR=table2array(COR);
    XYZUVW=[XYZUVW;NEWCOR];

end

XYZUVW=XYZUVW(2:end,:);