function Make_ARRAY2GCODE(A,toolpathTrans)



            s=length(A);
            filen=ceil(s/3500);
            den=ceil(s/filen);

for j=1:filen
            newn=string(j);
            tpnumb=append(toolpathTrans,newn,'.txt');
            fileID=fopen(tpnumb,'w+');
            fprintf(fileID,'DELGAT\r\n');
            fprintf(fileID,'UNDEFINE ALL\r\n');
            fprintf(fileID,'&1\r\n');
            fprintf(fileID,'CLOSE\r\n');
            fprintf(fileID,'#1->-16000X\r\n');
            fprintf(fileID,'#2->-16000X\r\n');
            fprintf(fileID,'#3->16000Y\r\n');
            fprintf(fileID,'#4->16000Y\r\n');
            fprintf(fileID,'#5->16000Z\r\n');
            fprintf(fileID,'#6->-16000U\r\n');
            fprintf(fileID,'#7->-16000U\r\n');
            fprintf(fileID,'#8->16000V\r\n');
            fprintf(fileID,'#9->16000V\r\n');
            fprintf(fileID,'#10->-16000W\r\n');
            fprintf(fileID,'OPEN PROG 2\r\n');
            fprintf(fileID,'CLEAR\r\n');
            fprintf(fileID,'FRAX(X,Y,Z)\r\n');
            fprintf(fileID,'ABS\r\n');
            fprintf(fileID,'TA 100.0\r\n');
            fprintf(fileID,'TS 50\r\n');
    
            base=den*(j-1)+1;
            top=den*j;

            for i=base:top

                fprintf(fileID,'X %3.4f Y %3.4f Z %3.4f U %3.4f V %3.4f W %3.4f',A(i,1),A(i,2),A(i,3),A(i,4),A(i,5),A(i,6));

                if i==base

                fprintf(fileID,' F 2.5000\r\n');

                elseif i==base+4
                
                fprintf(fileID,' F 5.0000\r\n');

                elseif i==top || i==s
                fprintf(fileID,'\r\n');
                fprintf(fileID,'CLOSE ALL\r\n');

                break

                else

                fprintf(fileID,'\r\n');

                end

            end

            fclose(fileID);
            
end

end